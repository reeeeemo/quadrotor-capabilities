import torch
import math

class Drone():
    """Batched Quadrotor rigidbody simulator that uses a PID rate controller to fly.

    Uses NED conversion for world frame, and FRD for body frame.

    Rates [-1, 1] scaled by max rads. Tracked with the PID loop, feeding Euler's
    rotational equation; thrust [0, 1] is feedforward. Matches PX4's design of a X500 holybro quadrotor.

    Integration is semi-implicit Euler at 50 Hz. Motor lag is closed-form; attitude is a rotation
    matrix reorthonormalized each timestep.

    NED (world): [+x = north, +y = east, +z = down]
    FRD (body): [+x = forward, +y = right, +z = down]
    """
    def __init__(self, num_envs: int = 1):
        ### drone internal variables ###
        self.init_mass = 2.0 
        self.init_c = torch.tensor([0.1, 0.1, 0.2], dtype=torch.float32)
        self.mass = torch.full((num_envs,), self.init_mass, dtype=torch.float32)
        self.J = torch.diag(torch.tensor([0.0217, 0.0217, 0.04], dtype=torch.float32))  # moments of inertia
        self.J_inv = torch.inverse(self.J)
        self.gravity = torch.tensor([0, 0, 9.81], dtype=torch.float32)
        self.thrusts = torch.zeros((num_envs, 4), dtype=torch.float32)

        ### sim / controller params ###
        self.num_envs = num_envs
        self.dt = 0.02  # 50 Hz deltatime
        self.f_max = 8.55 #10  # max force on each motor allocated
        self.max_rads = 6 #6  # to scale body rates on
        self.kappa = 0.015  # yaw torque per N of motor
        self.L = 0.25  # arm length
        self.lander_length = 0.227
        self.T_m = 0.03  # motor lag
        self.alpha = 1 - math.exp(-self.dt / self.T_m)  # per-step gain for first-order lag
        self.c = self.init_c.clone().unsqueeze(0).repeat(num_envs, 1)  # air resistance
        self.kp = 0.15
        self.ki = 0.01
        self.kd = 0.003
        self.int_limit = 0.1  # torque limit
        self.radius = 0.4  # area of collision around drone

        ### drone state vars ###
        self.xyz = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.lin_vel = torch.zeros((num_envs, 3), dtype=torch.float32)  # vx, vy, vz
        self.ang_vel = torch.zeros((num_envs, 3), dtype=torch.float32)  # w_r, w_p, w_y
        self.R = torch.eye(3, dtype=torch.float32).repeat(num_envs, 1, 1)  # rot_mat
        self.prev_ang_vel = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.rate_int = torch.zeros((num_envs, 3), dtype=torch.float32)

        ### motor mixing table. Uses PX4's version of the X500 Holybro ###
        # https://cookierobotics.com/066/ explains well
        # t, mx, my, mz where:
        # m1 (+l, +l) = CCW || m2 (-l, -l) = CCW || m3 (+l, -l) = CW || m4 (-l, +l) = CW
        a = self.L / 2 ** 0.5
        self.M = torch.tensor([
            [1, 1, 1, 1],
            [-a, a, a, -a],
            [a, -a, a, -a],
            [self.kappa, self.kappa, -self.kappa, -self.kappa]
        ], dtype=torch.float32)
        self.M_inv = torch.inverse(self.M)

        self.reset()

    def __str__(self):
        return f"v: {self.lin_vel}\nw: {self.ang_vel}\nxyz: {self.xyz}\nrpy: {self.rpy_euler}\nthrusts: {self.thrusts}"

    def step(self, action: torch.tensor):
        """Step once through drone dynamics model.

        [thrust in [0, 1], rates in [-1, 1]].
        Args:
            action: tensor of [collective_thrust, roll, pitch, yaw] body rates
        Returns:
            drone state tuple (xyz, lin_vel, ang_vel, rot_mat)
        """
        T = self._normalize_thrust(action[:, 0])

        # compute value from pid controller
        # kp * (setpoint - measured). torques from pid loop
        # ki * cur + error * deltatime
        # kd (measured - previous) / deltatime. dampening
        err = action[:, 1:] * self.max_rads - self.ang_vel
        self.rate_int = torch.clamp(self.rate_int + err * self.dt, -self.int_limit, self.int_limit)
        d = (self.ang_vel - self.prev_ang_vel) / self.dt
        tau = self.kp * err + self.ki * self.rate_int - self.kd * d  
        self.prev_ang_vel = self.ang_vel.clone()

        # translate dynamics to 4 motor thrusts with a mixer capped at f_max
        #cmd = torch.cat([T.unsqueeze(1), tau], dim=1)
        thrust_cmd = self._mix(T, tau) #torch.clamp(cmd @ self.M_inv.T, 0, self.f_max)
        # exact w/alpha rather than approximating the step time
        self.thrusts += self.alpha * (thrust_cmd - self.thrusts)
        cmd = self.thrusts @ self.M.T
        T, tau = cmd[:, 0], cmd[:, 1:]

        # 2: J^-1 (tau - w x Jw)
        ang_accel = (tau - torch.linalg.cross(self.ang_vel, self.ang_vel @ self.J.T, dim=-1)) @ self.J_inv.T
        # v_dot = g+1/m * RF^B (force in body frame) then add air drag onto that
        F_body = torch.zeros(self.num_envs, 3)
        F_body[:, 2] = -T
        v_body = torch.einsum('nji,nj->ni', self.R, self.lin_vel)
        F_body -= self.c * v_body
        lin_accel = torch.einsum('nij,nj->ni', self.R, F_body) / self.mass[:, None] + self.gravity

        # dynamics integration equations
        self.lin_vel += lin_accel * self.dt
        self.ang_vel += ang_accel * self.dt
        self.xyz += self.lin_vel * self.dt
        # R(t)[w(t)]_x where [w]_x is the skew symmetric matrix representation of ang vel
        self.R = self.R @ torch.linalg.matrix_exp(self._skew(self.ang_vel * self.dt))

        # gram-schmidt to mitigate floating point errors
        self.R = self._orthonormalize(self.R.clone())

        return self.xyz, self.lin_vel, self.ang_vel, self.R

    def reset(self, i: list[int] = None, randomize: bool = False, domain_rand: bool = False, spawnpoint: torch.tensor = None):
        """Reset drone current state, set motors to hover.
        
        Args:
            i : list of indices of environments to reset
            randomize : whether to randomize environment
            domain_rand : whether to perform domain randomization on drone intrinsics
            spawnpoint : batched XYZ of where each drone shall spawn
        Returns:
            Initial drone state (xyz, velocities, rotation matrix)
        """
        if i is None:
            i = torch.arange(0, self.num_envs)
        if spawnpoint is None:
            spawnpoint = torch.zeros_like(self.xyz[i])
        elif spawnpoint.shape[0] != len(i):
            raise ValueError(f"Inputted spawnpoint value's batch size MUST match index size {i}")

        self.R[i] = torch.eye(3, dtype=torch.float32).repeat(len(i), 1, 1)
        self.xyz[i] = spawnpoint.clone()
        self.lin_vel[i] = torch.zeros_like(self.lin_vel[i])
        self.ang_vel[i] = torch.zeros_like(self.ang_vel[i])
        self.prev_ang_vel[i] = torch.zeros_like(self.prev_ang_vel[i])
        self.rate_int[i] = torch.zeros_like(self.rate_int[i])

        if randomize:
            self._randomize_state(i)
        if domain_rand:
            self._randomize_intrinsics(i)
        
        hover = self.mass[i].unsqueeze(1) * self.gravity[2] / 4
        self.thrusts[i] = hover.expand(-1, 4)

        return self.xyz, self.lin_vel, self.ang_vel, self.R

    def _randomize_intrinsics(self, i: list[int] = None, rand_percentage: float = 0.3):
        """Randomize drone intrinsic values."""
        if i is None:
            i = torch.arange(0, self.num_envs)
        n = len(i)
        self.mass[i] = self.init_mass * torch.empty(n).uniform_(1 - rand_percentage, 1 + rand_percentage)
        self.c[i] = self.init_c * torch.empty(n, 3).uniform_(1 - rand_percentage, 1 + rand_percentage)

    def _randomize_state(self, i: list[int] = None):
        """Randomizes drone state variables"""
        if i is None:
            i = torch.arange(0, self.num_envs)
        n = len(i)
        ### randomize drone init pos in a -5 -> 5 m radius ###
        self.xyz[i, :2] = self.xyz[i, :2] + torch.empty(n, 2).uniform_(-5.0, 5.0)
        
        ### randomize drone init rotation ###
        psi = torch.empty(n).uniform_(0.0, 2 * torch.pi)
        c, s = torch.cos(psi), torch.sin(psi)
        R = torch.zeros(n, 3, 3, dtype=torch.float32)
        R[:, 0, 0], R[:, 0, 1] = c, -s
        R[:, 1, 0], R[:, 1, 1] = s, c
        R[:, 2, 2] = 1.0
        self.R[i] = R
        
    def _mix(self, T, tau):
        """Motor mixing that desaturates thrust (yaw first, roll/pitch last)."""
        zeros = torch.zeros_like(T)
        base = torch.stack([T, tau[:, 0], tau[:, 1], zeros], 1) @ self.M_inv.T
        yaw = torch.stack([zeros, zeros, zeros, tau[:, 2]], 1) @ self.M_inv.T
        
        # slide all 4 motors up/down so they fit in [0, fmax]
        lo = base.min(1, keepdim=True).values
        hi = base.max(1, keepdim=True).values
        base = base + torch.clamp(-lo, min=0) - torch.clamp(hi - self.f_max, min=0)
        base = base.clamp(0, self.f_max)
        
        # add as much yaw as still fits
        up = torch.where(yaw > 0, (self.f_max - base) / yaw, torch.inf)
        down = torch.where(yaw < 0, -base / yaw, torch.inf)
        k = torch.cat([up, down], 1).min(1, keepdim=True).values.clamp(0, 1)
        return base + k * yaw

    def _orthonormalize(self, R):
        """Gram-Schmidt on a rotation matrix to ensure axes are orthogonal."""
        # https://www.geeksforgeeks.org/machine-learning/gram-schmidt-process-for-ml/
        x = R[:, :, 0] / torch.linalg.norm(R[:, :, 0], dim=-1, keepdim=True)
        y = R[:, :, 1]
        y -= (x * y).sum(-1, keepdim=True) * x
        y /= torch.linalg.norm(y, dim=-1, keepdim=True)
        z = torch.linalg.cross(x, y, dim=-1)
        return torch.stack([x, y, z], dim=-1)

    def _skew(self, v):
        """Returns a skew-symmetric matrix given (x,y,z) vals."""
        # https://www.geeksforgeeks.org/maths/what-is-symmetric-matrix-and-skew-symmetric-matrix/
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        o = torch.zeros_like(x)
        return torch.stack([
            torch.stack([o, -z, y], -1),
            torch.stack([z, o, -x], -1),
            torch.stack([-y, x, o], -1),
        ], dim=-2)

    def _normalize_thrust(self, t: torch.tensor):
        """Normalize thrust of 4 motors"""
        return (t+1) * 0.5 * (4 * self.f_max)

    @property
    def rpy_euler(self):
        r = torch.atan2(self.R[:, 2, 1], self.R[:, 2, 2])
        p = torch.atan2(-self.R[:, 2, 0], torch.sqrt(self.R[:,2,1]**2 + self.R[:,2,2]**2))
        y = torch.atan2(self.R[:,1,0], self.R[:,0,0])
        return torch.stack([r, p, y], dim=-1)

if __name__ == "__main__":
    drone = Drone(num_envs=2)

    # see init drone
    drone.step(torch.zeros((2, 4), dtype=torch.float32))
    print(drone)

    # pitch forward and see how drone moves
    #drone.step(torch.tensor([0.1, 0, 0.1, 0], dtype=torch.float32))
    for i in range(10):
        print(f"\n-----------\nstep: {i+1}\n-----------\n")
        drone.step(torch.tensor([[0.49, 0, 0, 0], [0.49, 0, 0, 0]], dtype=torch.float32))
        print(drone)

    states = drone.reset()
    print(states)