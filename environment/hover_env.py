from .env import DroneEnv
import numpy as np
import torch
from environment.grid import Grid

XYZ = slice(0, 3)
ELEV = slice(3, 5)
ROT = slice(5, 14)
LIN_VEL = slice(14, 17)
ANG_VEL = slice(17, 20)
PREV_A = slice(20, 24)


class DroneHoverEnv(DroneEnv):
    """Custom gymnasium environment that simulates a drone hovering at z=5

    Allows for multiple environments.
    """
    def __init__(
            self, 
            num_envs: int = 10, 
            max_memory_space: int = 500,
            gamma=0.99,
         ):
        # OBSERVATIONS:
        # [dx, dy] drone relative to target cell
        # [agl, 30-agl] elevation / ceiling
        # 9d rot mat for [roll pitch yaw]
        # [x_vel, y_vel, z_vel]
        # [roll_vel, pitch_vel, yaw_vel]
        # [prev_thrust, prev_roll, prev_pitch, prev_yaw]
        # ACTIONS:
        # [continous thrust, roll, pitch, yaw body rates]
        super().__init__(
            num_obs=PREV_A.stop, num_act=4, ep_limit=2000, 
            num_envs=num_envs, max_memory_space=max_memory_space, 
            gamma=gamma
        )
        self._goal = np.tile(
            np.array([0., 0., -5.], dtype=np.float32),
            (num_envs, 1)
        )
        self.reset()

    def step(self, action: np.ndarray):
        """Computes step of quadrotor in the environment.

        Args:
            action: [normalized_thrust, roll, pitch, yaw body rates]
        Returns:
            observation, reward, done, env information
        """
        # xyz, lin_vel, ang_vel, R
        drone_state = self._wrapper.step(torch.as_tensor(action))

        self._compute_observations(action, drone_state)
        self._compute_reward(action)

        self._prev_action = action.copy()

        info = [{} for _ in range(self.num_envs)]
        for i in range(self.num_envs):
            self._rewards[i].append(self._reward[i])

        ### set info data to return ###
        for k in np.where(self._done)[0]:
            # terminal observations -- first 2 are for PPO algo to use for GAE.
            info[k]["terminal_observation"] = self._obs[k].copy()
            info[k]["terminal_global_observation"] = self._drone_pos[k].copy()
            info[k]["terminal_global_rpy"] = self._wrapper.rpy_euler[k].numpy().copy()
            info[k]["TimeLimit.truncated"] = self._done_reason[k] == "TimeLimit.truncated"
            info[k]["termination_reason"] = self._done_reason[k]
            info[k]["episode"] = {
                "r": float(np.sum(self._rewards[k])),
                "l": len(self._rewards[k])
            }
            self.ep_success.append(self._done_reason[k] == "complete")

        ### reset all done environments ###
        done_arr = self._done.copy()
        self.reset(np.where(self._done)[0])

        return self._obs.copy(), self._reward.copy(), \
            done_arr, info

    def reset(self, i: list[int] = None):
        """Resets drone. Takes in a list of indices of envs to reset."""
        if i is None:
            i = np.arange(0, self.num_envs)
        elif len(i) == 0:
            return

        ### RESET DRONE AND STATE ###
        spawn = torch.zeros((len(i), 3), dtype=torch.float32)
        spawn[:, 2] = -0.4
        drone_state = self._wrapper.reset(i, randomize=True, domain_rand=self._domain_rand, spawnpoint=spawn)
        self._obs[i, XYZ] = self._goal[i]

        self._prev_action[i] = 0
        self._done[i] = np.zeros_like(self._done[i])
        for k in i:
            self._rewards[k] = []

        self._compute_observations(np.zeros((self.num_envs, 4), dtype=np.float32), drone_state, i)

        return self._obs.copy()

    def _compute_reward(self, action: np.ndarray):
        """Computes pos/neg reward of the hover task."""
        ### termination clauses ###
        # episode limit reached
        ep_lens = np.array([len(self._rewards[i]) for i in range(self.num_envs)], dtype=np.int16)
        timeout = ep_lens+1 == self.ep_limit
        self._done[timeout] = True
        self._reward[timeout] = 0.0
        for k in np.where(timeout)[0]:
            self._done_reason[k] = "TimeLimit.truncated"

        # crashed: AGL < 0.1m or above 30m AGL ceiling or obstacle within drone radius
        crashout_val = np.where(ep_lens < 100, 0.1, 0.5)
        crashed = (self._obs[:, ELEV.start] < crashout_val) | (self._obs[:, ELEV.start+1] < 0.0)

        self._done[crashed] = True
        for k in np.where(crashed)[0]:
            self._done_reason[k] = "crash"
        self._reward[self._done & crashed] = -150.0

        pos_err = np.linalg.norm(self._obs[:, XYZ], axis=1)
        complete = timeout & ~crashed & (pos_err < 0.5)
        self._reward[complete] = 50.0
        for k in np.where(complete)[0]:
            self._done_reason[k] = "complete"
        
        excess_change = np.maximum(0.0, np.abs(action[~self._done] - self._prev_action[~self._done]) - 0.5).sum(axis=1)
        self._reward[~self._done] = (
            -0.1 * pos_err[~self._done] +
            -0.001 * np.linalg.norm(self._obs[~self._done, LIN_VEL], axis=1) +
            -0.001 * np.linalg.norm(self._obs[~self._done, ANG_VEL], axis=1) +
            -0.01 * excess_change +
            1.0  # survival bonus
        )

    def _compute_observations(self, action: np.ndarray, drone_state: tuple, i: list[int] = None):
        """Compute observations of drone state / telemetry data."""
        if i is None:
            i = np.arange(0, self.num_envs)

        ### update all drone state observations ###
        xyz, lin_vel, ang_vel, R  = drone_state

        R_np = R.numpy()[i]
        self._drone_pos[i] = xyz.numpy()[i]
        xyz_np = self._goal[i] - self._drone_pos[i, XYZ]
        agl = -self._drone_pos[i, 2]

        self._obs[i, XYZ] = np.einsum('nji,nj->ni', R_np, xyz_np)  # world -> drone relative body
        self._obs[i, ELEV] = np.column_stack((agl, 30.0 - agl))
        self._obs[i, ROT] = R.reshape(-1, 9).numpy()[i]
        self._obs[i, LIN_VEL] = np.einsum('nji,nj->ni', R_np, lin_vel.numpy()[i])
        self._obs[i, ANG_VEL] = ang_vel.numpy()[i]
        self._obs[i, PREV_A] = action[i]
                
    def curriculum_callback(self):
        """Increase # of obstacles if consistently successful during training."""
        ### if success over 70% add DR
        if self.success_rate >= 0.70:
            self._domain_rand = True
            self.ep_success.clear()
