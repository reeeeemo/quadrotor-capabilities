from stable_baselines3.common.vec_env import VecEnv
from gymnasium import spaces
from drone.drone import Drone
import numpy as np
import torch
from environment.grid import Grid
from utils.camera import Camera
from utils.lidar import RPlidar
from collections import deque

XY = slice(0, 2)
ELEV = slice(2, 4)
ROT = slice(4, 13)
LIN_VEL = slice(13, 16)
ANG_VEL = slice(16, 19)
PREV_A = slice(19, 23)
OBSTACLES = slice(23, 71)  # 48 lidar sectors


class DroneEnv(VecEnv):
    """Custom gymnasium environment that simulates a drone surveying a field.

    Allows for multiple environments.

    Parameters
    ----------
    init_polygon : ndarray
        intial user-drawn polygon
    num_envs : int
        number of environments to run
    init_objs : int
        max number of objects initially to hit during curriculum learning (i, -)
    max_objs_target : int
        max number of objects to hit during curriculum learning (-, i)
    max_memory_space : int
        amount of deque space to verify % of completeness for curriculum learning
    
    Attributes
    ----------
    wrapper : Drone
        underlying quadrotor wrapper for movement
    obs_size : int
        size of total observation space for policy
    acts_size : int
        size of total action space for policy
    num_envs : int
        number of environments to run
    ep_limit : int
        time limit for inference
    max_objs : int
        max number of objects to hit during curriculum learning (-, i)
    drone_radius : float
        general safety radius around drone to not hit else failure
    camera : Camera
        camera for surveying and observing surroundings (vectorized)
    lidar : RPlidar
        lidar for surveying obstacles / debris (vectorized)
    obs : ndarray
        current observations for each env
    drone_pos : ndarray
        global drone pos in world-frame
    k_obstacles : ndarray
        list of top k closest obstacles
    lidar_ranges : ndarray
        list of normalized lidar outputs for each env (grouped in sectors)
    observation_space : Box
        allowed observation space for policy
    action_space : Box
        allowed action space for policy
    reward : ndarray
        current episode reward for each environment
    rewards : list
        all rewards in episode given for each environment
    ep_success : deque
        revolving deque of successful/not episodes to evaluate for % of completeness
    done : ndarray
        whether each environment is done or not
    done_reason : list
        list for each env of how episode ended
    prev_action : ndarray
        previous action of drone for each environment
    prev_dist : ndarray
        previous distance crossed in one action for each env
    cur_episodes : ndarray
        current step # for each env
    info_gain : ndarray
        sums of new confidence value after surveying a step for each env
    cells_done : ndarray
        array of all cells currently completed for each env
    visible_objs : ndarray
        all current visible objects to the camera for each env
    grid : Grid
        each env's polygon in a fishnet grid to survey
    cur_cell : ndarray
        current cell target for each env's PBRS reward
    field_center : ndarray
        center of entire polygon for out of bound checks
    d_floor : ndarray
        minimum elevation found via rangefinder else drone crash
    rangefinder_fov : int
        fov of LIDAR for ground
    sim_dt : float
        simulation deltatime
    gamma : float
        reward discount for PPO
    """
    def __init__(self, init_polygon: np.ndarray, num_envs: int = 10, init_objs: int = 0, max_objs_target: int = 66, max_memory_space: int = 500):
        self._wrapper = Drone(num_envs)

        ### PPO OBS / ACTION VARS ###
        self.obs_size = 23 + 48 # 71
        self.acts_size = 4
        self.num_envs = num_envs
        self.ep_limit = 6000
        self.max_objs = max_objs_target
        self._drone_radius = 0.4  # originally 0.3
        
        self._camera = Camera()
        self._lidar = RPlidar()

        self._obs = np.zeros((self.num_envs, self.obs_size), dtype=np.float32)
        self._drone_pos = np.zeros((self.num_envs, 3), dtype=np.float32)
        
        # 48 lidar sectors: normalized range, 1 touching, 0 clear
        self._k_obstacles = np.zeros((self.num_envs, self._lidar.n_sectors), dtype=np.float32)
        self._lidar_ranges = np.zeros((self.num_envs, self._lidar.n_sectors), dtype=np.float32)  # unnormalized

        # [dx, dy] drone relative to target cell
        # [agl, 30-agl] rangefinder elevation / ceiling
        # 9d rot mat for [roll pitch yaw]
        # [x_vel, y_vel, z_vel]
        # [roll_vel, pitch_vel, yaw_vel]
        # [prev_thrust, prev_roll, prev_pitch, prev_yaw]
        # 48 lidar sector ranges (body frame, normalized)
        self.observation_space = spaces.Box(
            np.ones(self.obs_size) * -np.inf,
            np.ones(self.obs_size) * np.inf, dtype=np.float32
        )

        # [continous thrust, roll, pitch, yaw body rates]
        self.action_space = spaces.Box(
            low=np.ones(self.acts_size) * -1.,
            high=np.ones(self.acts_size) * 1.,
            dtype=np.float32
        )

        self._reward = np.zeros(self.num_envs, dtype=np.float32)
        self._rewards = [[] for _ in range(self.num_envs)]
        self.ep_success = deque(maxlen=max_memory_space)
        

        ### STATE VARIABLES ###
        self._done = np.zeros((self.num_envs,), dtype=bool)
        self._done_reason = ["" for _ in range(self.num_envs)]
        self._prev_action = np.zeros((self.num_envs, self.acts_size), dtype=np.float32)
        self._prev_dist = np.zeros((self.num_envs,), dtype=np.float32)
        self._cur_episodes = np.zeros((self.num_envs,), dtype=np.int16)
        self._info_gain = np.zeros(self.num_envs, dtype=np.float32)
        self._cells_done = np.zeros(self.num_envs, dtype=int)
        self._visible_objs = np.zeros((self.num_envs, self.max_objs), dtype=bool)
        self._domain_rand = False

        # setup grid environment
        if init_polygon.ndim == 2:
            init_polygon = np.repeat(init_polygon[None], num_envs, axis=0)
        self._grid = Grid(polygon=init_polygon, max_n_objs=self.max_objs)
        self._grid.obj_cap = init_objs
        self._cur_cell = np.stack([self._grid.xmins, self._grid.ymins], axis=1).astype(np.float32) 
        self._field_center = init_polygon.mean(axis=1).astype(np.float32)
        self._d_floor = np.zeros((self.num_envs,), dtype=np.float32)

        self.rangefinder_fov = 59
        self.sim_dt = self._wrapper.dt
        self.gamma = 0.999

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

        self._update_detections_grid(drone_state)
        self._compute_observations(action, drone_state)
        self._compute_reward(action)

        self._prev_action = action.copy()

        info = [{} for _ in range(self.num_envs)]
        for i in range(self.num_envs):
            self._rewards[i].append(self._reward[i])

        ### set info data to return ###
        for k in np.where(self._done)[0]:
            # terminal observations -- first 2 are for PPO algo to use.
            info[k]["terminal_observation"] = self._obs[k].copy()
            info[k]["terminal_global_observation"] = self._drone_pos[k].copy()
            info[k]["terminal_global_rpy"] = self._wrapper.rpy_euler[k].numpy().copy()
            info[k]["terminal_conf_mean"] = self._grid.confidence[k][self._grid.inside_cells[k]].mean()
            info[k]["TimeLimit.truncated"] = self._done_reason[k] == "TimeLimit.truncated"
            info[k]["termination_reason"] = self._done_reason[k]
            info[k]["terminal_lidar"] = self._lidar_ranges[k].copy()
            info[k]["episode"] = {
                "r": float(np.sum(self._rewards[k])),
                "l": len(self._rewards[k])
            }
            info[k]["terminal_confidence"] = self._grid.confidence[k].copy()
            
            self.ep_success.append(self._done_reason[k] == "complete")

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

        ### RESET GRID, WORLD VARS ###
        self._grid.reset(i)

        ### RESET DRONE AND STATE ###
        spawn = torch.zeros((len(i), 3), dtype=torch.float32)
        spawn[:, 0] = torch.as_tensor(self._grid.xmins[i])
        spawn[:, 1] = torch.as_tensor(self._grid.ymins[i])
        drone_state = self._wrapper.reset(i, randomize=True, domain_rand=self._domain_rand, spawnpoint=spawn)
        self._cur_cell[i] = self._wrapper.xyz[i, :2].numpy()

        self._prev_action[i] = 0
        self._done[i] = np.zeros_like(self._done[i])
        for k in i:
            self._rewards[k] = []

        # manually set height of drone to whatever current height is of spawnpoint.
        x, y = self._wrapper.xyz[i, 0].numpy(), self._wrapper.xyz[i, 1].numpy()
        floor = self._grid.height(x, y, self._grid.cell_size, i)
        self._wrapper.xyz[i, 2] = -torch.as_tensor(floor + 0.4, dtype=torch.float32)
        
        self._k_obstacles[i] = 0.0

        self._update_detections_grid(drone_state, i)
        self._compute_observations(np.zeros((self.num_envs, 4), dtype=np.float32), drone_state, i)

        return self._obs.copy()

    def _compute_reward(self, action: np.ndarray):
        ### termination clauses ###
        # episode limit reached
        ep_lens = np.array([len(self._rewards[i]) for i in range(self.num_envs)], dtype=np.int16)
        timeout = ep_lens+1 == self.ep_limit
        self._done[timeout] = True
        for k in np.where(timeout)[0]:
            self._done_reason[k] = "TimeLimit.truncated"

        # crashed: AGL < 0.1m or above 30m AGL ceiling or obstacle within drone radius
        R = self._obs[:, ROT].reshape(self.num_envs, 3, 3)
        
        crashout_val = np.where(ep_lens < 100, 0.1, 0.5)
        
        crashed = (self._obs[:, ELEV.start] < crashout_val) | (self._obs[:, ELEV.start+1] < 0.0)
        tree_crashed = self._lidar_ranges[:].min(axis=1) <= self._drone_radius

        crashed |= tree_crashed
        self._done[crashed] = True
        for k in np.where(crashed)[0]:
            self._done_reason[k] = "tree_crash" if tree_crashed[k] else "ground_crash"
            
        # if drone flies outside from geofenced area
        # specifically for stopping pbrs reward from flipping if it goes too far determinstically
        d_field = np.linalg.norm(self.drone_pos[:, :2] - self._field_center, axis=1)
        lost = (d_field > 80.0) | (self.drone_pos[:, 2] < -100.0)
        self._done[lost] = True
        for k in np.where(lost)[0]:
            self._done_reason[k] = "lost"
            
        # if all grid cells have a confidence level over 95%
        complete = ((self._grid.confidence > 0.95) | ~self._grid.inside_cells).all(axis=(1, 2))
        self._done[complete] = True
        for k in np.where(complete)[0]:
            self._done_reason[k] = "complete"
            
        
        self._reward[self._done & (crashed | lost)] = -150.0
        self._reward[self._done & timeout & ~complete] = 0.0
        
        excess_change = np.maximum(0.0, np.abs(action[~self._done] - self._prev_action[~self._done]) - 0.5).sum(axis=1)


        # per-timestep reward, distance uses potential-based reward shaping
        # distance towards closest cell is merely a guideline for navigating cells
        # note that the main reward stems from maximizing certainty in a cell.
        # also give rew if any grid cell has just crossed the confidence threshold of 95% #
        # https://arxiv.org/pdf/2402.07411
        inside = self._grid.inside_cells
        n_left = (inside & (self._grid.confidence <= 0.95)).sum(axis=(1, 2))
        n_before = np.maximum(n_left + self._cells_done, 1)
        bonus = 20.0 / n_before * self._cells_done
        self._reward[self._done & complete] = 50.0 + bonus[self._done & complete]

        dist = np.linalg.norm(self._obs[:, XY], axis=1)
        
        ### penalty for closing in too fast to a obstacle ###
        # get distance towards obstacle
        rel = self._grid.obj_xyz[:, :, :2] - self._drone_pos[:, None, :2]
        d = np.linalg.norm(rel, axis=-1)
        vel = self._wrapper.lin_vel[:, :2].numpy()
        
        # find closing distance and if its less than 1 second until impact, give a negative rew
        closing = np.einsum('nj,nkj->nk', vel, rel / np.maximum(d, 1e-6)[..., None])
        gap = d - 0.5 - self._drone_radius
        ttc = np.where(closing > 0.1, gap /closing, np.inf)  # closing distance will cause collision
        ttc = np.nan_to_num(np.nanmin(np.where(np.isfinite(d), ttc, np.inf), axis=1), nan=np.inf)
        ttc_pen = np.clip(1.0 - ttc / 1.0, 0.0, 1.0) ** 2  # less than 1 second until impact
        
        self._reward[~self._done] = (
            bonus[~self._done] + 
            self._info_gain[~self._done] +
            0.5 * (self._prev_dist[~self._done] - self.gamma * dist[~self._done]) +
            -0.001 * np.linalg.norm(self._obs[~self._done, LIN_VEL], axis=1) +
            -0.1 * ttc_pen[~self._done] + 
            -0.001 * np.linalg.norm(self._obs[~self._done, ANG_VEL], axis=1) +
            -0.01 * excess_change #np.linalg.norm(action[~self._done] - self._prev_action[~self._done], axis=1)
        )

    def _compute_observations(self, action: np.ndarray, drone_state: tuple, i: list[int] = None):
        """Compute observations of drone state / telemetry data."""
        if i is None:
            i = np.arange(0, self.num_envs)

        ### update all drone state observations ###
        self._prev_dist[i] = np.linalg.norm(self._obs[i, XY], axis=1)
        xyz, lin_vel, ang_vel, R  = drone_state

        # get rotation matrix in yaw only body
        R_np = R.numpy()[i]
        yaw = np.arctan2(R_np[:, 1, 0], R_np[:, 0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # yaw only body - world
        self._drone_pos[i] = xyz.numpy()[i]
        d_xy = self._cur_cell[i] - self._drone_pos[i, :2]

        self._obs[i, XY] = np.einsum('nji,nj->ni', Rz, d_xy)
        self._obs[i, ROT] = R.reshape(-1, 9).numpy()[i]
        self._obs[i, LIN_VEL] = np.einsum('nji,nj->ni', R_np, lin_vel.numpy()[i])
        self._obs[i, ANG_VEL] = ang_vel.numpy()[i]
        self._obs[i, PREV_A] = action[i]
                
        ### update all grid-based observations
        n_i = len(i)
        ks = np.arange(n_i)[:, None]
        xyz = self._drone_pos[i]
        conf = self._grid.confidence[i]

        ### mimic ground rangefinder LIDAR ###
        def get_cur_elevation():
            radius = np.maximum(0, -xyz[:, 2]) * np.tan(np.radians(self.rangefinder_fov / 2))
            self._d_floor[i] = self._grid.height(xyz[:, 0], xyz[:, 1], radius, i)
            agl = np.maximum(0, -xyz[:, 2] - self._d_floor[i])
            
            # get lowest elevation -- either point of arm at an angle or lander gear
            R = R_np.reshape(len(i), 3, 3)
            arm_drop = self._wrapper.L * np.sqrt(R[:, 2, 0]**2 + R[:, 2, 1]**2)
            lander_drop = self._wrapper.lander_length * np.maximum(R[:, 2, 2], 0.0)
            lowest_clearance = agl - np.maximum(arm_drop, lander_drop)
            return np.stack([lowest_clearance, 30.0 - agl], axis=1)

        self._obs[i, ELEV] = get_cur_elevation()

        ### mimic rotating 2D lidar for obstacles using exact sectors ###
        # 0 to 1 normalization scheme
        def get_lidar_scan():
            tree_ranges = self._lidar.measure(self._grid.obj_xyz[i], xyz, yaw)
            
            ground_xy = self._grid.visibility_cell_pts[i].reshape(len(i), -1, 2)
            ground_z = self._grid.ground_visibility_pts[i].reshape(len(i), -1)
            ground_pts = np.concatenate([ground_xy, ground_z[..., None]], axis=-1)
            ground_ranges = self._lidar.measure_ground(R_np, ground_pts, xyz)
            
            ranges = np.minimum(tree_ranges, ground_ranges)
            self._lidar_ranges[i] = ranges

            #h = self._lidar.range_radius / 2
            #return (ranges - h) / h
            R = self._lidar.range_radius
            return np.clip((R - ranges) / (R - self._drone_radius), 0.0, 1.0)

        self._k_obstacles[i] = get_lidar_scan()

        def get_top_lowest_conf_cell():
            # get distance and make a mask so any cell picked is not overtop of the camera
            # tiebreaker is whether its under 95% confidence
            dist = np.hypot(self._grid.cell_cx[i] - xyz[:, 0, None, None], self._grid.cell_cy[i] - xyz[:, 1, None, None])
            near_edge = np.maximum(self._grid.cell_size, -xyz[:, 2] / np.tan(np.radians(self._camera.tilt_degree + 29)))
            viewable = dist > near_edge[:, None, None]
        
            conf_m = np.where(self._grid.inside_cells[i] & viewable, conf > 0.95, np.inf)
            order = np.lexsort((dist.reshape(n_i, -1), conf_m.reshape(n_i, -1)), axis=-1)[:, :1]
            rows, cols = np.unravel_index(order, (self._grid.n_rows, self._grid.n_cols))
            cx, cy = self._grid.cell_cx[i][ks, rows, cols], self._grid.cell_cy[i][ks, rows, cols]

            return (
                cx, cy
            )

        cell_center_x, cell_center_y = get_top_lowest_conf_cell()

        ### switch targets if high-confidence or arrived ###
        cur_r, cur_c, _ = self._grid.get_cur_cell(self._cur_cell[i, 0], self._cur_cell[i, 1], i)
        done_with_it = conf[ks[:, 0], cur_r, cur_c] > 0.95
        arrived = np.linalg.norm(self._cur_cell[i] - xyz[:, :2], axis=1) < self._grid.cell_size
        sw = done_with_it | arrived
        self._cur_cell[i[sw]] = np.stack([cell_center_x[sw, 0], cell_center_y[sw, 0]], axis=1)
        self._obs[i[sw], XY] = np.einsum('nji,nj->ni', Rz[sw], self._cur_cell[i[sw]] - xyz[sw, :2])
        self._prev_dist[i[sw]] = np.linalg.norm(self._obs[i[sw], XY], axis=1)

        self._obs[i, OBSTACLES] = self._k_obstacles[i].reshape(len(i), -1)

        
    def _update_detections_grid(self, drone_state, i: list[int] = None):
        """Update grid certainty levels with any detected objects in camera's frustum."""
        if i is None:
            i = np.arange(0, self.num_envs)

        ### step through each grid/camera, find visible objects and update certainties
        xyz_t, _, _, R_t = drone_state
        xyz_all, R_all = xyz_t.numpy(), R_t.numpy()
        seen = np.zeros((self.num_envs, self._grid.n_rows, self._grid.n_cols))
        det = np.zeros_like(seen, dtype=bool)

        for j in i:
            xyz, R = xyz_all[j], R_all[j]

            self._visible_objs[j] = self._camera.visible(
                xyz, R, self._grid.obj_xyz[j], self._grid.obj_xyz[j]
            )
            est, _ = self._camera.measure(xyz, R, self._grid.obj_xyz[j][self._visible_objs[j]])
            rows, cols, valid = self._grid.get_cur_cell(est[:, 0], est[:, 1], j)
            det[j, rows[valid], cols[valid]] = True

            ### view all 9 subpoints around a center and determine whether area is visible ###
            sub = self._grid.visibility_cell_pts[j].reshape(-1, 2)
            z = np.repeat(-self._grid.cell_heights[j].ravel(), 9)
            seen[j] = self._camera.visible(
                pos=xyz, R=R, 
                pts=np.column_stack([sub, z]), #np.column_stack([self._grid._all_centers[j], -self._grid.cell_heights[j].ravel()]),
                obj_xy_world=self._grid.obj_xyz[j]
            ).reshape(self._grid.n_rows, self._grid.n_cols, 9).mean(-1) * self._grid.inside_cells[j]

        rng = np.linalg.norm(np.stack([
            self._grid.cell_cx - xyz_all[:, 0, None, None],
            self._grid.cell_cy - xyz_all[:, 1, None, None],
            -self._grid.cell_heights - xyz_all[:, 2, None, None],
        ], axis=-1), axis=-1)
        R_meas = (1 + 3 * (rng / 28.0) ** 2)

        before = self._grid.confidence
        self._grid.update_certainties(
            np.nonzero(seen), 
            det[seen > 0].astype(np.float32), 
            noise=R_meas[seen > 0] / seen[seen > 0])  # division by amount of cell that is seen
        self._info_gain[i] = (self._grid.confidence - before)[i].sum(axis=(1, 2))
        crossed = (before <= 0.95) & (self._grid.confidence > 0.95) & self._grid.inside_cells
        self._cells_done[i] = crossed[i].sum(axis=(1, 2))
    
    def curriculum_callback(self):
        """Increase # of obstacles if consistently successful during training."""
        if not self.ep_success:
            return

        success_rate = sum(self.ep_success) / len(self.ep_success)
        
        ### if success over 50% make harder obstacles
        if success_rate >= 0.50:
            self._grid.obj_cap = min(self._grid.obj_cap + 15, self.max_objs)
            self.ep_success.clear()
        
        if self._grid.obj_cap == self.max_objs:
            self._domain_rand = True
    
    def step_async(self, actions):
        self._async_actions = actions

    def step_wait(self):
        return self.step(self._async_actions)

    def get_attr(self, attr_name, indices=None):
        num = len(indices) if indices is not None else self.num_envs
        if hasattr(self, attr_name):
            return [getattr(self, attr_name)] * num
        return [None] * num

    def set_attr(self, attr_name, val, indices=None):
        raise RuntimeError('This method is not implemented')

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise RuntimeError('This method is not implemented')

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def close(self):
        print("closed")

    @property
    def render_mode(self):
        return None

    @property
    def drone_pos(self):
        return self._drone_pos.copy()

    @property
    def lidar_ranges(self):
        return self._lidar_ranges.copy()

    @property
    def drone_rpy(self):
        return self._wrapper.rpy_euler.numpy().copy()
    
if __name__ == "__main__":
    env = DroneEnv(
        init_polygon=np.array([[[0,0],[30,5],[25,20],[5,15]]], dtype=np.float32),
        num_envs=1
    )
