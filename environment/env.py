from stable_baselines3.common.vec_env import VecEnv
from drone.drone import Drone
from gymnasium import spaces
import numpy as np
from utils.camera import Camera
from utils.lidar import RPlidar
from collections import deque
from abc import abstractmethod


class DroneEnv(VecEnv):
    """Custom gymnasium superclass for a drone environment."""
    def __init__(
            self, 
            num_obs, 
            num_act, 
            ep_limit, 
            num_envs, 
            need_cam: bool = False, 
            need_lidar: bool = False, 
            max_memory_space: int = 500,
            gamma: float = 0.999
         ):
        self._wrapper = Drone(num_envs)

        ### PPO VARS ###
        self.obs_size = num_obs
        self.acts_size = num_act
        self.num_envs = num_envs

        self.observation_space = spaces.Box(
            np.ones(self.obs_size) * -np.inf,
            np.ones(self.obs_size) * np.inf, dtype=np.float32
        )
        self._obs = np.zeros((self.num_envs, self.obs_size), dtype=np.float32)

        # [continous thrust, roll, pitch, yaw body rates]
        self.action_space = spaces.Box(
            low=np.ones(self.acts_size) * -1.,
            high=np.ones(self.acts_size) * 1.,
            dtype=np.float32
        )
        super().__init__(self.num_envs, self.observation_space, self.action_space)

        self.ep_limit = ep_limit
        
        self._reward = np.zeros(self.num_envs, dtype=np.float32)
        self._rewards = [[] for _ in range(self.num_envs)]
        self.ep_success = deque(maxlen=max_memory_space)

        self._done = np.zeros((self.num_envs,), dtype=bool)
        self._done_reason = ["" for _ in range(self.num_envs)]
        self._cur_episodes = np.zeros((self.num_envs,), dtype=np.int16)
        self._domain_rand = False
        self.gamma = gamma

        ### drone addons ###
        self._lidar = None
        self._camera = Camera() if need_cam else None
        self.groundfinder_fov = 59

        # 48 lidar sectors: normalized range, 1 touching, 0 clear
        if need_lidar:
            self._lidar = RPlidar()
            self._lidar_ranges = np.zeros((self.num_envs, self._lidar.n_sectors), dtype=np.float32)  # unnormalized

        ### drone state
        self._drone_pos = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._drone_floor = np.zeros((self.num_envs,), dtype=np.float32)
        self._prev_action = np.zeros((self.num_envs, self.acts_size), dtype=np.float32)

        self.sim_dt = self._wrapper.dt

    @abstractmethod
    def step(self, action: np.ndarray):
        """Computes step of quadrotor in the environment.

        Args:
            action: [normalized_thrust, roll, pitch, yaw body rates]
        Returns:
            observation, reward, done, env information
        """
        raise NotImplementedError("Implement step")

    @abstractmethod
    def reset(self, i: list[int] = None):
        """Resets drone. Takes in a list of indices of envs to reset."""
        raise NotImplementedError("Implement reset")

    @abstractmethod
    def _compute_reward(self, action: np.ndarray):
        """Compute reward of current task for drone."""
        raise NotImplementedError("Implement _compute_reward")

    @abstractmethod
    def _compute_observations(self, action: np.ndarray, drone_state: tuple, i: list[int] = None):
        """Compute observations of drone state / telemetry data."""
        raise NotImplementedError("Implement _compute_observations")

    @abstractmethod
    def curriculum_callback(self):
        raise NotImplementedError("Implement curriculum_callback")
        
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

#    @property
#    def render_mode(self):
#        return None

    @property
    def drone_pos(self):
        return self._drone_pos.copy()

    @property
    def lidar_ranges(self):
        return getattr(self, "_lidar_ranges", np.zeros(self.num_envs,)).copy()

    @property
    def drone_rpy(self):
        return self._wrapper.rpy_euler.numpy().copy()

    @property
    def success_rate(self) -> float:
        """Returns success rate of current rollout."""
        if not self.ep_success:
            return 0.0
        success_rate = sum(self.ep_success) / len(self.ep_success)
        return success_rate