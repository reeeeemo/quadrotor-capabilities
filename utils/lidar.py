import numpy as np

class RPlidar:
    def __init__(self):
        self.frequency = 10  # hz
        self.range_radius = 12  # m
        self.n_sectors = 48

    def measure(self, obstacles: np.ndarray, drone_pos: np.ndarray, drone_yaws: np.ndarray, tree_radius: float = 0.5):
        """Exact nearest range per angular sector, body frame, clockwise from the nose."""
        rel_obs = obstacles[:, :, :2] - drone_pos[:, None, :2]
        rel_dist = np.linalg.norm(rel_obs, axis=-1)
        cur_bearing = np.arctan2(rel_obs[..., 1], rel_obs[..., 0]) - drone_yaws[:, None]
        half_w = np.arcsin(np.clip(tree_radius / np.maximum(rel_dist, 1e-6), 0, 1))
        _range = np.maximum(rel_dist - tree_radius, 0)

        ### sector center angles, clockwise from the nose ###
        width = np.pi / self.n_sectors
        centers = np.arange(self.n_sectors) * 2 * width
        difference = cur_bearing[:, None, :] - centers[None, :, None]
        difference = (difference + np.pi) % (2 * np.pi) - np.pi

        ### return nearest obstacle surface per sector, r_max if none in range ###
        overlap = np.abs(difference) <= half_w[:, None, :] + width
        overlap &= _range[:, None, :] <= self.range_radius
        return np.where(overlap, _range[:, None, :], self.range_radius).min(axis=-1)

    def measure_ground(self, R: np.ndarray, ground_pts: np.ndarray, drone_pos: np.ndarray, plane_tol: float = 0.15):
        n_envs = len(drone_pos)
        ranges = np.full(
            (n_envs, self.n_sectors),
            self.range_radius,
            dtype=np.float32
        )
        near = (
            np.linalg.norm(
                ground_pts[..., :2] - drone_pos[:, None, :2],
                axis=-1
            ) <= self.range_radius
        )
        env_ids, pt_ids = np.nonzero(near)
        if env_ids.size == 0:
            return ranges
        
        rel_world = ground_pts[env_ids, pt_ids] - drone_pos[env_ids]
        rel_body = np.einsum("nji,nj->ni", R[env_ids], rel_world)
        
        distance = np.linalg.norm(rel_body, axis=-1)
        valid = (
            (np.abs(rel_body[:, 2]) <= plane_tol) & (distance <= self.range_radius)
        )
        if not np.any(valid):
            return ranges
        
        bearing = np.arctan2(rel_body[:, 1], rel_body[:, 0])
        sector_width = 2 * np.pi / self.n_sectors
        sectors = (
            np.rint(np.mod(bearing, 2*np.pi) / sector_width).astype(np.intp)
            % self.n_sectors
        )
        np.minimum.at(
            ranges,
            (env_ids[valid], sectors[valid]),
            distance[valid],
        )
        return ranges
