import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.transforms import Bbox
from utils.filter import CertaintyKalmanFilter
from utils.perlin import PerlinNoise

class Grid:
    """
        [n x m] grid given a polygon boundary.

        Supports batching, object generation, and heightmaps for both ground and tree canopies.

        Parameters
        ----------
        polygon : ndarray
            batched initial polygons to generate fishnet boundary over
        max_n_objs : int
            maximum random objects to generate (-, i)
        
        Attributes
        ----------
        max_objs : int
            maximum random objects to generate (-, i)
        obj_cap : int
            current cap of random objects to generate (-, i)
        obj_min : int
            minimum # of random objects to generate (i, -)
        n_envs : int
            # of environments batched
        num_objs : ndarray
            current number of objects per grid
        obj_xyz : ndarray
            current xyz of objects per grid
        cell_size : int
            size in (m) of cells
        polygon : ndarray
            all initial polygons
        (xmins, xmaxs) : (ndarray, ndarray)
            list of all minimum and maximum x values in grids
        (ymins, ymaxs) : (ndarray, ndarray)
            list of all minimum and maximum y values in grids
        n_cols : int
            number of total grid columns
        n_rows : int
            number of total grid rows
        cells : ndarray
            lower left corner of each cell
        filter : CertaintyKalmanFilter
            kalman filter for producing certainty/confidence of surveyed/objects or not
        polygon_path : list
            list of each grid's polygon in Path for intersection tests (inside or not)
        inside_cells : ndarray
            each grid's cells that are inside of the polygon
        noiser : PerlinNoise
            perlin noiser for generating noisemaps of terrain / ceilings
        terrain_amp : ndarray
            amplitude of noiser
        terrain_freq : ndarray
            frequency of noiser
        cell_heights : ndarray
            heights of each cell 
        (cell_cx, cell_cy) : (ndarray, ndarray)
            x and y centers of each cell
        all_centers : ndarray
            [x, y] stacked centers of each cell
    """
    def __init__(self, polygon: np.ndarray, max_n_objs: int):
        if polygon.ndim != 3:
            raise ValueError("Inputted Polygon must be batched!")
            return

        self.max_objs = max_n_objs
        self.obj_cap = 0
        self.obj_min = 0
        self.n_envs = polygon.shape[0]
        self.num_objs = np.full((self.n_envs,), self.max_objs)
        self._obj_xyz = np.zeros((self.n_envs, self.max_objs, 3), dtype=np.float32)
        self.cell_size = 3

        ### create fishnet grid of polygon ###
        self.polygon = polygon
        self.xmins, self.ymins = polygon.min(axis=1).T
        self.xmaxs, self.ymaxs = polygon.max(axis=1).T

        self.n_cols = int(np.ceil(((self.xmaxs - self.xmins) / self.cell_size).max()))
        self.n_rows = int(np.ceil(((self.ymaxs - self.ymins) / self.cell_size).max()))

        # starts from bottom left #
        X = self.xmins[:, None, None] + np.arange(self.n_cols)[None, None, :] * self.cell_size
        Y = self.ymins[:, None, None] + np.arange(self.n_rows)[None, :, None] * self.cell_size
        X = np.broadcast_to(X, (self.n_envs, self.n_rows, self.n_cols))
        Y = np.broadcast_to(Y, (self.n_envs, self.n_rows, self.n_cols))

        ### generate cells, cells inside the polygon, uncertainty values ###
        self.cells = np.stack([Y, X], axis=-1)  # lower left corner of each cell
        self.filter = CertaintyKalmanFilter((self.n_envs, self.n_rows, self.n_cols), R=0.5)

        self.polygon_path = [Path(p) for p in self.polygon]
        self.inside_cells = np.array([
            self.polygon_path[k].intersects_bbox(Bbox.from_bounds(x, y, self.cell_size, self.cell_size))
            for k in range(self.n_envs)
            for x, y in zip(X[k].ravel(), Y[k].ravel())
        ]).reshape(self.n_envs, self.n_rows, self.n_cols)
        offsets = (np.arange(3) + 0.5) * self.cell_size / 3
        ox, oy = np.meshgrid(offsets, offsets)
        sub_x = X[..., None] + ox.ravel()
        sub_y = Y[..., None] + oy.ravel()
        self.visibility_cell_pts = np.stack([sub_x, sub_y], axis=-1)  # n_envs, n_rows, n_cols, 9, 2
        self.ground_visibility_pts = np.zeros((self.n_envs, self.n_rows, self.n_cols, 9))
 
        ### heightmap variables ###
        self.noiser = PerlinNoise(seed=5)
        self.terrain_amp = np.zeros(self.n_envs, dtype=np.float32)
        self.terrain_freq = np.zeros(self.n_envs, dtype=np.float32)
        self.cell_heights = np.zeros((self.n_envs, self.n_rows, self.n_cols))

        ### generate cell centers ###
        self.cell_cx = X + self.cell_size / 2
        self.cell_cy = Y + self.cell_size / 2
        self._all_centers = np.stack([self.cell_cx, self.cell_cy], axis=-1).reshape(self.n_envs, -1, 2)

        self.reset()
        
    def reset(self, i: list[int] = None):
        """Reset all variables and re-generate gridmap."""
        if i is None:
            i = np.arange(0, self.n_envs)
        self.filter.reset(i)

        self.num_objs[i] = np.random.randint(self.obj_min, self.obj_cap + 1, (len(i),), dtype=int)

        for k in i:
            self.noiser.reset(seed=np.random.randint(0, 100_000))
            self.terrain_amp[k] = np.random.uniform(0.0, 5.0)
            self.terrain_freq[k] = np.random.uniform(1/40, 1/10)

            self.cell_heights[k] = self.noiser.noise(
                self._all_centers[k],
                amplitude=self.terrain_amp[k],
                frequency=self.terrain_freq[k],
            ).reshape(self.n_rows, self.n_cols)
        self.ground_visibility_pts[i] = np.repeat(
            -self.cell_heights[i][..., None], 9, axis=-1
        )

        self.generate_objects(i)
        

    def generate_objects(self, i: list[int] = None):
        """Generates objects within the polygon boundaries."""
        if i is None:
            i = np.arange(0, self.n_envs)
        n_i = len(i)
        xyz = np.full((n_i, self.max_objs, 3), np.nan, dtype=np.float32)
        
        scores = np.where(self.inside_cells[i], np.random.rand(n_i, self.n_rows, self.n_cols), np.inf)
        cells = np.argsort(scores.reshape(n_i, -1), axis=1)
        cx, cy = self.cell_cx[i].reshape(n_i, -1), self.cell_cy[i].reshape(n_i, -1)
        h = self.cell_heights[i].reshape(n_i, -1)
        
        for n, k in enumerate(i):
            ### inside: pick a random cell center and its height then perturb the xy ###
            n_in = int(0.6 * self.num_objs[k])
            c = cells[n, :n_in]
            xyz[n, :n_in, 0] = cx[n, c] + np.random.uniform(-self.cell_size / 2, self.cell_size / 2, n_in)
            xyz[n, :n_in, 1] = cy[n, c] + np.random.uniform(-self.cell_size / 2, self.cell_size / 2, n_in)
            xyz[n, :n_in, 2] = -h[n, c]
            
            ### outside: uniform in a 10m band around polygons ###
            n_out = self.num_objs[k] - n_in
            low = (self.xmins[k] - 10.0, self.ymins[k] - 10.0)
            high = (self.xmaxs[k] + 10.0, self.ymaxs[k] + 10.0)
            pts = np.random.uniform(low, high, (n_out * 4, 2))
            pts = pts[~self.polygon_path[k].contains_points(pts)][:n_out]
            xyz[n, n_in:n_in + len(pts), :2] = pts
            xyz[n, n_in:n_in + len(pts), 2] = 0.0
            
            ### keep clear of the spawn area (+-5m around polygon origin)
            near = (np.abs(xyz[n, :, 0] - self.xmins[k]) < 6.0) & (np.abs(xyz[n, :, 1] - self.ymins[k]) < 6.0)
            xyz[n, near] = np.nan
        self._obj_xyz[i] = xyz
            
    def update_certainties(self, idx, detected: int, noise=None):
        return self.filter.step(z=detected, i=idx, R=noise)
    
    def get_cur_cell(self, x, y, i: list[int] = None):
        if i is None:
            i = np.arange(0, self.n_envs)

        x, y = np.atleast_1d(x), np.atleast_1d(y)
        shape = (-1,) + (1,) * (x.ndim - 1)
        xmin, ymin = np.reshape(self.xmins[i], shape), np.reshape(self.ymins[i], shape)
        cols = ((x - xmin) // self.cell_size).astype(int)
        rows = ((y - ymin) // self.cell_size).astype(int)
        valid = (rows >= 0) & (rows < self.n_rows) & (cols >= 0) & (cols < self.n_cols)
        return rows, cols, valid

    def plot(self, idx: int = 0):
        """Showcase a plotted figure of grid, polygon, and placed objects w/certainty principle."""
        ### plot fishnet grid ###
        fig, ax = plt.subplots(figsize=(4, 3))
        xe = self.xmins[idx] + np.arange(self.n_cols + 1) * self.cell_size
        ye = self.ymins[idx] + np.arange(self.n_rows + 1) * self.cell_size
        pts = self.cells[idx][self.inside_cells[idx]]
        ax.scatter(pts[:, 1], pts[:, 0], linewidths=0.01)
        ax.pcolormesh(xe, ye, self.certainties[idx], edgecolors='k', alpha=0.5)
        ax.fill(*self.polygon[idx].T, alpha=0.3)

        ### scatter objects ###
        obj = self._obj_xyz[idx]
        ax.plot(obj[:, 0], obj[:, 1], marker='o', color='g', linestyle='none')
        return fig

    @property
    def certainties(self):
        return self.filter.x
    
    @property
    def confidence(self):
        return 1 - self.filter.P  # 0: no evidence, 1 otherwise
    
    @property
    def obj_xyz(self):
        return self._obj_xyz

    def height(self, x, y, radius, i: list[int] = None):
        """Get maximum height of ground in a radius."""
        if i is None:
            i = np.arange(0, self.n_envs)

        x, y, rad = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(radius)
        r, c, _ = self.get_cur_cell(x, y, i)
        r = np.clip(r, 0, self.n_rows-1)[:, None, None]
        c = np.clip(c, 0, self.n_cols-1)[:, None, None]

        k = np.ceil(rad / self.cell_size)[:, None, None]
        rr = np.arange(self.n_rows)[None, :, None]
        cc = np.arange(self.n_cols)[None, None, :]
        window = (np.abs(rr - r) <= k) & (np.abs(cc - c) <= k)
        heights = self.cell_heights[i].reshape(-1, self.n_rows, self.n_cols)
        return np.where(window, heights, -np.inf).max(axis=(1, 2))


if __name__ == "__main__":
    grid = Grid(np.array([[[0,0],[30,5],[25,20],[5,15]]], dtype=np.float32), 250)
    grid.plot()
    plt.show(block=True)