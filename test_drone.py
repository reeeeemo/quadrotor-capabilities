from stable_baselines3.ppo import PPO
import numpy as np
import argparse
from pathlib import Path
import torch
import uuid
from glob import glob

from environment.survey_env import DroneSurveyEnv
from environment.hover_env import DroneHoverEnv
from utils.loggers.drone_logger import DroneLogger
from utils.normalize import SelectiveVecNormalize

import matplotlib.pyplot as plt

N_SEEDS = 5

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--task', type=str, choices=["survey", "hover"], default="survey",
                        help="what drone task to perform")
    parser.add_argument('--seed', type=int, default=0,
                        help="random seed")
    parser.add_argument('--w', type=str, required=True,
                        help="PPO weights")
    parser.add_argument('--wn', type=str, required=True,
                        help="VecNormalize weights")
    parser.add_argument('--rollouts', type=int, default=1,
                        help="number of rollouts to perform")
    return parser.parse_args()

def run_rollouts(model, env, save_path: Path, n_rollouts: int = 10, task: str = "survey"):
    """Run n amount of rollouts of the given environment and policy."""
    max_ep_len = env.ep_limit
    for n_roll in range(n_rollouts):
        if task == "survey":
            g = env.venv._grid
            conf = np.zeros((max_ep_len, g.n_rows, g.n_cols), dtype=np.float32)
            lidars = np.zeros((max_ep_len, 48))
        else: g = None

        traj = np.zeros((max_ep_len, 3), dtype=np.float32)
        rpy = np.zeros((max_ep_len, 3), dtype=np.float32)
        obs, done, ep_len = env.reset(), False, 0
        total_rew = 0.0
        
        obstacles = g.obj_xyz[0].copy() if g is not None else None

        ### run a rollout unti termination ###
        while not (done or (ep_len >= max_ep_len)):
            act, _ = model.predict(obs, deterministic=True)
            obs, rew ,done, infos = env.step(act)

            traj[ep_len] = infos[0]["terminal_global_observation"] if done[0] else env.drone_pos[0]
            rpy[ep_len] = infos[0]["terminal_global_rpy"] if done[0] else env.drone_rpy[0]
            if g is not None:
                conf[ep_len] = infos[0]["terminal_confidence"] if done[0] else g.confidence[0]
                lidars[ep_len] = infos[0]["terminal_lidar"] if done[0] else env.lidar_ranges[0]
            ep_len += 1
            total_rew += rew

        xe, ye = [], []
        if done[0] and g is not None:
            xe = g.xmins[0] + np.arange(g.n_cols + 1) * g.cell_size
            ye = g.ymins[0] + np.arange(g.n_rows + 1) * g.cell_size

        n_save_path = str(save_path / f"rollout_{n_roll:03d}.npz")
        if g is not None:
            np.savez_compressed(
                n_save_path, 
                traj=traj[:ep_len],
                rpy=rpy[:ep_len],
                conf=conf[:ep_len], 
                xe=xe, ye=ye,
                obstacles=obstacles,
                lidars=lidars[:ep_len]
            )
        else:
            np.savez_compressed(n_save_path, traj=traj[:ep_len], rpy=rpy[:ep_len])

        print(f"Episode ended: step={ep_len}. rew={total_rew.item()}\n\n")
        print(f"Reason for termination: {infos[0]['termination_reason']}")
        print(f"Final obs: {infos[0]['terminal_observation']}")
        

def main():
    args = get_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ### load weights / normalized weights / save_path ###
    w_path = Path(__file__).resolve().parent / args.w
    wn_path = Path(__file__).resolve().parent / args.wn

    for n in range(N_SEEDS):
        save_path = w_path.with_suffix("") / str(uuid.uuid4())
        save_path.mkdir(parents=True, exist_ok=True)

        ### run inference using loaded env, model and gather stats ###
        if args.task == "survey":
            init_poly = np.array([[0,0],[58,8],[52,42],[6,34]], dtype=np.float32)
            _env = DroneSurveyEnv(
                init_polygon=init_poly, 
                num_envs=1, 
                init_objs=45,
                max_objs_target=120
            )
        elif args.task == "hover":
            _env = DroneHoverEnv(num_envs=1)
        else:
            raise ValueError("task is either 'survey' or 'hover'")

        env = SelectiveVecNormalize.load(wn_path, _env)
        env.training = False
        env.norm_reward = False
        model = PPO.load(w_path, env=env)
        np.random.seed(args.seed + n)
        torch.manual_seed(args.seed + n)
        run_rollouts(model, env, save_path, n_rollouts=args.rollouts, task=args.task)

        ### plot all logged data to save path ###
        if args.task == "survey":
            data_keys = ["traj", "rpy", "conf", "xe", "ye", "obstacles", "lidars"]
        else:
            data_keys = ["traj", "rpy"]

        data = [fn for fn in sorted(glob(f"{str(save_path)}/rollout_*"))]
        logger = DroneLogger(sim_dt=env.sim_dt, save_path=save_path)
        logger.load_data(data, data_keys)
        logger.log_trajectories()

        if args.task == "survey":
            logger.log_conf_map(polygon=init_poly)
            logger.log_video(polygon=init_poly)
            logger.log_lidar_video(polygon=init_poly)
    
if __name__ == "__main__":
    main()