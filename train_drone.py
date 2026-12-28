from stable_baselines3.ppo import PPO
from utils.callbacks import ConfLogger, GradLogger
import numpy as np
import argparse
from pathlib import Path
import torch
import uuid

from environment.survey_env import DroneSurveyEnv
from environment.hover_env import DroneHoverEnv
from environment.survey_env import OBSTACLES

from utils.normalize import SelectiveVecNormalize

TOTAL_TIMESTEPS = int(2e7)


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--task', type=str, choices=["survey", "hover"], default="survey",
                        help="what drone task to perform")
    parser.add_argument('--seed', type=int, default=0,
                        help="random seed")
    parser.add_argument('--save_dir', type=str, default="./saved",
                        help="directory to save models to")
    parser.add_argument('--envs', type=int, default=100,
                        help="num of environments to run vectorized")
    parser.add_argument('--w', type=str, required=False, default=None,
                        help="PPO weights")
    parser.add_argument('--wn', type=str, required=False, default=None,
                        help="VecNormalize weights")
    parser.add_argument('--examine_grad', action='store_true',
                        help="Whether to examine gradient stats or not.")

    return parser.parse_args()

def main():
    args = get_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dir_path = Path(__file__).resolve().parent / args.save_dir / str(uuid.uuid4())
    dir_path.mkdir(parents=True, exist_ok=True)

    ### get drone task and any normalization details ###
    excluded_indices = None
    gamma = 0.99
    ent_coef = 0.003
    pi = [64, 64]
    vf = [64, 64]

    if args.task == "survey":
        excluded_indices = range(OBSTACLES.start, OBSTACLES.stop)
        gamma = 0.999
        ent_coef = 0.006
        pi = [256, 256]
        vf = [256, 256]
        _env = DroneSurveyEnv(
            init_polygon=np.array([[0,0],[58,8],[52,42],[6,34]], dtype=np.float32), 
            num_envs=args.envs,
            init_objs=15,
            max_objs_target=120,
            gamma=gamma
        )
    elif args.task == "hover":
        _env = DroneHoverEnv(num_envs=args.envs)
    else:
        raise ValueError("task is either 'survey' or 'hover'")

    if args.wn:
        env = SelectiveVecNormalize.load(args.wn, _env)
    else:
        env = SelectiveVecNormalize(_env, exclude_indices=excluded_indices)

    ### train loaded or new model depending on weights provided ###
    if args.w is not None:
        model = PPO.load(args.w, env=env)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    else:
        model = PPO(
            tensorboard_log=str(dir_path),
            policy="MlpPolicy",
            policy_kwargs=dict(activation_fn=torch.nn.ReLU,
                            net_arch=dict(pi=pi, vf=vf)),
            env=env,
            gae_lambda=0.95,
            gamma=gamma,
            n_steps=2048,
            ent_coef=ent_coef,
            learning_rate=1e-4,
            vf_coef=0.5,
            max_grad_norm=0.5,
            batch_size=512,
            n_epochs=10,
            clip_range=0.2,
            verbose=1,
            device="cpu",
            seed=args.seed     
        )

    callbacks = [ConfLogger()]
    if args.examine_grad:
        callbacks.append(GradLogger(save_dir=dir_path))
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS, 
        progress_bar=False, 
        callback=callbacks, 
        reset_num_timesteps=args.w is None
    )
    model.save(str(dir_path))
    env.save(str(dir_path / "vec_normalize.pkl"))

if __name__ == "__main__":
    main()