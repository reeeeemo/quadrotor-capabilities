import argparse
from pathlib import Path
from glob import glob

from utils.loggers.grad_plotter import GradPlotter


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--save_path', type=str, required=True,
                        help="Save path where .npz gradient files lie.")
    return parser.parse_args()

def main():
    args = get_args()

    save_path = Path(args.save_path).resolve()
    data_keys = [
        "l2_grad", 
        "grad_mean_abs", 
        "grad_std", 
        "l2_weight", 
        "update_ratio", 
        "log_std", 
        "in_weight_policy_net", 
        "in_grad_policy_net",
        "in_weight_value_net", 
        "in_grad_value_net"
    ]
    data = [fn for fn in sorted(glob(f"{str(save_path)}/grads_*"))]
    plotter = GradPlotter(save_path=save_path)
    plotter.load_data(data, data_keys)
    plotter.log_l2()
    plotter.log_update_ratio()
    plotter.log_grad_std()
    plotter.log_std()
    plotter.log_inputs()

if __name__ == "__main__":
    main()