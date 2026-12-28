from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
from environment.survey_env import XY, ELEV, ROT, LIN_VEL, ANG_VEL, PREV_A, OBSTACLES

GROUPS = {
    "XY": XY, 
    "ELEV": ELEV, 
    "ROT": ROT, 
    "LIN_VEL": LIN_VEL, 
    "ANG_VEL": ANG_VEL, 
    "PREV_A": PREV_A, 
    "LIDAR": OBSTACLES,
}

GRADIENT_STATS = {
    "l2_grad": lambda g, w: g.norm().item(),  # L2 norm of gradient
    "grad_mean_abs": lambda g, w: g.abs().mean().item(),  # absolute mean of gradient
    "grad_std": lambda g, w: g.std(correction=0).item(),  # standard deviation of gradient
    "l2_weight": lambda g, w: w.norm().item(),  # L2 norm of weights
}

class ConfLogger(BaseCallback):
    """Callback function logging confidence and fraction of completion reason.

    Inherits from BaseCallback (https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html).
    
    Attributes
    ----------
    vals : dict
        # of times a environment ended because of reason
    """
    def __init__(self):
        super().__init__()
        self.vals = {}
    
    def _on_step(self):
        for k, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if done:
                self.vals.setdefault(info["termination_reason"], []).append(info.get("terminal_conf_mean", np.nan))
        return True
    
    def _on_rollout_end(self):
        for r in ("tree_crash", "ground_crash", "lost", "complete", "TimeLimit.truncated"):
            self.vals.setdefault(r, [])

        total = sum(len(v) for v in self.vals.values())
        if total:
            for reason, v in self.vals.items():
                self.logger.record(f"term/{reason}_frac", len(v) / total)
                if v:
                    self.logger.record(f"term/{reason}_conf", np.mean(v))
        self.vals.clear()
        
        venv = self.training_env.venv
        venv.curriculum_callback()
        if getattr(venv, "_grid", None) is not None:
            self.logger.record("curriculum/obj_cap", venv._grid.obj_cap)


class GradLogger(BaseCallback):
    """Callback function logging gradient statistics.
    
    Inherits from BaseCallback.

    Parameters
    ----------
    save_dir : str
        path to save all graphs to
    rate : float
        step rate for saving graphs
    
    Attributes
    ----------
    rate : float
        step rate for saving graphs
    stats : dict
        all gradient and weight stats updating during training
    next_log : bool
        next timestep log to hit
    active : bool
        whether to collect data (is timesteps at step rate)
    w_before : dict
        dict of parameters before optimizer update or grad descent
    save_dir : str
        path to save all graphs to
    """
    def __init__(self, save_dir, rate: float = 5e6):
        super().__init__()
        self.rate = rate  # every 5 million timesteps
        self.stats = {}
        self._next_log = 0
        self._active = False
        self._w_before = {}
        self.save_dir = save_dir

    def _on_training_start(self):
        self._handles = [
            p.register_hook(lambda g, n=name, w=p: self._param_grad(n, g, w))
            for name, p in self.model.policy.named_parameters()
        ]

    def _on_rollout_end(self):
        self._active = self.num_timesteps >= self._next_log
        if self._active:
            self._next_log += self.rate

            # weights before train() changes them
            self._w_before = {n: p.detach().clone() for n, p in self.model.policy.named_parameters()}

    def _on_rollout_start(self):
        if not self.stats:
            return

        for n, p in self.model.policy.named_parameters():
            w0 = self._w_before[n]

            # compares the weights before and after optimizer update
            # update_ratio: how much did the layer actually change in the update
            # log_std: how much random exploration is policy still doing per action
            if n.endswith("weight"):
                self.stats[("update_ratio", n)] = [((p.detach() - w0).norm() / (w0.norm() + 1e-8)).item()]
            if n == "log_std":
                self.stats[("log_std", "value")] = p.detach().cpu().numpy()

        np.savez_compressed(
            f"{self.save_dir}/grads_{self.num_timesteps}.npz",
            **{f"{s}__{n}": np.array(v) for (s, n), v in self.stats.items()}
        )
        self.stats.clear()

    def _on_step(self):
        return True

    def _param_grad(self, name, grad, weight):
        if not self._active:
            return

        # l2_grad: is loss reaching the layer
        # grad_mean_abs: average per-weight grad size, comparable across layers of diff size
        # grad_std: is the gradient piled onto a few weights or spread across layer
        # l2_weight: how big are weights (basically watch growth per layer)
        for s, fn in GRADIENT_STATS.items():
            self.stats.setdefault((s, name), []).append(fn(grad, weight.detach()))

        # in_weight: how much does the network rely on each input group
        # in_grad: how hard is the loss pushing the connections to change
        # policy shows what inputs it relies on to pick actions, value net is which to predict return
        if name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            for k, sl in GROUPS.items():
                self.stats.setdefault((f"in_weight_{name.split('.')[1]}", k), []).append(weight.detach()[:, sl].abs().mean().item())
                self.stats.setdefault((f"in_grad_{name.split('.')[1]}", k), []).append(grad[:, sl].abs().mean().item())
        
    def _on_training_end(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()