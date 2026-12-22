# Quadrotor Capabilities

> This repo is still a WIP, and as such code may not be final!

## Project overview

The project's purpose, system design, and research directions are described in the [Quadrotor Capabilities overview](https://reeeeemo.github.io/quadrotor-capabilities/FUNCTIONAL_SPEC.html).

Independent tasks to supplement this research can be found in the following links:

- [Forestry Survey](https://reeeeemo.github.io/quadrotor-capabilities/FORESTRY_SURVEY.html)
- [World Models](https://reeeeemo.github.io/quadrotor-capabilities/WORLD_MODELS.html)

## Run the simulator

Create and activate a Python environment ([venv](https://www.geeksforgeeks.org/python/create-virtual-environment-using-venv-python/), [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#activating-an-environment)), then install the dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

### Train a policy

From the repository root:

```powershell
python -m train_drone --seed 0 --envs 100 --examine_grad
```

- `--examine_grad` is an optional parameter which saves data found in [callbacks.py](./utils/callbacks.py) to `.npz` files for examination.
- The current defaults are 100 parallel environments, 60 million timesteps, an initial obstacle cap of 15, and a maximum cap of 120.
- Mass and drag randomization is enabled after the curriculum reaches the maximum cap. A training run saves the policy archive and its `VecNormalize` statistics under `saved/`.
- Change `TOTAL_TIMESTEPS` in `train_drone.py` to use a different length.

### Continue training from a checkpoint

Provide both the policy archive and its normalization statistics:

```powershell
python -m train_drone --seed 0 --envs 100 --w saved\RUN_ID.zip --wn saved\RUN_ID\vec_normalize.pkl
```

### Evaluate a policy

```powershell
python -m test_drone --w saved\RUN_ID.zip --wn saved\RUN_ID\vec_normalize.pkl --seed 0 --rollouts 5
```

- The test script uses five environment seeds (optionally changed with the `N_TIMES` variable found in `test_drone.py`). For example with 5 rollouts this produces 25 deterministic episodes.
- Evaluation starts with an obstacle cap of 45. Each seed's rollout archives and visualizations are saved in a new folder beside the policy archive.

### Evaluate a policy's gradient/weight backflow

```powershell
python -m examine_grad --save_path ./saved/RUN_ID
```
