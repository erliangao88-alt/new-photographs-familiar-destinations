# The five-goal kitchen training run

The experiment trained one visual policy in AI2-THOR FloorPlan1. The model sees recent views and the goal photograph. A frozen ResNet-50 encodes four frames. A shared variational encoder feeds the goal-weight and successor-feature branches. The actor reads scene features and successor features. The five actions are forward and backward translation (0.25 m), left and right rotation (15°), and STOP.

| Setting | Recorded run |
| --- | --- |
| Goal poses | Cabinet 1740, front window 1218, refrigerator 1122, shelves 3324, stool 2610 |
| Collection | Seed 351, 2,048 logical robots assigned to five goals in balanced groups, random feasible starting pose and heading within each task, four steps per rollout, 8,192 transitions per round |
| Optimization | Synchronous PPO, four passes, minibatches of 512, 64 optimizer steps per round, initial learning rate 0.00002 decayed linearly in environment steps, discount 0.958 |
| Horizon and reward | 512 actions per training episode. A correct STOP earns base reward +9.99, a near misaligned STOP +0.99, a distant STOP −1, other steps −0.01. The potential shaping term uses the same discount as the learner. |
| Representation | State and goal KL averaged over examples and latent coordinates, capacity 0.2. The SF regression branch detaches its shared encoder input; the actor, value estimate, and SF predictor remain in the model. |
| Route supervision | 256 extra action-comparison examples per round; loss coefficient 0.05. The geometric teacher operates during training. |

[The configuration](experiments/kitchen_multigoal/config.json) matches the saved run configuration field by field after replacing its machine-specific absolute backbone path with a relative path. The run budget sets the learning-rate schedule. The public policy file contains the frozen inference weights used for the report; full optimizer, random generator and simulator state are stored only in a trainer recovery checkpoint.

## Reading the implementation

- [Experiment entry point](experiments/kitchen_multigoal/driver.py), [state and goal KL](experiments/kitchen_multigoal/source6_kl.py), [native route teacher](experiments/kitchen_multigoal/route_teacher.py) and [route comparisons](experiments/kitchen_multigoal/route_loss.py).
- [Model](vusfa/model.py), [frozen visual backbone and preprocessing](vusfa/vision.py), [collector](vusfa/rollout.py), [PPO losses](vusfa/ppo.py) and [shared training loop](vusfa/train.py).
- [Five-goal room](vusfa/environment.py), [actions, reward and STOP eligibility](vusfa/env/fine_env.py), [native simulator bridge](vusfa/env/nativebridge/) and [checkpoint and resume logic](vusfa/checkpoint.py).

The local implementation follows the representation described in [VUSFA (2019)](https://arxiv.org/abs/1908.06376). The [authors' TensorFlow repository at the comparison revision](https://github.com/shamanez/VUSFA-Variational-Universal-Successor-Features-Approximator/tree/8a0c76575a3b793b949616663e5e8f4f134d57b3) is a separate project. In particular, its implementation 6 supplies the comparison for the mixed KL reduction. The modules here implement the PyTorch experiment with PPO, five robot actions, shaped rewards and route supervision.

## Python and simulator resources

The training process used Python 3.12.10, PyTorch 2.11.0 with CUDA 12.8 and TF32. The separately spawned Unity worker runs under the simulator's own Windows interpreter. From this directory, activate a trainer environment with the CUDA build of PyTorch and install the remaining packages.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Training and fresh image-based rollouts require the following resources. [The artifact manifest](runtime_artifacts.json) gives file hashes for the backbone, verified Windows player components, the window-goal reset catalogue and the base scene inputs used by the worker and distance field.

| Path variable | Required contents |
| --- | --- |
| `VUSFA_VISION_WEIGHTS` | Path to the [historical Keras v0.2 ResNet-50, no classification head](https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5). SHA-256 starts with `751baea102ae63f0`. The original default path is `assets/vision/candidate_keras_v02_notop.h5`. |
| `VUSFA_ENVIRONMENT_ASSETS` | Original calibrated navigation environment root, including its `anchors/` base scene field and `protocol/protocol.json`. Default `assets/environment/`. |
| `VUSFA_WINDOW_ASSETS` | Fixed `window1218_assets` catalogue with `cardinal/FloorPlan1.npz` and the `anchors/` bundles, including the RGB frames, reset poses and geometry verification records. Defaults to the experiment directory's `window1218_assets/` child. |
| `VUSFA_THOR_ROOT` | Adapted Windows AI2-THOR runtime with `.venv/Scripts/python.exe`, patched `source/ai2thor/`, and `builds/ithor_locobot_v2/AI2THOR.exe` plus its accompanying Unity files. |

The original collection used a fixed-layout player built with Unity 2020.3.25f1c1 from a locally adapted [AI2-THOR 5.0.0](https://github.com/allenai/ai2thor/tree/5.0.0) installation. The bridge checks the scene signature and player hashes. The game assets, player, calibrated scene arrays and external image backbone are supplied separately by an installation that has them; a stock AI2-THOR wheel alone cannot regenerate the exact observations. The [catalogue builder](experiments/kitchen_multigoal/build_window1218_assets.py) creates the front-window variant from an existing calibrated base installation and its original native motion fixture.

Set the resource variables to your own paths **before starting Python**. In an installation with the default layout only the external simulator root normally needs to be set. The following commands assume the working directory is `training/`.

```powershell
# Read-only check of the training configuration and calibrated window catalogue.
python -m experiments.kitchen_multigoal.driver check

# Start a new run. This launches the native player when an uncached pose is needed.
python -m experiments.kitchen_multigoal.driver train --device cuda

# Resume using a full recovery checkpoint generated by the trainer.
python -m experiments.kitchen_multigoal.driver train --resume "experiments/kitchen_multigoal/runs/<run>/latest.pt"
```

The fresh run writes its artifacts in `experiments/kitchen_multigoal/runs/`. On the experiment workstation the packaged `check` command passed using the archived scene resources and the saved experiment settings. Source and CPU inference compatibility were checked without starting a new training run. The archived policy and published trajectories support separate tasks: rerunning the original native navigation requires the assets above, whereas recomputing the published success rates from recorded trajectories does not.
