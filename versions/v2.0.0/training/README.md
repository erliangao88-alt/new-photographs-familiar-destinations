# Four-room VUSFA training snapshot

This directory contains the workstation source used by the four-room trainer, its 20-goal catalog, the four selected-goal walking-distance arrays, and the effective configuration of the recorded run. The reference budget was 2,500 rounds. Training stopped at round **1,959**, after **16,048,128** transitions. The frozen Actor has 6,822,917 parameters.

The four-room entry point is `experiments/four_room/train.py`. It joins four spatially independent room collectors before each PPO update. The core model and learner are in `vusfa`. Shared KL and route-supervision modules are in `experiments/kitchen_multigoal`. Original Python, PowerShell, configuration and selected geometry files were copied byte for byte. `provenance/source_files.json` records their SHA-256 values. `provenance/config.json` is the run's effective configuration, including its catalog digest. `provenance/execution.jsonl` records the two-room scheduling phase and the switch to four simultaneous Players after round 12. The distributed source captures the final installed four-Player implementation. Earlier process-level scheduling is represented by the original run records.

## Check the source and model

Use Python 3.12 with the packages listed in `requirements.txt`. The observed trainer used Windows 11 build 26300, CPython 3.12.10, PyTorch 2.11.0+cu128, CUDA 12.8, and an RTX 4090 Laptop GPU with 16,376 MiB VRAM. The model/source smoke check runs on CPU. For the original GPU trainer, install the CUDA-enabled PyTorch wheel in the trainer environment. The worker has a separate Python environment.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B preflight.py --model 'D:/artifacts/model.pt'
```

Supply the study's released frozen policy to `--model`. The preflight verifies its full SHA-256, imports the actual four-room training entry point, validates the effective configuration, strictly loads all model tensors and executes the five-action readout. The independent aggregate-data reproduction commands in the evaluation bundle work without the trainer.

## Original simulator resources

| Resource | Provisioning and identity |
| --- | --- |
| Frozen visual encoder | Obtain the historical Keras v0.2 no-top ImageNet ResNet-50 HDF5 file from the upstream release under its applicable terms. The expected file is 94,653,016 bytes with SHA-256 `751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945`. [Upstream weight file](https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5) |
| Fixed-layout simulator | Supply an authorized copy of the matching project-specific Win64 LoCoBot build, its accompanying Unity data files, the patched AI2-THOR Python source and the isolated worker interpreter. The build derives from AI2-THOR 5.0.0 and Unity 2020.3.25f1c1. It implements fixed object transforms, calibrated capsule collisions and the native grid/status actions. The external installation requires `builds/ithor_locobot_v2`, `source/ai2thor` and `.venv/Scripts/python.exe`. The observed worker used CPython 3.12.10, NumPy 1.26.4, AI2-THOR 5.0.0, Flask 2.1.3 and Werkzeug 2.1.1. The upstream project supplies background and its original assets under its own terms. [AI2-THOR source](https://github.com/allenai/ai2thor/tree/5.0.0) |
| Room observations and geometry | Supply the previously generated and certified `window1218_assets` directory with its kitchen `anchors` and `cardinal` subdirectories, and the adapted simulator's `pdusf/locobot_vector_rooms` and `pdusf/locobot_vector_rooms_15` directories for the remaining rooms. They contain the native RGB/pose arrays, cardinal transitions, 25 mm capsule surveys, navigation fields, distance tables and validation receipts. The kitchen builder is included for installations that already hold the underlying calibrated assets and native motion fixture. The four-room catalog builder consumes the certified source galleries. |

`provenance/external_assets.json` records **234 external files and 3,323,658,598 bytes** measured from the experiment installation, including the complete staged Player payload, simulator Python source and required scene-specific tables. Reproducing native images requires the adapted simulator and calibrated galleries. The binary game, scene packs, upstream software and pretrained image weights are external dependencies. The manifest and study-recorded results remain usable if the exact simulator installation is unavailable.

## Stage a runnable copy

Run the following commands from this source directory, changing the paths to your own authorized installation. The staging helper requires an unused destination, checks source hashes, copies the training tree, rewrites the eight catalog asset paths and the visual-weight path in the new tree if needed, and records the resulting digests. All Python modules remain byte-identical. A changed path changes the effective catalog hash, which the training entry point authenticates for that fresh run.

```powershell
python -B stage_working_copy.py --dest 'D:/four-room-run' --thor 'D:/AI2THOR' --window 'D:/data/window1218_assets' --vision 'D:/data/resnet50_notop.h5'
Set-Location 'D:/four-room-run'
$env:VUSFA_THOR_ROOT = 'D:/AI2THOR'
python -B preflight.py --model 'D:/artifacts/model.pt' --assets
python -B preflight.py --model 'D:/artifacts/model.pt' --assets --render
```

The asset check streams all 234 SHA-256 values, imports the native adapter under the worker interpreter, and constructs every room against its recorded geometry. The worker checks the fully resolved location of the patched AI2-THOR controller, so keep its Python source in a real directory under the resolved simulator root. A second local preflight validated changed simulator, kitchen and vision-weight paths. The optional rendering check compares one newly rendered 224 × 224 RGB frame per room against the original reset observation. It starts private simulator processes sequentially and may write their normal diagnostic logs in the working copy.

With the native preflight passing, `python -B -u -m experiments.four_room.train verify` executes a one-round optimization acceptance run under `experiments/four_room/acceptance/runs`. An explicit `python -B -u -m experiments.four_room.train train` starts a fresh training run. The original `launch.ps1` wrapper embeds the reference workstation's interpreter path. The module commands work with the active interpreter. Recovery of the historic optimizer and sampler requires its full recovery checkpoint, original run directory and compatible configuration and asset identities. The frozen policy file serves inference.

## Evaluation setup

Set `VUSFA_ROOT` to this staged package's absolute root for evaluation tools that expose this variable. Set `VUSFA_THOR_ROOT` to the simulator root before importing native modules. Evaluation drivers using `evaluation/prepare.py` in its original workstation form read the literal `C:/Users/Public/Robotics/VUSFA` path. On a new installation, point that evaluation copy's `ROOT` assignment to the staged tree or use the portable release wrapper where provided. The four-room trainer itself reads local `config.json`, `assets/catalog.json` and `VUSFA_THOR_ROOT`. The evidence-only reproducer uses relative paths and needs neither environment variable.
