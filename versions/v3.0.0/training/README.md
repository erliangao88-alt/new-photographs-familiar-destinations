# Four-room VUSFA with a single current view

This snapshot contains the trainer for the frozen round-2,500 policy. Each decision takes one current RGB image and one fixed goal photograph. Four concurrent AI2-THOR Players supplied 20,480,000 transitions across 20 training destinations. The shared policy received 160,000 optimizer updates. The evaluation archive tests a fixed panel of 19 familiar destinations and separate held-out requests.

## Read the training evidence

Run this from the training directory with Python 3.12. This check uses only the standard library.

```powershell
python -B summary.py
```

Expected output

```text
Verified all 2,500 rounds, 3,000 goal-round entries, both online windows and 38 goal summaries.
```

| Online metric | Rounds 2,451–2,500 | Rounds 2,351–2,500 |
|---|---:|---:|
| Successful / ended episodes across 20 training goals | 25,262 / 26,124 (96.70%) | 75,447 / 78,091 (96.61%) |
| Successful / ended episodes in the 19-goal panel | 25,262 / 25,483 (99.13%) | 75,447 / 76,208 (99.00%) |
| Mean start distance on successes, 19 goals | 1.831 m | 1.839 m |
| Mean path on successes, 19 goals | 1.340 m | 1.350 m |
| Mean decisions on successes, 19 goals | 14.59 | 14.72 |
| Reward per training step | 0.5711 | 0.5684 |
| PPO approximate KL | 0.000192 | 0.000661 |
| PPO ratios outside [0.8, 1.2] | 0.124% | 0.523% |
| Clipped gradients / updates | 0 / 3,200 | 1 / 9,600 |
| Maximum gradient norm before clipping | 39.05 | 41.59 |
| Mixed information KL per coordinate | 0.27224 | 0.27236 |
| Short SF absolute RMS | 1.7304 | 1.7307 |
| Short SF relative RMS, pooled | 25.60% | 25.61% |

The first five rows describe completed online episodes. Episodes enter a window when they end, including timeouts in the denominator. Longer episodes finish less often, so equal lane counts need not yield equal completed-episode counts. Training samples random starts throughout the room. Frozen evaluation imposes a separate start protocol and uses a separate action sampling rule. See the evaluation archives for held-out and trained-goal test rates.

The remaining rows refer to the shared training batches across all rooms. A low PPO KL concerns the policy update. The encoder constraint uses the mean of state and goal Gaussian KL sums divided by 512, its latent width. Its target was 0.2 and the measured mean remained above it. The per-goal KL columns store full 512-dimensional sums in nats.

### Files and denominators

- `records/online_rounds.csv` gives all 2,500 rounds and the five action counts. Each round contains 8,192 transitions and 64 optimizer updates. The PPO fraction counts sampled-action probability ratios outside the clipping interval across repeated training passes.
- `records/goal_rounds_last150.csv` gives counts and sums for each global goal ID. The ID is five times the zero-based room index plus the zero-based local target index. Distances and steps in this file are **sums over successful episodes**. `return_sum` covers all ended episodes.
- `records/evaluated_goals.csv` reports means and rates for each evaluated destination in both windows. `records/windows.json` adds the full training panel and optimizer statistics. Distances refer to the target pose. An episode can stop within the success region before reaching that exact pose.
- Short SF targets include up to four observed steps followed by a bootstrap from the moving-average teacher. STOP cuts the tail. A time limit bootstraps from the final observation. The absolute RMS is the square root of the mean unweighted, squared vector error. Pooled relative RMS divides that RMS by the RMS target norm. The field `short_relative_rms` instead averages per-round ratios. These are training residuals against short bootstrapped targets. A full-route SF error requires separate rollout data.
- `summary.py --output PATH` writes the two window summaries to a chosen directory. To rebuild the two input CSVs from the original local run, use `python -B summary.py --run RUN_DIRECTORY --output NEW_DIRECTORY`. Extraction requires `config.json`, `metrics.jsonl` and `episodes.jsonl`. The archive includes aggregate sufficient statistics for the published windows and omits raw operational logs.

## Model and collection

| Component | Recorded setting |
|---|---|
| Shared image encoder | Frozen no-top ResNet-50, one 2,048-dimensional feature per image, 224 × 224 RGB |
| Learned representation | Shared 2,048 → 512 → 1,024 projection, split into 512 means and 512 signed scales |
| Successor and value | State and goal means feed a fused scene representation and 512-dimensional successor estimate. A sampled goal code produces 512 reward weights. Value is their inner product with the successor estimate. |
| Actor | Fused scene and successor vectors feed a five-action head with linear output scores |
| Collection | 4 rooms × 512 logical lanes × 4 steps. Each room reserves 102 or 103 lanes per goal. Seed 351. Episodes continue across rollout boundaries. |
| Controls | Forward and backward by 0.25 m, left and right by 15°, active STOP. Episode cap 512. |
| Optimization | Synchronous PPO, 4 passes, 512 transitions per update, 256 per backward microbatch, learning rate 0.00002 with linear decay, discount 0.958, norm cap 40 |
| Route supervision | 256 route examples per rollout, 64 per room. Label sets can admit several actions. The supervised loss trains the policy head. |
| Feature caching | Up to 256 images per ResNet forward, 65,536 cached entries shared in four equal partitions. TF32 enabled in training. |

Training assigns −0.01 to motion and rotation, +9.99 to successful STOP, +0.99 to STOP near the target with incorrect heading, and −1 to distant STOP, then adds discounted potential shaping. STOP sets the successor potential to zero. Training requires walking distance at most 1 m and heading error at most 25°. Offline checks use strictly less than 25°. The nominal heading grid has 15° increments.

The PPO advantage uses the bootstrapped return minus the old value. A separate successor regression uses a moving-average teacher with update fraction 0.1. For this regression, the input means are detached from the encoder. The value loss still differentiates through the successor branch. The training Actor receives the successor vector with its direct gradient detached and retains the scene path. The visual backbone stays frozen. The trained PyTorch network has 3,677,189 parameters.

The entry point is `experiments/four_room_single/train.py`. Its scoped bindings install the single-frame encoder, route sampler and rollout packing into the shared four-room runner. The actual model consumes tensors shaped `[batch, 1, 2048]`. The four-frame constructor in `vusfa/model.py` supplies the inherited downstream initialization. `experiments/four_room_single/single_frame.py` replaces the first projection before use. The kitchen modules supply mixed-KL PPO and route supervision. `experiments/four_room_single/assets/catalog.json` and `replacements.json` define the 20 training requests. Use the single-frame entry points below.

## Verify the checkpoint and source

The model check runs on CPU. Use a fresh environment with Python 3.12.10. The reference trainer used CUDA 12.8 and the cu128 build of PyTorch 2.11.0.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B preflight.py --model 'D:/artifacts/model.pt'
```

Preflight checks the 83 source and input hashes, the 20-goal catalog, all four selected-goal distance arrays, the recorded configuration and the frozen model digest. It imports the actual trainer, strictly loads the policy state on CPU and checks the five action scores, the two 512-vectors and the value readout. The SHA-256 of the released policy is `9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e`. The model is a separate release asset. Optimizer, replay and sampler state are outside this package.

### Native dependencies

- Use the [historical no-top ResNet-50 HDF5](https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5) under its own terms. The expected file has SHA-256 `751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945`.
- Native rollouts require the adapted Windows LoCoBot build derived from [AI2-THOR 5.0.0](https://github.com/allenai/ai2thor/tree/5.0.0), Unity 2020.3.25f1c1, its fixed-layout actions, the matching Python source and an isolated worker interpreter. The simulator tree must contain `builds/ithor_locobot_v2`, `source/ai2thor` and `.venv/Scripts/python.exe`. The worker used Python 3.12.10, NumPy 1.26.4, AI2-THOR 5.0.0, Flask 2.1.3 and Werkzeug 2.1.1.
- The kitchen requires the separately qualified `window1218_assets` directory with `anchors` and `cardinal`. The other rooms require `pdusf/locobot_vector_rooms` and `pdusf/locobot_vector_rooms_15` under the simulator root, including the calibrated RGB banks, motion tables, collision fields and receipts. An ordinary PyPI installation lacks these project-specific resources.
- `provenance/external_assets.json` lists all 234 checked external inputs, totaling 3,323,658,598 bytes. The simulator binaries, image galleries, worker environment and encoder weights are external. Only the protocol metadata, the selected-goal catalog and four small derived distance tables are bundled as training inputs.

### Create a native working copy

From the package root, supply the paths to your installed resources. Choose a fresh destination outside this directory.

```powershell
python -B stage_working_copy.py --dest 'D:/vusfa-v3' --thor 'D:/AI2THOR' --window 'D:/data/window1218_assets' --vision 'D:/data/resnet50_notop.h5'
Set-Location 'D:/vusfa-v3'
$env:VUSFA_ROOT = (Get-Location).Path
$env:VUSFA_THOR_ROOT = 'D:/AI2THOR'
$env:VUSFA_CHECKPOINT = 'D:/artifacts/model.pt'
$env:PYTHONPATH = $env:VUSFA_ROOT
python -B preflight.py --model $env:VUSFA_CHECKPOINT --assets
```

Staging updates the catalog and both the single-frame and parent configuration paths in the working copy. The original hashes remain in `provenance/`. The staged catalog receives its own digest. The verification step checks every external input, imports the native worker controller and constructs the four room geometries. Add `--render` for an optional live RGB check on Windows.

To start a separate acceptance run or a full new training run, select the appropriate command below.

```powershell
# One full acceptance round, followed by verification of the acceptance artifacts
python -B -u -m experiments.four_room_single.train verify
python -B -u -m experiments.four_room_single.verify

# Fresh 2,500-round experiment
python -B -u -m experiments.four_room_single.train train

# In another terminal, from the working directory
python -B -m experiments.four_room_single.watch --window 50 --once
```

The trainer can reserve up to 240 GiB for diagnostic archives in addition to checkpoints and logs. To resume a locally created run, supply the full recovery checkpoint with `python -B -m experiments.four_room_single.train train --resume PATH_TO_LATEST_PT`. The released inference file lacks recovery state.

### Use with the evaluation archives

Keep the four environment variables above and follow the commands in the corresponding evaluation archive from its extracted root. The main evaluators read the staged configuration for the vision file. The separate material intervention also expects a local copy at `$env:VUSFA_ROOT/assets/vision/candidate_keras_v02_notop.h5`. Place the same verified HDF5 there if rerendering this test. The trajectory-only checks supplied with each archive can run without native resources.

### Source integrity

The Python files under `experiments/` and `vusfa/` retain the workstation implementation. The PowerShell launchers choose the active Python interpreter. Local acceptance-report paths are anonymized, and the process ID is omitted from the execution receipt. `provenance/config.json` contains the effective training settings, including the catalog digest. `provenance/run.json` records the completed training budget. The preflight receipts cover the reference installation and a staged copy with a relocated encoder. Byte-preserving Git attributes protect the original mixture of line endings used in the digests.
