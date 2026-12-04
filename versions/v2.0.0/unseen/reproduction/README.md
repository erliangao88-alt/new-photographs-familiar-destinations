# Rerun the unseen-layout simulations

The native study uses the frozen Actor, four-frame histories, 0.25 m translations, 15° turns, native swept collision checks and fresh RGB at previously uncached poses. The policy can leave the cardinal reset grid. This directory holds the capture, survey, registration, inference and export programs used for the study, along with their shared evaluation modules. The packaged copies read local paths from the environment. Original and packaged script digests appear in [source_sha256.json](source_sha256.json).

The offline [data verifier](../reproduce.py) needs only Python and NumPy. Simulation requires additional resources. Use the study's staged training source, its trainer Python environment with CUDA-enabled PyTorch, NumPy, SciPy, Shapely, h5py, Pillow and Gymnasium, and the exact round-1,959 policy file. Native simulation also requires the adapted Windows AI2-THOR installation, its separate interpreter, patched Python source, matching fixed-layout Unity Player and original visual-backbone weights. Follow the training bundle's environment and asset preflight. The reference installation used CPython 3.12.10 for both processes and PyTorch 2.11.0+cu128 in the trainer.

## Rerun the policy on the published goals and starts

Run the commands below in PowerShell, starting in this directory. Set the paths to the installed resources. The trainer environment should already be active. The first command writes a fresh working directory; all following simulation outputs stay there.

```powershell
$env:VUSFA_ROOT = 'D:/four-room-training'
$env:VUSFA_THOR_ROOT = 'D:/AI2THOR'
$env:VUSFA_MODEL = 'D:/models/model.pt'
python -B stage.py --dest 'D:/study-rerun' --mode registered
Set-Location 'D:/study-rerun/unseen'
python -B -u run_unseen.py fullnative
```

`fullnative` runs both native arms: 1,470 independently sampled trials and 260 cross-layout matches. The driver authenticates the model before inference, uses the training configuration's visual-weight path, caches native features, and stores each successful STOP, wrong STOP or timeout in `FloorPlan*.fullnative.jsonl`. To run only the two living rooms, append `FloorPlan202 FloorPlan203` after `fullnative`. Rerun the same command to resume after completed records. Use one process per scene; simultaneous writers to the same result file are unsupported.

The supplementary cardinal action audit can be rerun in the same staged directory with `python -B -u run_unseen.py cardinal`. This replays the gallery's 90° transition table and requires the trainer Python environment and model. The native command above retains 15° turns. The source also preserves the earlier matched-only pilot entry point, `native`. The distributed primary native results come from `fullnative`.

## Recapture native inputs and regenerate all registered trials

Use a separate empty working directory. This route requires the original simulator project's locally adapted Python utilities: `tools/private_desktop.py`, `pdusf/build_vector_rooms.py`, `pdusf/protocol.py`, `bridge/fine_survey_barriers.py` and their installed support modules. FloorPlan202 uses the prior independently verified local `pdusf/locobot_vector_rooms/FloorPlan202.npz` and `FloorPlan202.guide.json` plus the original 25 mm survey and field under `locobot_vector_rooms_15`. Its source archive digest is recorded in [the capture receipt](../provenance/FloorPlan202.capture.json). These simulator and calibrated-asset dependencies are supplied separately under their applicable terms.

From this directory, with the environment variables set as above:

```powershell
python -B stage.py --dest 'D:/study-recapture' --mode capture
Set-Location 'D:/study-recapture/unseen'
$worker = Join-Path $env:VUSFA_THOR_ROOT '.venv/Scripts/python.exe'
$private = Join-Path $env:VUSFA_THOR_ROOT 'tools/private_desktop.py'
$capture = (Resolve-Path 'capture.py').Path
$survey = (Resolve-Path 'survey.py').Path
$rooms = @('FloorPlan2','FloorPlan3','FloorPlan203','FloorPlan302','FloorPlan303','FloorPlan402','FloorPlan403')
foreach ($scene in $rooms) {
    & $worker $private --log "$scene.capture.log" -- $worker -B -u $capture $scene
    if ($LASTEXITCODE) { throw "Capture failed in $scene" }
}
& $worker $private --log 'survey.log' -- $worker -B -u $survey @rooms
if ($LASTEXITCODE) { throw 'Survey failed' }
python -B -u prepare_unseen.py
python -B -u register_random.py
python -B -u run_unseen.py fullnative
python -B -u run_unseen.py cardinal
```

The capture compares native forward edges and a sample of all four motion outcomes to stored poses and images. The survey sweeps the native capsule over a 25 mm grid, reporting reachable cells and graph discrepancies. Geometry, feature extraction, fixed similarity thresholds, start matching and the independent random sample follow in the registration steps. The released calibration inputs contain only the familiar disjoint-source rows needed here, plus reference vectors, cutoffs and pairwise walking distances.

Upon completing a full recapture, run `python -B export_data.py all` to build a new evidence directory. It reads the source comparison trajectories copied during staging. If desired, `python -B target_examples.py` generates the registered visual example sheet. Set `VUSFA_FIGURE_FONT` to an installed TrueType font for that figure. The movie and report writers are independent of this workflow.
