# Replaying the one-frame Actor

The [offline verifier](../reproduce.py) reconstructs counts from recorded trajectories. To generate fresh policy decisions, stage these programs outside the evidence directory. Never run from a prior output folder unless you intend to resume its completed episodes.

## Inputs

Use the v3 four-room training source and the exact round 2,500 single-frame checkpoint. The loader checks its SHA-256 digest, history length and checkpoint round. The study uses Python 3.12, CUDA-enabled PyTorch, NumPy, SciPy, Shapely, h5py, Pillow and the training package dependencies. Native inference additionally needs the matching Windows LoCoBot Player, its adapted AI2-THOR environment, the rendering worker and the original ResNet-50 visual weights. Follow the training package's asset setup. Check the path to `vision_weights` in `experiments/four_room_single/config.json`. The published simulation programs read paths from the environment rather than assuming a specific user directory.

## Rerun registered decisions

In the trainer environment, from this directory, replace the sample paths with installed locations.

```powershell
$env:VUSFA_ROOT = 'D:/v3-training'
$env:VUSFA_THOR_ROOT = 'D:/AI2THOR'
$env:VUSFA_CHECKPOINT = 'D:/v3-model/model.pt'
$env:PYTHONPATH = $env:VUSFA_ROOT
python -B stage.py --dest 'D:/v3-layout-replay' --mode registered
Set-Location 'D:/v3-layout-replay/unseen'
python -B -u run_unseen.py cardinal
python -B -u run_unseen.py fullnative
```

The first evaluation uses the measured cardinal graph with 90° turns. The second runs both random and matched 15° trials in the native simulator. You can append a list of scenes, e.g. `python -B -u run_unseen.py cardinal FloorPlan302`. Staged reruns of FloorPlan302 and FloorPlan202 produced byte-identical JSONL results for all 2,200 and 7,360 cardinal trials respectively. Re-registration also reproduced the contents of all 24 planning files. Files named `FloorPlan*.fullnative.jsonl` and `FloorPlan*.cardinal.jsonl` are written in the staged directory. Running the same command there resumes completed rows. Use a single writer per scene. Native rendering and floating-point decisions can vary by installation. The registered model and start/seed lists remain fixed.

For a new registration from identical scene inputs, use a separate staged folder and run `prepare_unseen.py`, then `register_random.py`, before either evaluation. Registration reads only the familiar plans and scene geometry, independent of the outcomes. Preserve the original reference calibration, disjoint target membership, and goal index numbering. Matched jobs use the original planning files. The portable version includes only disjoint entries needed for this comparison in `registration_inputs`. The number 1959 in the capture audit and randomization source is a preserved v2 random seed component. The v3 policy itself is round 2,500.

## Optional independent recapture

The released trials reuse previously measured gallery features, transition tables and collision fields. Their hashes were checked before the v3 runs. Recapture needs the external Unity Player, adapted native utilities `tools/private_desktop.py`, `pdusf/build_vector_rooms.py`, `pdusf/protocol.py` and `bridge/fine_survey_barriers.py`. FloorPlan202 uses the separately archived and verified `pdusf/locobot_vector_rooms/FloorPlan202.npz`, its guide receipt and the matching 25 mm survey/field in `pdusf/locobot_vector_rooms_15`. Use a fresh working directory, starting here with the same environment variables.

```powershell
python -B stage.py --dest 'D:/v3-layout-recapture' --mode capture
Set-Location 'D:/v3-layout-recapture/unseen'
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
python -B export_data.py all
```

The final export command requires raw captures and surveys. Use it only after a complete recapture, since the smaller registered-mode replay exports just the inference inputs. A contact sheet is optional and uses `target_examples.py` with a local TrueType font set through `VUSFA_FIGURE_FONT`.
