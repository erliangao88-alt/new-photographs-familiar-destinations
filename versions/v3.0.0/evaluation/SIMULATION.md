# Running a new frozen evaluation

For offline rescoring see [FAMILIAR_REPRODUCTION.md](FAMILIAR_REPRODUCTION.md). The published trial tables and recorded poses can be read directly using NumPy. The simulation instructions below require the original calibrated assets. The [training package](../training/) documents their versions, acquisition and hashes. The GitHub [release](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.0.0) supplies model_r2500.pt and familiar_visual_features_r2500.zip separately.

## Stage the simulator

Use the relocated training working copy created by stage_working_copy.py. Activate its CUDA environment. From the released evaluation folder, set the following paths for your installation and select a new scratch directory.

~~~powershell
$env:VUSFA_ROOT = 'D:/vusfa-v3'
$env:VUSFA_THOR_ROOT = 'D:/AI2THOR'
$env:VUSFA_CHECKPOINT = 'D:/artifacts/model_r2500.pt'
$env:PYTHONPATH = $env:VUSFA_ROOT
$scratch = 'D:/fresh-v3-audit'
New-Item -ItemType Directory -Path $scratch -ErrorAction Stop
Copy-Item *.py,*.md,*.jobs.json,*.gallery.json,*.calibration.json,*.distances.npy,*.reference_features.npy -Destination $scratch
Expand-Archive 'D:/artifacts/familiar_visual_features_r2500.zip' -DestinationPath $scratch
Set-Location $scratch
~~~

Alternatively regenerate the feature files with prepare.py and the matching RGB galleries. The scored references come from the adjacent freeze.json when present and from the four calibrated reference lists otherwise. Each scene has 24 heading indices per position. Check the hashes and masks before comparing a relocated run.

## Execute the protocols in order

~~~powershell
python validate_policy.py
python validate_vision.py
python native_eval.py --method actor --batch 410
python expand_native.py --goals-per-room -1 --batch 480
python native_eval.py --method sf --batch 160
python native_eval.py --method mean --batch 250
python paired_mean.py
python cardinal_eval.py --batch 1024
python first_decision.py --output first_decision.json
python subsets.py
python additional_checks.py --out .
python compare_decisions.py --output paired_mean_summary.json
python swap_specificity.py --output swap_specificity.json
python finalize.py
~~~

The primary experimental unit is defined by room, goal, trial, start, seed, and method. Work was split across rendering processes and matched by these identifiers. Native trajectories use fresh RGB for off-grid positions. Native initialization, GPU convolution precision and batch sizes may affect individual stochastic rollouts. The trained policy is always frozen. No simulator state or ground-truth distance is an input to the primary Actor. The lookahead controller additionally needs simulated successor observations. Do not count the video recorder's supplemental attempts as test trials.

The script register.py reconstructs the original split and paired jobs from the calibrated gallery. Running expand_native.py without arguments registers the remaining tasks. Simulation is unnecessary for the portable scoring commands.
