# Rerun the familiar-room policy

For offline outcome verification, follow FAMILIAR_REPRODUCTION.md. Its NumPy-only program reads the released trajectory files directly. The archive's original SHA-256 values refer to uncompressed JSONL for any additional transport-compressed files listed in distribution_files.json.

For fresh native inference use the training package's staged root and authorized private simulator. Before starting Python set VUSFA_ROOT to that staged root, VUSFA_THOR_ROOT to the adapted simulator installation, and VUSFA_CHECKPOINT to the released frozen model.pt. Activate the CUDA trainer environment described in ../training/README.md. Use an empty simulation directory to keep released trajectories intact. In PowerShell, from this directory:

~~~powershell
$scratch = 'D:/fresh-four-room-eval'
New-Item -ItemType Directory -Path $scratch -ErrorAction Stop
Copy-Item *.py,*.jobs.json,*.gallery.json,*.calibration.json,*.distances.npy,*.reference_features.npy -Destination $scratch
Set-Location $scratch
~~~

Extract the optional GitHub Release asset familiar_visual_features_r1959.zip into this working directory. It contains the four FloorPlan*.features.npy frozen 24-heading galleries. Alternatively run python prepare.py to regenerate them from the original RGB, walking fields and Keras backbone. Features reuse the corresponding room's original anchor numbering; the furnished distances and reference vectors are matched to that numbering.

Run python native_eval.py --method actor for the original familiar-room controls and swaps, then python expand_native.py --goals-per-room -1 for the remaining held-out gallery. Run python native_eval.py --method sf --sf-trials 10 for the registered paired SF subset. Native motion uses the original 0.25 m translations and 15-degree turns. The distinct cardinal_eval.py driver covers the supplementary 90-degree graph. The simulation code requires the original calibrated assets and the fixed-layout Win64 Player. See ../training/README.md for acquisition and preflight. Output files are resumable; never direct a new run into this released evidence tree.
