# Familiar objects under a change of color

## The experiment

We replayed the V2 material intervention with the frozen **single-frame VUSFA Actor, round 2,500**. In each scene, the robot navigated to the same trained destination under four requests. Each request used 50 matched starts per room. The same goal, initial pose and random streams were used in both model versions within each protocol. We reran all 1,600 policy episodes.

The cleanest comparison holds the recolored scene fixed. Two runs begin at the same pose and address the same physical target, once with a photograph of its current appearance and once with its familiar photograph. This tests the effect of changing the request image while the world remains the same. Changing both the target and its photograph also changes the robot's live view.

| Room | Target | Background control |
|---|---|---|
| FloorPlan1 | Stool | Cabinet |
| FloorPlan201 | Armchair | Television stand |
| FloorPlan301 | Writing desk | Chair |
| FloorPlan401 | Metal rack (SideTable) | Mirror |

![Original photos, updated target photos and updated background photos](goal_photos.png)

The Unity intervention sets each selected object's albedo to RGB (0.05, 0.65, 0.80), retaining texture maps, shaders, illumination and transparency. The native Actor receives a single current RGB image and a fixed request image. It samples Gaussian representations and an action from three independently seeded per-episode streams. The native setting uses 15° turns, the four-heading control uses 90° turns, and both use 0.25 m translations. The two protocols have independent registrations. An arrival requires walking distance at most 1 m with heading error strictly below 25°. Correct STOP additionally requires action 4 there. An episode ends at STOP or 500 decisions.

## Native control with 15° turns

Each row covers 200 starts.

| Condition | Arrival | Correct STOP | Wrong STOP | Timeout |
|---|---:|---:|---:|---:|
| Unchanged world, original photo | 35 | 34 | 166 | 0 |
| Target recolored, updated photo | 23 | 22 | 178 | 0 |
| Background recolored, updated photo | 37 | 35 | 165 | 0 |
| Target recolored, original photo | 32 | 31 | 169 | 0 |

| Paired correct STOP comparison | Change (pp) | 95% interval (pp) | Gains | Losses |
|---|---:|---:|---:|---:|
| Target recolored, updated photo vs. Unchanged world, original photo | -6.0 | [-11.5, -0.5] | 12 | 24 |
| Background recolored, updated photo vs. Unchanged world, original photo | +0.5 | [-4.5, +5.5] | 15 | 14 |
| Target recolored, original photo vs. Unchanged world, original photo | -1.5 | [-5.5, +2.5] | 8 | 11 |
| Target recolored, updated photo vs. Target recolored, original photo | -4.5 | [-9.5, +0.5] | 10 | 19 |

## Four-heading graph with 90° turns

Each row covers 200 starts.

| Condition | Arrival | Correct STOP | Wrong STOP | Timeout |
|---|---:|---:|---:|---:|
| Unchanged world, original photo | 33 | 31 | 169 | 0 |
| Target recolored, updated photo | 32 | 28 | 172 | 0 |
| Background recolored, updated photo | 32 | 30 | 170 | 0 |
| Target recolored, original photo | 41 | 37 | 163 | 0 |

| Paired correct STOP comparison | Change (pp) | 95% interval (pp) | Gains | Losses |
|---|---:|---:|---:|---:|
| Target recolored, updated photo vs. Unchanged world, original photo | -1.5 | [-5.5, +2.5] | 8 | 11 |
| Background recolored, updated photo vs. Unchanged world, original photo | -0.5 | [-4.5, +3.5] | 8 | 9 |
| Target recolored, original photo vs. Unchanged world, original photo | +3.0 | [-0.5, +6.5] | 10 | 4 |
| Target recolored, updated photo vs. Target recolored, original photo | -4.5 | [-9.0, +0.0] | 6 | 15 |

Each interval uses 10,000 paired bootstrap resamples of starts within each room. The four rooms and objects are fixed. All intervals are exploratory and unadjusted. When few starts succeed in the original condition, the observed decline has little room to grow. The selected target changes also cover larger image regions than the background changes. The comparison between the two types of recoloring combines object role and the magnitude of visual change.

## Check the results

With Python 3 and NumPy, run from the extracted directory.

```sh
python reanalyze.py
```

The verifier checks the archive hashes and registered starts, rescores all trajectories at 1 m, 0.5 m and 0.25 m, verifies the cardinal graph transitions and native pose increments, and reproduces both principal tables in `recomputed/`. The native distances are recorded collision-field measurements. To place the tables elsewhere, use `--output PATH`.

- `data/native.jsonl.gz` contains the initial pose, each subsequent pose, recorded walking distances, actions and final distances to the same-room training references in the 19-goal evaluation panel. The active STOP region is computed from position and heading.
- `data/cardinal.jsonl.gz` contains each action and corresponding state ID. A cardinal state's 24-heading anchor ID divided by 6 indexes a measured four-heading graph row. Divide by 24 for the spatial cell ID. The geometry NPZ files store all transitions, poses and distances in quarter-meter steps.
- `tables/outcomes.csv` and `tables/paired_effects.csv` give room-specific and pooled results. The V2/V3 files align all 1,600 starts, including trial IDs and binary outcomes. The model versions also differ in training goals and training history, so their contrast cannot isolate observation length.
- `tables/visual_exposure.csv` reports the original instance-mask area, fraction of pixels for which any channel changed by more than 8/255, and channel-averaged absolute RGB difference on the 0–255 scale. Instance counts refer to the original segmentation pass. The change in the bedroom desk image extends well beyond the instance mask. Frozen ResNet-50 photo cosines are in `verification/geometry_and_treatment.json`.
- `verification/` contains archived static geometry checks from the unchanged V2 intervention, hash-checked against the current scene assets. All 32,496 archived cardinal state-action probes and 384,861 ordered graph-distance comparisons matched. V3 independently rendered the native camera views under each material condition. Comparing native request photographs with the archived galleries produced a maximum mean absolute RGB difference of 0.00000/255.
- The ordinary familiar-room runs and the unmodified appearance controls use separate render/encoding passes. The original controls reproduced 197/200 native and 198/200 cardinal action sequences exactly. Correct STOP classifications agreed on 199/200 and 200/200, respectively. See `verification/*_original_comparison.csv` for all trial pairs. Each treatment comparison uses its own unmodified control.

## Reproduce policy rollouts

The export includes source, registration and analysis files. To render anew, install the associated V3 VUSFA package, frozen ResNet-50 and AI2-THOR/LoCoBot assets. Set `VUSFA_ROOT` and `VUSFA_THOR_ROOT` to the project and THOR roots. The four-room single-frame scene catalog must resolve to the installed anchor and transition assets. Place the V3 checkpoint at `reproduction/model.pt` or point `VUSFA_CHECKPOINT` to it. Its SHA-256 is `9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e`.

1. In `reproduction/appearance/`, use `build_player.ps1` with the qualified Unity 2020.3.25f1 installation. Add `-Audit` in a separate invocation for the geometry audit. The two private copies leave the stock Player intact. V3 reused the checked V2 copies.
2. With the THOR interpreter on a private Windows desktop, run `capture.py FloorPlan1 FloorPlan201 FloorPlan301 FloorPlan401` for the three condition-specific galleries. The separate `batched_graph_audit.py` accepts the same scene list and checks transitions for each world.
3. With the model interpreter, run `cardinal_appearance.py`, then `native_eval_appearance.py FloorPlan1 FloorPlan201 FloorPlan301 FloorPlan401` through the private-desktop wrapper. Run `analyze_appearance.py` to regenerate the tables. The native evaluator records the first 10 trials and remaining 40 separately. The original code for data capture and player verification is retained for independent replication.
