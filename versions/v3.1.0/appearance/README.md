# One scene, two ways to encode the request

The frozen single-frame VUSFA Actor navigates to a stool, an armchair, a writing desk and a metal rack in four familiar rooms. We compare the sampled representations in [v3.0.0](../../v3.0.0/appearance/) with their posterior means. Both runs use the same round-2,500 checkpoint, starts, action masks and categorical action streams. Mean coding applies to **both the current view and the request image** at every decision. The Actor still samples its action.

Each protocol has 50 registered starts per room. Every start appears under all four conditions and both encodings. This extension adds 1,600 mean-code episodes to the 1,600 sampled episodes. These are interventions on four familiar destinations, separate from the held-out goal panels.

The most direct image test compares two requests in the same recolored scene. In the `target` condition the goal photograph shows its new color. In `stale` the photograph retains the original appearance. Comparing either condition with `original` also changes the live scene. The `background` condition recolors a different object and updates the photograph. The [photographs](../../v3.0.0/appearance/goal_photos.png) and [affected pixel areas](../../v3.0.0/appearance/tables/visual_exposure.csv) illustrate how the target and background edits differ in visual magnitude.

## Native simulator, 15° turns

Each count uses the same 200 starts within this protocol. The final column gives the paired correct STOP difference in percentage points, with its 95% interval.

| Condition | Sampled arrival | Sampled STOP | Mean arrival | Mean STOP | Mean − sampled |
|---|---:|---:|---:|---:|---:|
| Unchanged | 35 | 34 | 200 | 200 | +83.0 [+78.0, +88.0] |
| Recolored target, updated photo | 23 | 22 | 196 | 195 | +86.5 [+81.5, +91.0] |
| Recolored background, updated photo | 37 | 35 | 198 | 198 | +81.5 [+76.5, +86.5] |
| Recolored target, original photo | 32 | 31 | 199 | 199 | +84.0 [+78.5, +89.0] |

The interaction is the paired change under mean coding minus the paired change under sampled coding. It distinguishes sensitivity to the intervention from a difference in unmodified performance. All entries below are percentage points.

| Correct STOP contrast | Sampled | Mean | Interaction |
|---|---:|---:|---:|
| Update both target and photo | -6.0 [-11.5, -0.5] | -2.5 [-5.0, -0.5] | +3.5 [-2.5, +9.5] |
| Update background and photo | +0.5 [-4.5, +5.5] | -1.0 [-2.5, +0.0] | -1.5 [-7.0, +4.0] |
| Recolor target, keep old photo | -1.5 [-5.5, +2.5] | -0.5 [-1.5, +0.0] | +1.0 [-3.5, +5.5] |
| Update only the photo in the recolored scene | -4.5 [-9.5, +0.5] | -2.0 [-4.5, +0.0] | +2.5 [-3.0, +8.5] |

In a separate rendering and encoding pass, the unmodified mean control matched 198/200 action sequences and 200/200 correct STOP outcomes from the corresponding familiar-goal panel. The contrasts here use the unmodified control from this intervention.

## Four-heading control, 90° turns

Each count uses the same 200 starts within this protocol. The final column gives the paired correct STOP difference in percentage points, with its 95% interval.

| Condition | Sampled arrival | Sampled STOP | Mean arrival | Mean STOP | Mean − sampled |
|---|---:|---:|---:|---:|---:|
| Unchanged | 33 | 31 | 108 | 106 | +37.5 [+30.0, +45.0] |
| Recolored target, updated photo | 32 | 28 | 122 | 118 | +45.0 [+38.0, +52.5] |
| Recolored background, updated photo | 32 | 30 | 112 | 112 | +41.0 [+34.0, +48.0] |
| Recolored target, original photo | 41 | 37 | 101 | 99 | +31.0 [+24.0, +38.0] |

The interaction is the paired change under mean coding minus the paired change under sampled coding. It distinguishes sensitivity to the intervention from a difference in unmodified performance. All entries below are percentage points.

| Correct STOP contrast | Sampled | Mean | Interaction |
|---|---:|---:|---:|
| Update both target and photo | -1.5 [-5.5, +2.5] | +6.0 [-1.5, +13.0] | +7.5 [-1.0, +16.0] |
| Update background and photo | -0.5 [-4.5, +3.5] | +3.0 [-2.0, +8.0] | +3.5 [-2.5, +9.5] |
| Recolor target, keep old photo | +3.0 [-0.5, +6.5] | -3.5 [-9.5, +2.5] | -6.5 [-13.0, +0.0] |
| Update only the photo in the recolored scene | -4.5 [-9.0, +0.0] | +9.5 [+4.0, +15.0] | +14.0 [+6.5, +21.5] |

In a separate rendering and encoding pass, the unmodified mean control matched 197/200 action sequences and 200/200 correct STOP outcomes from the corresponding familiar-goal panel. The contrasts here use the unmodified control from this intervention.

## Scoring and verification

Arrival requires a walking distance of at most 1 m and a heading error below 25°. Correct STOP additionally requires action 4 in that region. The cap is 500 decisions. Each interval uses 10,000 paired bootstrap resamples of 50 trial IDs within each of the four fixed rooms. Each draw preserves all eight outcomes of one start. The intervals describe trial variability for these four objects and are exploratory, without a multiplicity correction. The protocols have separate registrations.

Run with Python 3 and NumPy in this directory. The adjacent `../../v3.0.0/appearance/` supplies the sampled traces, pose tables and registrations. Use `--baseline PATH` to specify an alternate location.

```sh
python reanalyze.py
```

The verifier checks SHA-256 fingerprints, all 3,200 trajectories, exact pose and seed matching, the 19-reference panel, first hits at 1 m, 0.5 m and 0.25 m, and the original sampled tables. Native distances are measurements from the collision field. The four-heading graph includes the measured state transitions. New tables are written to `recomputed/`.

- [Outcome counts](tables/outcomes.csv) and [paired contrasts](tables/paired_effects.csv) include each room, the four-room pool, wrong STOP and timeout. The label `actor` means sampled codes. For interactions, positive and negative pair counts refer to the sign of a within-start difference of differences, which can also be ±2.
- [Native traces](data/native.jsonl.gz) and [cardinal traces](data/cardinal.jsonl.gz) record all actions and poses or state IDs. The 48 [native image checks](verification/native_photo_mae.json) have a maximum mean absolute pixel error of 0.0 on a 0–255 scale. [Gallery hashes](verification/gallery_rgb.json) match the original capture.
- [Native control agreement](verification/native_original_comparison.csv) and [cardinal control agreement](verification/cardinal_original_comparison.csv) compare the unmodified controls with the corresponding mean familiar trials.

## Reproduce the simulator runs

The scoring command above requires neither the simulator nor a GPU. To regenerate the trajectories, install the V3 project, checkpoint and rendering assets as described in the [material intervention protocol](../../v3.0.0/appearance/README.md). Run `python stage.py` in this directory to create a fresh `rollout_tree/`. This copies the V3.0.0 registration and simulator sources and overlays the two mean-code files.

Point `VUSFA_ROOT`, `VUSFA_THOR_ROOT`, `VUSFA_CHECKPOINT` and `PYTHONPATH` to the same resources as the baseline. In `rollout_tree/appearance/` build or select the qualified Player, then generate the galleries using the original `capture.py` instructions. For archived galleries set `VUSFA_ALBEDO_GALLERY` to the image location and place the twelve matching scene/condition JSON records in `rollout_tree/appearance/`. Use the same private desktop launcher for the native run.

```sh
python native_eval_appearance.py FloorPlan1 FloorPlan201 FloorPlan301 FloorPlan401
python cardinal_appearance.py
```

From this directory, `python collect.py --output regenerated` combines the raw trials, recomputes the native collision-field distances for all poses and the final known-zone distances, and regenerates the tables. Use Python 3.11 or later with the original training environment for rollouts. Pixel comparisons and control agreement checks are archived separately from this scoring step.

