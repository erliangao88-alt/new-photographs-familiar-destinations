# Fixed-layout furniture color experiment

A frozen V2 Actor was tested at four known destinations in AI2-THOR. Under native 15-degree control, correct STOP fell from 128/200 with the original appearance and photo to 47/200 after recoloring the target and updating its photo. Keeping the changed world and showing the original photo yielded 127/200. Each comparison uses the same start poses and random seeds for that protocol.

## Reanalyze the trajectories

The 1,600 episodes, geometry lookups and two published tables are included here. Python 3 and NumPy are sufficient for reanalysis. From this directory, run

```sh
python reanalyze.py
```

The script verifies the files against manifest.json, rescores arrivals and active STOP at 1, 0.5 and 0.25 meters, checks the paired starts and seeds, validates every finite-graph transition, recalculates wrong STOP and timeout and regenerates both CSV files in recomputed. Supply --output PATH to write elsewhere. The results must agree with both published tables.

| Native 15° condition | Reached | Correct STOP | Wrong STOP | Timeout |
|---|---:|---:|---:|---:|
| Original furniture and photo | 129 | 128 | 72 | 0 |
| Target recolored, updated photo | 56 | 47 | 153 | 0 |
| Background recolored, updated photo | 116 | 115 | 85 | 0 |
| Target recolored, original photo | 128 | 127 | 73 | 0 |

Each row contains 50 starts for each of four destinations. Recoloring the target and updating the photo reduced native correct STOP by 40.5 percentage points, with a 95% paired interval from −48.5 to −32.5. Comparing only the photo within the recolored world gave −40.0 points, with an interval from −47.5 to −32.5. The corresponding target-plus-photo effect on the independently registered 90-degree graph sample was −19.0 points, with an interval from −26.0 to −12.5. Intervals use 10,000 bootstrap resamples of matched trials within each room, with these four destinations held fixed.

## Photos and controls

| Scene | Target object | Background object |
|---|---|---|
| FloorPlan1 | Stool | Cabinet |
| FloorPlan201 | Armchair | Television stand |
| FloorPlan301 | Writing desk | Chair |
| FloorPlan401 | Metal rack, represented in Unity as SideTable | Mirror |

The native Unity action sets the albedo of the specified object's own material instances to RGB (0.05, 0.65, 0.80). It preserves alpha, textures, shader and lighting and skips renderers owned by a separately identified nested object. Each updated photo was rendered at its original target pose. Object selection used the scene catalog and visible object masks before policy evaluation. These results concern one color and one selected destination in each room. Target changes occupied more of each goal photo than background changes. The target-versus-background difference therefore combines object role and visual change magnitude.

![Original, target-recolored and background-recolored goal photos in the four rooms](goal_photos.png)

## Raw records and geometry verification

- data/native.jsonl.gz contains every action, the initial pose and each subsequent pose in x/z/yaw coordinates, the measured navigation distance to the requested goal at each pose, the full final pose and distances to room-specific scoring references. Turns are 15 degrees and translations are 0.25 m. Distances use the fixed room collision field.
- data/cardinal.jsonl.gz contains every action and state ID in the measured four-heading graph. Each scene geometry NPZ contains 24-heading anchor poses, the four-heading transition table and all ordered cell-to-cell distances in units of 0.25 m. A cardinal state ID divided by 6 indexes the transition table. Dividing an anchor ID by 24 indexes a cell.
- Actions 0–4 denote forward, backward, left, right and STOP. Each trajectory begins at least a meter from the requested goal and outside its stopping region. Arrival records any visit within the distance radius and less than 25 degrees of the requested heading. Correct STOP requires a STOP at such a pose. The action horizon is 500.
- tables/outcomes.csv contains counts by room and condition plus pooled totals. tables/paired_effects.csv gives within-start gains and losses and room-stratified paired bootstrap intervals.
- verification/geometry_and_treatment.json records reachable points, object transforms and collider fingerprints, motion probes, native NavMesh paths, visual change statistics and exhaustive cardinal graph checks. Across three rendered worlds per room, all 32,496 native state-action transitions and all 384,861 ordered graph distance comparisons matched the reference. The maximum single-view mean RGB error across 2,708 original cardinal views was 0.00834/255 against the archived frames. Paired trials share starting poses, geometry and motion rules. Camera views can diverge after the Actor chooses different actions.
- verification/runtime_fingerprints.json identifies the frozen weights, original Player and isolated material and audit variants by SHA-256.

## Rerun the simulator experiment

The reproduction directory holds the native material and graph-audit source, simulation and inference drivers, registered jobs and reference tables. A new simulation run also uses the original VUSFA package and its qualified AI2-THOR/LoCoBot scene assets, frozen ResNet-50, V2 model and the Windows environment with Unity 2020.3.25f1. Set VUSFA_ROOT and VUSFA_THOR_ROOT to the matching project directories. Copy the V2 checkpoint to reproduction/model.pt. The scene catalog's anchor and transition paths must resolve to the installed assets.

1. Run reproduction/appearance/build_player.ps1 with -Thor pointing to the THOR runtime. This creates a private material-enabled Player. Add -Audit for the separate diagnostic Player.
2. Run reproduction/appearance/capture.py for the four scene names in the THOR environment under its private-desktop launcher. This creates the three rendered galleries in each room.
3. Use the model interpreter to run cardinal_appearance.py for four-heading inference. Run native_eval_appearance.py with the four scene names under the private desktop for 15-degree inference. It uses the THOR environment's matching Flask/Werkzeug pair. Results are written incrementally for the first ten paired starts and the remaining forty.
4. Run batched_graph_audit.py for the four scenes in the THOR environment. The diagnostic action calls the same native LoCoBot Teleport, MoveAhead, MoveBack and RotateLeft/Right methods for every cardinal state-action. The scalar alternative exhaustive_graph.py replays each action through a separate controller request.

