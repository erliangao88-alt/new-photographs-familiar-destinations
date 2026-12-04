# Eight previously unseen iTHOR layouts

Run `python reproduce.py --output checks` from this directory with Python 3 and NumPy. The script reconstructs the similarity groups and the arrival, correct STOP, wrong STOP and timeout counts from the stored action and pose traces. It verifies cardinal transitions, native step lengths and rotations, reported scores, matched seeds, denominators and outcome partitions. The command works offline without Unity, PyTorch or the checkpoint.

To rerun the frozen policy, follow the [native simulation and recapture guide](reproduction/README.md). It includes the original study programs with configurable asset paths, the familiar-room comparison inputs, and commands to run either the published 15° native trials or the supplementary 90° census in a fresh working directory.

## Rooms and visual inputs

The four-room Actor trained on 20 image goals. The study uses 19 eligible references. Its frozen checkpoint is round 1,959. The feature provenance records the checkpoint and vision-weight hashes. The encoder maps 224 × 224 native RGB frames to 2,048-dimensional historical Keras ResNet-50 features. The eight rooms are FloorPlan2/3, 202/203, 302/303 and 402/403. Each pair belongs to the same type as one training layout.

The inventory contains all 5,864 cardinal views in the eight new layouts. For each image, compute its maximum cosine against the eligible training images from the same room type. Apply the old room's held-out-image median cutoff, classifying equality as high. The `features` directory contains the float32 vectors, reference vectors, cutoffs and reference IDs. Empty high strata remain visible as zero counts. Native inference uses four observation frames, repeated target frames, independent per-episode Gaussian streams and stochastic Actor actions.

## Registered trials

| Arm | Target selection | Starting poses | Episodes |
| --- | --- | --- | ---: |
| Native random sample | Uniformly sample up to 12 distinct image views per room and nonempty similarity group | Ten distinct random eligible position–heading combinations per target, with walking distance greater than 1 m | 1,470 |
| Native matched sample | Match each familiar disjoint-zone test target to a distinct-position new image from the same similarity group by minimum absolute cosine difference | Pair the ten original seeds and target-relative headings, minimizing start-difficulty differences | 260 |
| Cardinal census | All 5,864 inventory images once as targets | Ten random legal cardinal starts per target, at least 1 m away and initially outside the aligned region | 58,640 |

The random and matched arms use 0.25 m forward/backward translation, 15° left/right rotations, the native collision response, and active STOP. The recorded 224-pixel views at uncached poses come from the fixed-layout Unity LoCoBot Player. Exact turns update the heading and request a native render when the pose lacks a cached observation. Successful and blocked translations are measured natively. A blocked translation masks that action until a move or turn succeeds. A 25 mm capsule survey supplies obstacle-aware continuous walking distances. The initial and target photos are sampled at grid positions. The subsequent native trajectory can move continuously off-grid. The separate cardinal census restricts headings and turns to 90° and measures walking distance on the 0.25 m cardinal movement graph.

The original comparison goals come from the familiar-room study's held-out, conservatively disjoint subset. For each old target, choose the closest eligible cosine and exclude that new position from reuse for another old target within the stratum. Retain target-relative heading, and choose the new legal cell minimizing the sum of walking-distance gap divided by 0.25 m, detour-ratio gap divided by 0.15, and relative bearing gap divided by 60°. All gaps are absolute. Detour is walking distance divided by straight-line distance. Different seeds can select the same nearest start. The 260 nominal pairs contain 249 distinct new goal/start/heading combinations. A familiar trial can serve as comparator for both new layouts of a type. `paired_totals.csv` reports the number of distinct original trials. The descriptive caliper sensitivity includes pairs with cosine gap ≤0.03, distance gap ≤0.5 m, detour gap ≤0.25 and bearing gap ≤45°.

## Counting and data files

The horizon is 500 actions. Arrival requires at least one recorded pose within the chosen walkable radius and at most 25° of the target heading. Correct STOP also requires that the policy explicitly chose STOP at a qualifying final pose. Wrong STOP and timeout use all trials as their denominator. The same paths are rescored at 1.0, 0.5 and 0.25 m. `position_only_reach` gives the distance-only measure. The 1,470 broad-sample episodes cover 147 room-targets. Simple pooling weights sampled targets and starts. An absent group has a zero denominator and an undefined rate.

`plans` contains the goal, start and seed for every trial. `geometry` includes state poses, cardinal transitions, graph distances and continuous distance-field inputs. `traces` includes native trajectories and distances, cardinal state/action sequences and original native comparison trials. Action IDs 0–4 denote forward, backward, left, right and STOP. Native goal IDs here index cardinal photos. A native start combines the indexed position with the explicit `heading` field. For familiar comparison records, goal and start index the original 24-heading gallery.

The PNGs in `goals` preserve the native target frames of the sampled arms. `target_examples.jpg` shows one registered original held-out target per type (first column) and its two new-room matches. Captions give the room, view identifier and maximum cosine to eligible training references. Each row uses the lowest original target ID from the high group shared by both new rooms if available and otherwise the lowest shared low-group ID. The two matches can depict different objects.
