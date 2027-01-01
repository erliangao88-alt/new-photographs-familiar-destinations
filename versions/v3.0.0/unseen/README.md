# New rooms, fixed reference thresholds

This archive evaluates the frozen single-frame successor-feature navigation Actor from round 2,500. The network trained on 20 images in four rooms. The evaluation uses a fixed 19-image reference panel, with five kitchen, four living-room, five bedroom and five bathroom views. The eight evaluation layouts did not contribute to training. Every decision uses one current 224 × 224 RGB view and a fixed goal image, with separate seeded streams for state noise, goal noise and categorical action selection. No parameters were updated.

## Check the results

With Python and NumPy, run this command from the extracted directory.

```sh
python -B reproduce.py --output checks
```

The verifier reads the registered starts and trajectories, recomputes similarity assignments and both success events, checks the cardinal transitions, native rotations, step lengths and control matches, and writes per-room, per-target and combined CSV tables. Expected trial counts are `{"cardinal": 58640, "random": 1440, "matched": 240}`. Run without Python's optimization flag to keep integrity checks enabled.

[Simulation instructions](reproduction/README.md) describe how to regenerate policy actions and rerender uncached views with the original simulator environment. The optional `reproduction/audit_geometry.py` script also recomputes the native walking distances from the released collision fields using the project's distance library, NumPy and Shapely. Set `VUSFA_ROOT` as described in the instructions. It needs no running simulator.

## Gallery and trial design

The 5,864 measured cardinal views come from FloorPlan2/3, 202/203, 302/303 and 402/403. Previously measured image features, graphs and surveys were checked against their recorded SHA-256 digests before opening the new trial files. The new policy uses the same frozen ResNet-50 visual weights as the gallery. For each view, take its maximum feature cosine to a reference of the same room type. The high group starts at the corresponding familiar room's held-out cutoff, including ties. We retained empty cells and used the full common scale in the new rooms.

| Room pair | Training-room cutoff | High views | Low views |
|---|---:|---:|---:|
| Kitchens 2 and 3 | 0.770265 | 56 | 1,260 |
| Living rooms 202 and 203 | 0.757426 | 741 | 2,487 |
| Bedrooms 302 and 303 | 0.797930 | 0 | 572 |
| Bathrooms 402 and 403 | 0.821666 | 0 | 748 |
| Total | | 797 | 5,067 |

The random native arm sampled up to 12 target images per occupied room–similarity cell, then ten distinct eligible starting position–heading pairs per target at walking distance greater than 1 m. This yields 144 targets and 1,440 trials. The independent draw can select a target also present in the matched arm. Keep the arms separate.

The matched arm used the initially registered familiar-room targets with disjoint success regions. In each available similarity stratum, the closest cosine in a new room supplied the target. Each selected position was removed from that stratum before the next match. Each new trial retained the original seed and target-relative heading. The start minimized the sum of absolute differences in walking distance divided by 0.25 m, detour ratio divided by 0.15 and relative bearing divided by 60°. The ratio divides walking distance by straight-line distance. Outcomes did not enter registration. The 240 pairs reuse 120 distinct familiar trials and contain 229 distinct new goal–start–heading combinations. The sensitivity subset requires gaps of at most 0.03 in cosine, 0.50 m in walking distance, 0.25 in detour and 45° in relative bearing.

Both native arms use 0.25 m translations, 15° turns, native swept collision tests and camera renders at previously unseen poses. Failed translations remain masked until successful movement or turning. The separate cardinal census tests all 5,864 targets with ten eligible random starts each, using 90° turns and the measured movement graph. Its starts are at least 1 m away and outside the aligned goal region.

## Scoring and inference

Each run lasts at most 500 decisions. Arrival requires occupying a state within 1 m walking distance of the target with heading error below 25°. Correct STOP additionally requires an explicit STOP at a qualifying final pose. Wrong STOP and timeout partition the remaining episodes. The same trajectories are rescored at 0.5 m and 0.25 m. The primary event uses obstacle-aware distances. Action IDs 0 through 4 are forward, backward, left, right and STOP.

The pooled rows in [pooled_totals.csv](checks/pooled_totals.csv) weight trials equally, including rooms without high-similarity images. For within-room comparisons, [common_support.csv](checks/common_support.csv) reports equal-room high-minus-low contrasts restricted to the four rooms with both groups. Exploratory 95% intervals use 10,000 paired-endpoint bootstrap draws resampling individual target images within each fixed room and similarity stratum, keeping their ten starts together. They describe variability over images within these layouts. [paired_totals.csv](checks/paired_totals.csv) gives separate matched-arm counts.

## Recorded outcomes

| Protocol | Trials | Arrivals | Correct STOP |
|---|---:|---:|---:|
| Native 15° random, high similarity | 480 | 12 | 6 |
| Native 15° random, low similarity | 960 | 24 | 13 |
| Native 15° matched, new layouts | 240 | 11 | 5 |
| Familiar controls for those pairs | 240 | 4 | 0 |
| Cardinal 90° census | 58,640 | 3,581 | 1,321 |

In the four layouts containing both groups, the native random high-minus-low gap was +1.04 percentage points for arrival (95% interval −0.83 to +3.13) and +0.42 for correct STOP (−0.83 to +1.67). Both intervals span zero. Among the 125 pairs meeting the tighter matching criteria, the new rooms recorded two correct stops and the familiar controls recorded none. With so few stops, these matched comparisons cannot resolve a separate effect of changing layout.

All 166 distinct native target previews matched the original gallery RGB hashes. Independent recomputation of walking distances for all 1,680 native trajectories agreed to within 0.000001 m. The SHA256SUMS file covers the archive contents except the checksum file itself.

## Archive map

- `features/` stores gallery features, reference indices and vectors, and the fixed threshold. `geometry/` contains poses, movement graphs, graph distances and obstacle fields.
- `plans/` contains registered goal, start, heading and seed information. Native start IDs identify a position with an explicit 15° heading. Native held-out goals in these rooms index the four-heading image gallery.
- `traces/` includes native pose and distance records, cardinal pose IDs and actions, and the familiar trajectories needed for matched comparison. The latter use the familiar rooms' 24-heading indexing.
- `goals/` contains post-rollout renderings for illustration. Corresponding image hashes and byte-match flags appear under `provenance/`. Frozen gallery features were the inputs during inference.
- `reproduction/` contains the staged inference and registration programs, model metadata and comparison inputs. Model weights, Player and visual-backbone weights are separate dependencies.
