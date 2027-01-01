# Eight unseen layouts under two encodings

The comparison uses the same round 2,500 single-frame Actor, the same ordered gallery of 5,864 goal views and the same registered starts, headings and per-trial action seeds. The 19 reference views cover four training rooms (5, 4, 5 and 5 views). Two unseen layouts represent each room type. The weights remain frozen.

With sampled codes the Actor receives Gaussian draws for the current view and the goal on every decision. With mean codes both standard deviations are zero. The policy continues sampling actions from the masked categorical distribution using the original independent action stream. Even when two paths diverge, the paired runs use the same uniform quantile at decision number t. Each trajectory ends at an explicit STOP or at 500 decisions. An arrival requires a walking distance within 1 m and an orientation error below 25°. A correct STOP also requires STOP at an eligible pose.

## Why report two outcomes?

The mean-code Actor reached many more unseen goals. It also kept moving much longer. On the random native panel it went from 36 to 424 arrivals and from 19 to 20 correct stops. All 19 successes under sampled codes were lost, and 20 different trials succeeded. The resulting gain in correct STOP was 0.07 percentage points with a paired 95% interval from −0.83 to +0.97. The increase in arrival was 26.94 points [22.78, 31.18].

| Panel | Trials per mode | Arrivals, sampled → mean | Correct STOP, sampled → mean | Timeouts, sampled → mean |
|---|---:|---:|---:|---:|
| Native 15° random, high | 480 | 12 → 98 | 6 → 4 | 0 → 299 |
| Native 15° random, low | 960 | 24 → 326 | 13 → 16 | 0 → 578 |
| Native 15° matched | 240 | 11 → 70 | 5 → 1 | 0 → 148 |
| Familiar controls, with reuse | 240 | 4 → 10 | 0 → 0 | 0 → 10 |
| Cardinal 90° census | 58,640 | 3,581 → 15,643 | 1,321 → 1,438 | 0 → 27,901 |

At 100 decisions the random native panel already had 278 arrivals with mean codes and 35 with sampled codes. Correct stops at that budget favored sampled codes by 18 to 9. At the full budget, median run length rose from 7 to 500 decisions. Of the 404 mean-code arrivals without a correct STOP, 292 timed out and 112 stopped elsewhere. In the cardinal census, correct STOP changed by +0.20 points [−0.04, +0.44], with 170 shared successes. These panels distinguish crossing a success region from reliably choosing where to stop.

The four shared-support rooms showed a high-minus-low native STOP gap of +0.42 points with sampled codes and −0.63 with mean codes. The estimated change was −1.04 points [−3.13, +0.83]. For arrival, the change in the gap was −10.21 points [−20.00, −0.42]. The latter is an exploratory interaction. The estimated arrival gap within the mean-code arm itself was −9.17 points [−18.96, +0.63]. The tighter matched subset produced no mean-code correct stops in either layout condition.

## Evidence and replication

Place this directory and the unmodified [v3.0.0 unseen data](../../v3.0.0/unseen/) at their versioned paths. If using separate release archives, extract both first and set `--baseline` to the directory containing the v3.0.0 unseen `SHA256SUMS` file and the `traces`, `features`, `plans`, `geometry` and `provenance` folders. The offline verification needs Python 3.12 and NumPy. Run with assertions enabled.

```sh
python -B reproduce.py --baseline ../../v3.0.0/unseen --output rebuilt
```

Expected totals are 58,640 cardinal trials, 1,440 random native trials and 240 matched native trials per encoding. The program verifies baseline inputs against their digest list and rejoins both trajectory sets to each registered job. It checks start, heading, seed, eligibility, reference membership, similarity, cardinal transitions, native rotations, blocked translations, step lengths and both success events at three radii. Use `--protocol native` or `--protocol cardinal` to check a single motion protocol. The full v3.0.0 gallery, plans and archived sampled traces remain in the baseline directory. New raw trajectories under [traces](traces/) are gzip-compressed JSON Lines.

The follow-up comparisons answer different questions.

* The native random panel draws up to twelve views in each occupied room and similarity group, with ten starts per view. Each start is more than 1 m from the goal. Translations are 0.25 m and rotations are 15°. The native Player resolves collisions and renders uncached off-grid observations. The 144 target views account for 1,440 paired runs.
* The native matched panel contains 240 pairs comparing a new layout with a same-type familiar room. The 120 distinct familiar trials are each used twice. The new-layout side has 229 distinct target, starting position and heading combinations. Check all 240 seed and starting-position links in [matched_pairs.csv](checks/matched_pairs.csv). The tighter 125-pair subset bounds cosine, distance, detour and bearing gaps by 0.03, 0.50 m, 0.25 and 45°, respectively. No matched pairs enter the random panel's denominator.
* The cardinal panel tests all 5,864 goal views with ten eligible starts each, using measured transitions and 90° turns. This separate motion protocol is reported on its own. Starting distance is at least 1 m and the initial pose is outside the aligned goal zone.

## Reading the tables

[Paired effects](checks/paired_effects.csv) count jointly positive outcomes and changes in each direction for identical jobs. The estimated change in percentage points is 100 times the difference between mean-only and sampled-only counts divided by all trials in that row. [Pooled diagnostics](checks/pooled_diagnostics.csv) partition arrivals without correct STOP into wrong stops and timeouts. An agent can still be inside the region at timeout. [Decision budgets](checks/decision_budgets.csv) rescore the same paths by decision number without extending terminated runs. [Radii](checks/radii.csv) rescales the walking threshold alone.

Each view belongs to the high group when its maximum ResNet-50 cosine to the same-type reference panel reaches the familiar-room cutoff. The eight layouts contain 797 high and 5,067 low views. The new bedrooms and bathrooms have no high group. [Common support](checks/common_support.csv) therefore averages high-minus-low differences over the four kitchens and living rooms with both groups. Its interaction row subtracts the sampled contrast from the mean-code contrast. [Gallery weighting](checks/gallery_weighted_native_rates.csv) estimates each native random room's outcome rate by weighting its group rates by the room's actual gallery mix.

[Trial-level](checks/paired_episodes.csv), [target-level](checks/by_target.csv) and [room-level](checks/by_room.csv) tables permit regrouping. The paired-effect intervals use 10,000 target bootstrap draws within each fixed room and similarity group, retaining both encodings and all ten starts together. Pooled rates preserve observed cell sizes. Common-support contrasts give each eligible room equal weight. Seed 20270101 is fixed for each protocol. These exploratory percentile intervals quantify sensitivity to reweighting goal images in these layouts. No independent-pair interval is assigned to the matched controls because their reuse creates dependence.

## Optional inference and independent checks

Use the [v3.0.0 staged inference setup](../../v3.0.0/unseen/reproduction/README.md), with its external assets, native Player, training package, CUDA-enabled PyTorch and verified checkpoint. The following PowerShell commands start in this directory after setting `VUSFA_ROOT`, `VUSFA_THOR_ROOT`, `VUSFA_CHECKPOINT` and `PYTHONPATH` as documented there. Use a fresh replay folder outside either evidence tree.

```powershell
$base = (Resolve-Path ../../v3.0.0/unseen).Path
$job = 'D:/v31-unseen-replay'
python -B "$base/reproduction/stage.py" --dest $job --mode registered
Copy-Item -LiteralPath ./mean_unseen.py -Destination "$job/unseen/mean_unseen.py"
python -B -u "$job/unseen/mean_unseen.py" cardinal
python -B -u "$job/unseen/mean_unseen.py" fullnative
python -B decision_audit.py --baseline $base --staged $job --output rebuilt/decision_audit.json
python -B audit_geometry.py --baseline $base --output rebuilt/geometry_audit.json
```

The [decision audit](checks/decision_audit.json) matched all 58,640 sampled action sequences (596,462 decisions) and all 18,507,544 direct mean-code decisions. Reconstructing native distances on [648,175 observed poses](checks/geometry_audit.json) gave a maximum absolute discrepancy of less than one micrometre.

The optional decision check reruns the sampled cardinal Actor and reconstructs mean-code action probabilities directly from the two means. The geometry check recomputes walking distances for both native encodings from the original surveyed fields, without opening the simulator. Results can vary with rendering and numerical libraries. To compare freshly generated trajectories, set `--data` to a new evidence directory. Repack fresh outputs there with `python -B pack.py --baseline $base --replay "$job/unseen" --controls $controls --output $evidence`, where `$controls` contains the four familiar `FloorPlan*.control.mean.jsonl` files from the original v3.0.0 paired diagnostic. The archived 120 linked control rows are sufficient for the offline analysis.
