# Mean and sampled encodings on the four-heading graph

This supplementary test uses the 90° transition graph in the four familiar rooms. The native simulator uses 15° turns and a different distance field. Keep their denominators separate.

For each of the 28,170 registered v3.0.0 trials, the frozen round-2,500 policy sees one current image and one goal image. We evaluate both latent means in place of the two sampled codes. The policy still **samples a categorical action** using the same per-trial uniform stream as the sampled baseline. The collision mask, transition table, starts, goals and 500-action limit are unchanged. No parameter is updated.

## Paired results

| Panel | Trials | Arrivals, sampled → mean | Correct stops, sampled → mean | Timeouts, sampled → mean |
|---|---:|---:|---:|---:|
| Known controls | 950 | 133 → 399 | 123 → 388 | 0 → 284 |
| Known controls with feasible headings | 900 | 133 → 399 | 123 → 388 | 0 → 240 |
| Held-out goals | 26,900 | 1,755 → 5,384 | 1,062 → 2,510 | 2 → 4,283 |
| Image-swap arms | 320 | 17 → 46 | 6 → 1 | 0 → 47 |

The feasible controls are a subset. Bedroom image 1624 faces 240°, beyond the strict 25° heading tolerance for every cardinal heading. All 2,690 held-out views have feasible headings. Each held-out goal has ten starts. Arrival requires a graph walking distance ≤1 m and heading error <25° at any time. A correct stop requires an explicit STOP while inside that region. Timeouts count as failures for stopping.

Correct stops increased by 1,448 on the held-out panel. The possible-overlap group gained 1,522 (927 → 2,449 of 11,930), while the disjoint group lost 74 (135 → 61 of 14,970). In the latter group mean coding raised arrival by 7.78 percentage points but lowered correct stopping by 0.49 points. A larger fraction of routes reached the requested neighbourhood without completing the task.

Enumerating the actual common stop poses on this graph gives a similar pattern. On the 10,010 trials with shared poses, correct stops rose from 863 to 2,401. On the 16,890 trials without them, correct stops fell from 199 to 109. In the latter subset a small high-minus-low visual similarity gap remained under mean coding (+0.72 points, 95% interval +0.27 to +1.23). The matched change in this gap across encoding modes was +0.23 points (−0.41 to +0.86).

For the paired swap, each start was tested with two held-out pictures whose nearest training views differ. We counted stops near the training view most similar to the **supplied** picture and near the one most similar to the **alternate** picture. These counts were 31 versus 31 for sampled codes and 124 versus 17 for mean codes, out of 320 arms each. The paired change in this preference was +33.44 points (95% cluster interval +25.00 to +42.50). This measures attraction to familiar endpoints, distinct from correct stopping at either new destination.

## Recompute from trajectories

Use Python 3.11+ and NumPy. Run in this directory with the [v3.0.0 evaluation inputs](../../v3.0.0/evaluation/) present in the same repository.

~~~sh
python -B reproduce.py --v3 ../../v3.0.0 --out cardinal-checks
~~~

The verifier reads each room's frozen geometry, registered jobs and sampled trajectories from v3.0.0 and the four compressed mean traces here. It checks the baseline manifest hashes, complete unique keys, metadata, per-step masks and transitions, distances, heading errors, first hits, STOP, timeout, swap assignment and old-zone membership. It writes five outputs equivalent to [checks/](checks/).

- [paired_cardinal.json](checks/paired_cardinal.json) contains outcomes, discordant trial counts and paired swap specificity.
- [outcomes.csv](checks/outcomes.csv) gives pooled and per-room counts. The possible and disjoint rows use the 1 m grouping. For swap arms the supplied and alternate counts compare two old destinations, whereas cross-stop scores the alternate **held-out** instruction.
- [contrasts.csv](checks/contrasts.csv) reports high minus low similarity, then the difference between these gaps (mean minus sampled), in percentage points. Each row uses either equal room weights or trial pooling. The geometric screen is rebuilt at each radius. Potential overlap requires a training reference within twice the radius in the archived native anchor distance field and within 50° in heading, with tolerance 0.0001. Actual final poses are scored by graph distance and heading.
- [exact_graph_contrasts.csv](checks/exact_graph_contrasts.csv) enumerates cardinal poses at each radius. The exact_shared group has at least one pose that can satisfy both the new and a training goal. The exact_disjoint group has none.
- [encoding_effects.csv](checks/encoding_effects.csv) gives pooled mean-minus-sampled changes in arrivals, correct stops and timeouts. Its possible and disjoint panels refer to the 1 m criterion.

For the held-out and known panels we resampled goal photographs 4,000 times within room and similarity group, retaining all starts and both encodings together (seed 19591204). Restricted subsets were resampled separately. Both similarity groups must be represented for a room to enter an individual high-minus-low contrast. The swap analysis resampled four picture pairs within each room 10,000 times, keeping both instructions and all ten starts together (seed 25001204). The 95% intervals use the percentile method, are conditional on these rooms and this checkpoint, and are unadjusted across exploratory contrasts.

## Repeat model inference

Use the [v3.0.0 release](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.0.0) for `model_r2500.pt` and `familiar_visual_features_r2500.zip`. Check [their hashes](../../v3.0.0/release-sha256.txt), unpack the four NumPy arrays into a local `features` directory, and place the model beside this README. Use the matching [training modules](../../v3.0.0/training/) and PyTorch. Select a fresh output directory.

~~~sh
python -B run_cardinal_mean.py --v3 ../../v3.0.0 --model model_r2500.pt --features features --output rerun --device cuda --batch 1024 --recheck-sampled
python -B reproduce.py --v3 ../../v3.0.0 --data rerun --out rerun-checks
~~~

The optional sampled replay checks complete action sequences against the archived control before scoring. [inference_audit.json](inference_audit.json) reports zero mismatches in 28,170 checks and records the model, graph-engine and feature hashes. Inference used PyTorch 2.11.0+cu128 with TF32 matrix multiplication disabled and NumPy 2.5.1. CPU inference is available with `--device cpu`. Different numeric backends may affect categorical decisions near a threshold. The recorded traces can be verified without a GPU, a renderer or the feature archive.
