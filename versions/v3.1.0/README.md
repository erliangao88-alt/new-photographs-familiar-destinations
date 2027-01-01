# New Photographs, Familiar Destinations? · v3.1.1

**What changes when the same successor-feature navigator reads an image two ways?**

[English report](reports/paired-navigation-en.pdf) · [中文实验报告](reports/paired-navigation-zh.pdf) · [LaTeX source](reports/source/) · [Download the paired evidence](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/download/v3.1.1/paired-evidence-v3.1.1.zip)

A photograph of a new destination can help the robot take a familiar route. What tells it that it has reached the right door? We compare the two inference modes across **all four evaluation panels** of the [single-frame study](../v3.0.0/). The [round-2,500 weights](../v3.0.0/freeze.json) and [training history](../v3.0.0/training/) are unchanged. No additional learning took place.

## Three questions for a zero-shot score

1. **Did the robot finish the task?** In eight new layouts the mean-code Actor visited 424 requested regions. Only 20 visits ended with the correct STOP, 372 trials finished outside the requested region and 32 timed out inside. The reach criterion in [VUSFA §7.1](https://arxiv.org/pdf/1908.06376#page=8) cannot distinguish these outcomes on its own.
2. **Could an old destination have earned the same credit?** A familiar endpoint also satisfied 95.08% of correct mean-code stops in the novel-goal panel. With disjoint regions, both encodings scored near 0.5%. A new photo can direct the robot toward its closest familiar match.
3. **What does test-time sampling buy?** [VUSFA §6.1](https://arxiv.org/pdf/1908.06376#page=7) motivates the inference switch by possible gains in exploration and generalization. At fixed weights, switching from the training-time means to sampled codes cost 82.32 points on known goals. We detected no offsetting gain in correct stopping on disjoint requests.

## Two readings of the same scene

The **sampled** Actor draws observation and goal codes from their Gaussian distributions at each decision. The **mean** Actor uses the two posterior means, matching the inputs used by the training Actor. Both sample an action from the masked categorical policy. We fix the start, goal, step limit and stream of action quantiles. The two routes can diverge at the first action. The [first-decision analysis](../v3.0.0/evaluation/first_decision.json) examines each branch in isolation.

A visit requires a walking distance of at most 1 m and a heading error below 25°. A correct STOP requires an explicit STOP while inside that region. Timeout at 500 decisions counts as a stopping failure. AI2-THOR uses our forward, backward, left, right and STOP interface, with 0.25 m translations and 15° turns. We follow the ten-start zero-shot design of [Siriwardhana et al.](https://arxiv.org/abs/1908.06376) with local pose criteria. The 90° graph is a distinct check.

### Where the extra stops occurred

| Native protocol | Paired trials | Visits, sampled → mean | Correct stops, sampled → mean | Timeouts, sampled → mean |
|---|---:|---:|---:|---:|
| Known references | 950 | 153 → 929 | 147 → 929 | 1 → 15 |
| All new goals in familiar rooms | 26,900 | 826 → 5,173 | 627 → 3,498 | 1 → 1,404 |
| ↳ Overlap possible | 11,930 | 653 → 4,086 | 543 → 3,422 | 1 → 604 |
| ↳ Disjoint | 14,970 | 173 → 1,087 | 84 → 76 | 0 → 800 |
| Paired photograph swaps | 320 | 6 → 22 | 3 → 0 | 0 → 32 |
| Eight new layouts, random panel | 1,440 | 36 → 424 | 19 → 20 | 0 → 877 |
| Eight new layouts, matched panel | 240 | 11 → 70 | 5 → 1 | 0 → 148 |

Mean coding raised the overall novel-goal STOP rate from **2.33% to 13.00%**. The 2,871 extra successes split into a gain of 2,879 where old and new regions could overlap and a loss of eight where they could not. On disjoint tasks the paired change was −0.05 percentage points (95% interval −0.23 to +0.15). This analysis keeps the same 19 scored references as v3.0.0 and excludes all 20 training identities from the novel gallery.

The actual final poses sharpen the interpretation. Of 3,498 mean-code correct stops, **3,326 (95.08%)** also satisfied a scored training destination. Counting only stops valid for the new request alone gives **254 → 172** out of 26,900, a change of −0.30 points (−0.49 to −0.12). A dual-credit stop alone does not reveal the agent's intent.

| Native high minus low similarity, room-weighted | Sampled | Mean | Paired change |
|---|---:|---:|---:|
| All held-out requests | +2.07 | +10.48 | +8.41 [6.52, 10.36] |
| Overlap possible | +2.47 | +14.08 | +11.61 [8.00, 15.15] |
| Disjoint | +0.22 | +0.17 | −0.06 [−0.58, 0.42] |

All differences are percentage points. The unit is a goal with all ten starts retained. We average the four within-room differences equally. The per-trial rates above use pooled counts. At smaller radii the disjoint set changes membership. At 0.25 m, 288 of the 296 mean-code successes classified as disjoint come from tasks with potential overlap under the original 1 m definition. [Counts](familiar/checks/cells.csv) · [Contrasts and intervals](familiar/checks/contrasts.csv) · [Radius composition](familiar/checks/radius_composition.csv)

### Which old endpoint did the photograph select?

For each of 16 photo pairs we held the starting pose and random numbers fixed and changed the instruction. On 320 requests the mean Actor stopped at the training reference most similar to the supplied photo **192 times**, against 66 for the alternative photo. The sampled counts were 22 versus 28. The paired change in preference was **+41.25 points** [24.06, 57.19]. This comparison uses the same image pairs in both modes and counts only explicit stops.

Among 1,011 mean-code visits to disjoint goals without a correct stop, 788 ended at an old reference, 147 elsewhere and 76 by timeout. In new layouts the mean Actor visited the requested region in 29.44% of trials but stopped correctly in just 1.39%. The 19 sampled successes and 20 mean successes occurred on entirely different assignments. [Time budgets](familiar/checks/budgets.csv) · [Trial pairs](familiar/checks/paired_trials.csv) · [Swap intervals](familiar/checks/summary.json)

### Additional checks

- [Four familiar rooms on the 90° graph](cardinal/) cover 28,170 pairs. Novel correct stops rose from 1,062 to 2,510, while the disjoint subset fell from 135 to 61. The graph also permits an exhaustive overlap check.
- [Eight new layouts](unseen/) include 1,440 random and 240 matched native comparisons plus the 58,640-trial four-heading census. In that census visits increased from 3,581 to 15,643 and correct stops from 1,321 to 1,438. The latter gain was +0.20 points [−0.04, 0.44]. The native sample and four-heading census have different starts and geometry.
- [Changing furniture appearance](appearance/) compares 800 native and 800 graph requests per mode. Recolouring the target and updating the photograph cost 6.0 points with sampled and 2.5 with mean codes in the native simulator. Their difference, +3.5 points [−2.5, 9.5], did not establish better resistance to recolouring.
- The [v3.0.0 SF lookahead](../v3.0.0/evaluation/) is a separate controller diagnostic. This release compares the two Actor encodings, with no change to the successor-value model.

## The landmark-hub conjecture

On 1,497 requests with disjoint stopping regions, we connected a novel photograph to an old destination when at least six of its ten starts ended in an explicit STOP uniquely assigned to that site. With mean codes, **623 of 873 edges** pointed to the four room leaders. With eight votes required, **380 of 509** still pointed to those four. With sampled codes, only six edges met the original threshold across the full panel. Five pointed to the bathroom sink and one to the window. We chose each room leader on the mean-code data at six votes. This exploratory graph measures concentration of errors.

Inspired by the hubs of [scale-free networks](https://doi.org/10.1126/science.286.5439.509), we ask whether a landmark could serve several destinations if the robot learned to use it as a waypoint. Section 8.1 proposes an equal-budget test of the final approach. [Votes](familiar/checks/landmark_edges.csv) · [Incoming photographs](familiar/checks/landmark_degrees.csv) · [Method](familiar/hubs.py)

## Reproduce all four panels

With Python 3.11+ and NumPy, run from the repository root or the extracted paired evidence bundle. Use a fresh output directory.

~~~sh
python -B versions/v3.1.0/recheck.py --out my-results
~~~

Expected native counts are listed in the order trials, visits, correct stops and timeouts.

~~~text
known sampled 950 153 147 1
known mean 950 929 929 15
heldout sampled 26900 826 627 1
heldout mean 26900 5173 3498 1404
swap sampled 320 6 3 0
swap mean 320 22 0 32
~~~

The evidence pack contains the baseline inputs for offline rescoring. The full-gallery denominator includes 320 existing mean-code trials and 26,580 new ones. The swap panel has its own assignments. Across all panels we added 116,670 trial records. The protocols overlap in scenes and tasks, so their denominators should not be pooled.

[Native audit and rerun](familiar/) · [File digests](SHA256SUMS.txt) · [v3.0.0 weights and footage](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.0.0) · [Attribution](../../NOTICE.md)
