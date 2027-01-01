# New Photographs, Familiar Destinations? · v3.0.0

**One current view, four familiar rooms and eight new layouts**

[English report](reports/single-frame-navigation-en.pdf) · [中文实验报告](reports/single-frame-navigation-zh.pdf) · [Navigation films](videos/) · [Model and reproduction packages](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.0.0)

This study replays the four-room evaluation of [v2.0.0](../v2.0.0/) with a separately trained single-frame successor-feature policy. A current observation and a fixed target photograph enter a frozen ResNet-50. A variational encoder, successor predictor and goal weights support the policy. The implementation adapts [Siriwardhana et al.](https://arxiv.org/abs/1908.06376) to synchronous PPO, local route supervision, a LoCoBot action interface and explicit stopping.

## The frozen policy

- **Checkpoint** · Round 2,500, 20,480,000 transitions, seed 351. The [freeze record](freeze.json) includes SHA-256 hashes of the original save and the exported inference model. The release supplies the policy parameters without optimizer or replay state.
- **Sampling** · Four simultaneous Players, 512 logical lanes per room, four steps per lane. Each 8,192-step batch receives four passes. Minibatch 512, microbatch 256, discount 0.958, initial learning rate 0.00002 with linear decay. [Training code and 2,500 online rounds](training/)
- **Panel** · Five goals per room were trained. V3 replaced the refrigerator, curtains-and-light view and toilet with a brown door, balcony doors and a bathroom window. After reviewing online performance and initial controls we retained 19 training references, five in the kitchen, four in the living room and five in each other room. Every scored similarity, overlap test and terminal attribution uses that panel. All 20 trained identities are excluded from the 2,690 novel goals. V2 and v3 share 16 scored training views.
- **Controller** · The primary Actor samples both latent codes at each decision and draws a masked categorical action. In the additional mean-code diagnostic, both latents take their means and categorical sampling continues. The model, initialization poses and per-episode action quantiles are unchanged. The supplementary SF controller retains the Actor STOP decision and previews four possible next observations to rank legal moves.

## How much does a new photograph tell the robot?

The native robot translates 0.25 m, turns 15° and may STOP. Each trial permits 500 decisions. An arrival requires walking distance at most 1 m and orientation error below 25°. Correct stopping also requires STOP there. These local pose tolerances differ from the original paper's exact-state criterion.

| Same frozen checkpoint | Trials | Arrivals | Correct stops |
|---|---:|---:|---:|
| Known goals, sampled codes | 950 | 153 | 147 |
| Known goals, mean codes | 950 | 929 | 929 |
| All held-out photos in familiar rooms, sampled codes | 26,900 | 826 | 627 |
| New layouts, random native sample, sampled codes | 1,440 | 36 | 19 |

On 800 paired starts for 16 common known views, the v2 sampled Actor stopped correctly 484 times and v3 did so 126 times. Both observation history and the training run changed. The **within-v3** comparison is the one that isolates latent sampling. [Per-destination scores](evaluation/known_destinations.csv) · [Paired checks](evaluation/additional_checks.json) · [First decisions](evaluation/first_decision.json)

### Shared credit and pass-through

Of the 627 correct stops for held-out requests, **373 also satisfy a training reference**. The high-minus-low similarity gap is +2.07 percentage points (95% interval +1.44 to +2.69), equal-weighting rooms. Among the 14,970 disjoint trials it is +0.22 points (−0.18 to +0.66). The interval includes zero. Of 199 visits without a correct stop, 67 ended at training references and 132 elsewhere. [Cells and counts](evaluation/trial_cells.csv) · [Radius and weighting sensitivity](evaluation/overlap_sensitivity.csv)

### Photo swaps at identical starts

Sixteen pairs of new requests receive ten paired starts each. No qualifying pose can satisfy both the new goal and one of the scored training references. The two photos have different nearest old goals by visual similarity.

| 320 instructions per policy | Arrivals | Correct STOP | Any old STOP | Old goal nearest supplied photo | Old goal nearest alternate photo |
|---|---:|---:|---:|---:|---:|
| Sampled codes | 6 | 3 | 109 | 22 | 28 |
| Mean codes | 22 | 0 | 270 | 192 | 66 |

The last two columns can overlap. The mean-code difference is +39.38 percentage points, with a paired 95% interval of +20.63 to +57.50. The sampled-code difference is −1.88 points (−5.31 to +2.50). Under mean codes, **19 of the 22 visits** ended at an old reference. This dependence on the inference rule is central to the interpretation. [Pair bootstrap](evaluation/swap_specificity.json)

The separate balanced set of 320 requests includes both possible-overlap and disjoint tasks. The sampled Actor recorded 13 correct stops, successor-value lookahead two, and the mean Actor 52. Among the latter, 51 also qualified for an old destination. These paired checks use subsets of tasks and do not expand the primary census. [Controller contrasts](evaluation/paired_controller_contrasts.json) · [Mean-code controls](evaluation/paired_mean_summary.json)

### Layout and material interventions

In eight new rooms, 797 of 5,864 images crossed the corresponding familiar-room cutoffs. Only four rooms provided both similarity groups. The native sample had 19 correct stops in 1,440 trials. The small number of successes limits comparisons between layouts. The 58,640-trial four-heading census and the 240 matched comparisons are reported separately. [Unseen-room study](unseen/)

In the same recolored scene, retaining the original photo gave 31/200 stops and refreshing it gave 22/200. The estimated change was −4.5 points (−9.5 to +0.5). Changing both the scene and target photo relative to the original cost 12 successes, 11 of them in the bathroom. [Paired appearance intervention](appearance/)

## Recalculate on CPU

From this version directory, with Python and NumPy installed, run

~~~sh
cd evaluation
python reproduce_familiar.py --protocol native --method actor --expanded-goals-per-room -1
python reproduce_familiar.py --method mean
python compare_decisions.py
python swap_specificity.py
python additional_checks.py --v2 ../../v2.0.0/evaluation --out rebuilt
~~~

Expect 950 known, 26,900 held-out and 320 swap trials in the first command. The corresponding correct stops are 147, 627 and 3. The second yields 929, 52 and 0 for the known, stratified and swap samples. The fourth gives −1.875 and +39.375 percentage points for the supplied versus alternative reference.

[Offline instructions](evaluation/FAMILIAR_REPRODUCTION.md) · [New simulator runs](evaluation/SIMULATION.md) · [Training requirements](training/) · [Release checksums](release-sha256.txt) · [Provenance and licensing](../../NOTICE.md)

Each of the [19 videos](videos/) shows a successful voluntary stop. Nine replay registered trials. Ten were recorded separately for illustration. Fifteen starts are at least 3 m away. Four goals have no standard start that distant. The selected videos do not estimate a success rate.
