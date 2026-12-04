# New Photographs, Familiar Destinations? · v2.0.0

**Shared success regions and active stopping in successor-feature navigation**

If a robot stops at the correct place for a new photograph, would that pose also have earned a reward for an old photograph? This study follows a frozen Actor through four familiar rooms, eight unseen layouts and a controlled furniture recolor. It preserves the actions and final poses so that readers can score both reaching the place and choosing to stop.

[English and Chinese reports](reports/) · [17 native navigation videos](videos/) · [Weights, recovery checkpoint and release downloads](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v2.0.0) · [Original kitchen study](../v1.0.0/README.md)

## What counts as success?

An **arrival** is any visit within 1 m of the requested camera position by walking distance and less than 25° from its heading. A **correct STOP** requires the Actor to issue STOP there. A trial may enter that region, leave it and stop at an old destination. Each run has a 500-action budget. The trajectories also support rescoring at 0.5 m and 0.25 m.

The native Actor moves forward or backward by 0.25 m, turns 15° and can stop. A separate finite-graph evaluation uses measured 90° turns and graph walking distances. Each protocol draws its own starts. Paired interventions within each protocol reuse the same start poses and seeds.

## Four familiar rooms

The policy trained in a kitchen, living room, bedroom and bathroom. In an independent frozen control of 19 known destinations, it reached the requested region in **583/950** native trials and stopped correctly in **574/950**. The held-out study introduced new reference photos in those same rooms.

| Native evaluation | Goal images | Episodes | Arrived | Correct STOP |
|---|---:|---:|---:|---:|
| Known destinations | 19 | 950 | 583 | 574 |
| Held-out destinations | 2,690 | 26,900 | 1,798 | 1,487 |

Of the **1,487** correct held-out stops, **1,040** also qualified for at least one scored training goal in the same room. For each held-out photograph we computed its maximum frozen ResNet-50 cosine similarity to the room's reference images. The high-minus-low correct-stop difference, averaged equally over rooms, was **+6.63 percentage points** (95% goal-cluster interval +5.59 to +7.70). It was **+0.36 points** (-0.08 to +0.82) for goal regions certified disjoint from every scored reference. The primary room-equal interval for this disjoint subset includes zero. Pooling trials gives +0.40 points (+0.04 to +0.76). Table 4 reports both weighting schemes. The report also follows episodes that entered the requested region and subsequently stopped elsewhere. [Familiar-room data and scoring](evaluation/)

A separate image-swap experiment gave each of two requests to the same Actor from the same pose with identical random streams. The terminal pose changed in 120 of 160 native pairs. Across 320 requests, five stops satisfied the supplied goal, four the alternative, 103 another scored training destination and 208 another location. Fifteen stops qualified for the training image most similar to the supplied photo, versus 31 for the one most similar to the alternative photo. These counts help distinguish a response to the request from a general tendency to finish at familiar places.

## Eight unseen layouts

We kept the four training-room similarity cutoffs and applied each one to two unseen rooms of the corresponding type. Of 5,864 candidate cardinal views, 583 cleared their cutoff. Neither unseen bedroom supplied a high-similarity view. A separate within-room median split would conceal this difference in available goals.

| Unseen-room evaluation | Goal images | Episodes | Arrived | Correct STOP |
|---|---:|---:|---:|---:|
| Native sample, high similarity | 51 | 510 | 11 | 7 |
| Native sample, low similarity | 96 | 960 | 38 | 20 |
| Full four-heading gallery | 5,864 | 58,640 | 3,699 | 1,445 |

Among the 1,470 native trials, 149 entered the 1 m position radius, 49 also attained the required orientation and 27 stopped correctly. A separate comparison matched unseen tasks to familiar-room tasks with disjoint goal regions on visual similarity, starting distance, route detour and initial bearing. There were **3 familiar-layout and 8 unseen-layout correct stops in 260 pairs**, which reused 140 distinct familiar trials. Success was infrequent in both arms. [Unseen-room images, registered comparisons and traces](unseen/)

## Changing the furniture and the photograph

We recolored one target object or one background object per room. The target/background pairs were a stool and cabinet, armchair and TV stand, desk and chair, and metal rack and mirror. A native Unity material action retained the original texture and lighting. All 32,496 cardinal state-action checks and 384,861 ordered shortest-path comparisons agreed across the original, target-recolored and background-recolored worlds.

| Native world | Goal photograph | Arrived / 200 | Correct STOP / 200 |
|---|---|---:|---:|
| Original | Original | 129 | 128 |
| Recolored target | Updated | 56 | 47 |
| Recolored background | Updated | 116 | 115 |
| Recolored target | Original | 128 | 127 |

The two recolored-target arms hold the world, start and seed fixed. Updating only the photograph turned 89 successes into failures and nine failures into successes. The resulting difference was **−40.0 percentage points** (95% paired interval −47.5 to −32.5). Each condition used the same 50 starts within each room. The 800 native and 800 four-heading trials concern four selected objects and one new color. In each reference image, changing the target produced a greater visual change than changing the selected background object. [Photo gallery, material controls and paired estimates](appearance/)

## A testable landmark hypothesis

A landmark that the policy knows how to reach could help it find a new facility nearby. Its old STOP reward could also end the trip at the landmark. One experiment would expose the policy equally to two landmarks, reward stopping at one, then introduce a new facility near each. With non-overlapping stopping zones, regional arrival, facility STOP and premature landmark STOP distinguish the predicted outcomes. This remains a proposed experiment. Prior research connects recognizable scene anchors to human search and plans paths through learned landmark states. [Human search with anchor objects](https://doi.org/10.1177/09567976221091838) · [Successor Feature Landmarks](https://proceedings.neurips.cc/paper/2021/hash/e27c71957d1e6c223e0d48a165da2ee1-Abstract.html)

## Training and reproduction

The policy was frozen at round **1,959**, after **16,048,128 environment steps**. Four rooms with 512 logical lanes each yielded 8,192 transitions per four-step rollout. Training used four PPO passes, a minibatch of 512, a microbatch of 256, discount 0.958 and an initial learning rate of 0.00002. The final 50 online rounds produced 25,333 successes in 25,757 ended training episodes. The independent known-goal control above uses a newly drawn test sample and the frozen stochastic policy. The supplementary successor-value controller shares the Actor's STOP decision and uses simulated next observations to rank legal moves. [Training source and setup](training/) · [Committed training records](training_records/)

| Directory | What to inspect |
|---|---|
| [reports/](reports/) | English and Chinese reports with methods, tables, intervals and interpretation |
| [evaluation/](evaluation/) | Familiar-room tasks, complete trajectories, paired image swaps, Actor and SF scoring |
| [unseen/](unseen/) | Target galleries, similarity cutoffs, matched pairs and unseen-room results |
| [appearance/](appearance/) | Goal photographs, material treatment source, geometry checks and paired trajectories |
| [videos/](videos/) | Selected successful native runs, their starting distances, paths and final poses |
| [training/](training/) · [training_records/](training_records/) | PPO code, configuration, asset requirements, provenance and per-round metrics |

From this version directory, the following command checks every saved appearance trajectory at all three radii and regenerates the published paired tables with Python and NumPy.

```sh
python appearance/reanalyze.py
```

The model checkpoint has SHA-256 `b138f2be9f5f8bc225033d301ccca20d3b7d5e1ade20bf73cf9405e069ed1974`. Offline scorers read saved trajectories and the supplied geometry. The training setup lists the calibrated simulator, image encoder and room assets required for new native rollouts. [v2.0.0 release downloads](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v2.0.0)

The original VUSFA study tested every candidate discrete goal state from ten starts and scored arrival within 500 steps. Zhu et al. varied the distance between new and training targets. Watkins-Valls et al. documented runs that passed the goal and continued. Those observations motivate our separate tests of visual resemblance, shared stopping regions and the final STOP. [VUSFA](https://arxiv.org/pdf/1908.06376) · [Zhu et al.](https://cs.stanford.edu/groups/vision/pdf/zhu2017icra.pdf) · [Watkins-Valls et al.](https://arxiv.org/pdf/1909.09295)

### Score the complete four-room census

```sh
cd evaluation
python reproduce_familiar.py --protocol native --method actor --expanded-goals-per-room -1
```

Expected held-out counts: **26,900 episodes, 1,798 arrivals, 1,487 correct stops, 1,040 simultaneously accepted for a training goal.** The same command checks recorded starts, seeds, headings, termination and scores against the raw trajectories. [English report](reports/four-room-navigation-en.pdf) · [中文实验报告](reports/four-room-navigation-zh.pdf) · [Optional frozen gallery features](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/download/v2.0.0/familiar_visual_features_r1959.zip) · [Frozen Actor weights](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/download/v2.0.0/model_r1959.pt) · [Recovery checkpoint](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/download/v2.0.0/recovery_checkpoint_r1959.zip)
