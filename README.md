# New Photographs, Familiar Destinations?

**Zero-shot visual navigation with successor representations**

A robot reaches the spot shown in a kitchen photograph and keeps going. At step 50 it stops somewhere else. A first-arrival score credits the trip. A person waiting for a delivery would have a different question. Where did it stop?

![Kitchen goal 1188, trial 7. The robot enters the requested region at step 11 and stops outside it at step 50.](assets/goal-1188-trial-7.gif)

**[Score this trajectory yourself](https://erliangao88-alt.github.io/new-photographs-familiar-destinations/)** · [Paired study](versions/v3.1.0/) · [English report](versions/v3.1.0/reports/paired-navigation-en.pdf) · [中文报告](versions/v3.1.0/reports/paired-navigation-zh.pdf) · [19 videos](versions/v3.0.0/videos/)

## Three trained policies, one question

Can a navigator distinguish a new destination from a familiar place that happens to earn the same credit? We revisit [VUSFA](https://arxiv.org/abs/1908.06376) in AI2-THOR, measuring first arrival, voluntary STOP and the training destinations each final pose would also satisfy.

| Study | Observation history | Training and test panel | What changed |
|---|---|---|---|
| [v1.0.0](versions/v1.0.0/README.md) | Four frames | One kitchen, 5 trained goals, round 1,665 | A first audit of 675 held-out photographs, including image swaps and a successor-value check |
| [v2.0.0](versions/v2.0.0/README.md) | Four frames | Four rooms, 20 trained goals, 19 references, round 1,959 | 2,690 held-out photos, eight new layouts, controlled recoloring and an endpoint audit |
| [v3.0.0](versions/v3.0.0/README.md) | One current frame | Four rooms, 20 trained goals, 19 references, round 2,500 | Three training views replaced. Repeated the four-room experiments and paired two ways of running the same policy |
| [v3.1.0 · v3.1.1](versions/v3.1.0/README.md) | One current frame | Same frozen v3.0.0 policy | Completed paired inference tests in all four familiar rooms, eight new layouts and the furniture interventions |

The three training runs use different reference panels. Within each study we compare the correct-stop rate for visually similar and dissimilar requests. When we restrict the comparison to success regions that cannot overlap a scored training destination, the gap narrows in every version.

| High minus low similarity, percentage points | All novel requests | Disjoint requests |
|---|---:|---:|
| Kitchen | +13.72 | +0.54 |
| Four rooms, four frames | +6.63 | +0.36 |
| Four rooms, one frame, sampled codes | +2.07 | +0.22 |
| Four rooms, one frame, mean codes | +10.48 | +0.17 |

The last two rows use identical tasks, model weights and action random streams. They differ only in how the observation and goal are encoded. Earlier versions also changed the training run and reference panel.

## A photograph can select an old destination

In 26,900 paired trials with new photographs, using the two encoder means raised correct stopping from **2.33% to 13.00%**. Of 3,498 correct mean-code stops, 3,326 also satisfied a training destination. Where an old and a new goal could not share a stop, arrivals rose from 173 to 1,087 while correct stops changed from 84 to 76.

We then changed the photograph at the same starting pose. Across 320 disjoint requests, the mean-code robot stopped at the training goal most similar to the supplied photo 192 times, versus 66 for the alternative photo. With sampled codes the counts were 22 and 28. The choice of encoding changes how strongly a new request draws the robot to a particular old place.

In eight new layouts, arrivals rose from 36 to 424 on 1,440 native trials. Correct stops rose by just one, from 19 to 20. Of the 424 visits, 372 ended outside the goal region. On known tasks, switching from the training-time means to sampled codes cut correct stopping from 97.79% to 15.47%. The report tests the arrival criterion, the role of familiar neighbours and the cost of changing how the policy reads its input.

[Same start, two photographs](versions/v3.1.0/reports/paired-navigation-en.pdf#page=7) · [Recompute the numbers](versions/v3.1.0/README.md#reproduce-all-four-panels) · [New layouts](versions/v3.1.0/unseen/) · [Changing the furniture](versions/v3.1.0/appearance/)

## The landmark-hub conjecture

We tested 1,497 novel photographs with stopping regions disjoint from the familiar destinations. For 873 photographs under mean encoding, at least six of ten starts ended at a single wrong familiar destination for that photograph. **623 of those photographs led to just four places**, one per room. With sampled codes only six photographs cleared the threshold, five at the bathroom sink and one at the bathroom window. [See the counts](versions/v3.1.0/familiar/checks/landmark_degrees.csv).

Could a landmark that draws the robot to the wrong door help it find the right one? Inspired by the hubs of [scale-free networks](https://doi.org/10.1126/science.286.5439.509), we propose grouping several services around a distinctive landmark. [Section 8.1](versions/v3.1.0/reports/paired-navigation-en.pdf#page=14) describes how to test whether using it as a waypoint helps the robot stop at the requested service.

[Updated report v3.1.1](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.1.1) · [Paired study v3.1.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.1.0) · [Download v3.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.0.0) · [v2.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v2.0.0) · [v1.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v1.0.0) · [License](LICENSE) · [Attribution](NOTICE.md)
