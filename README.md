# New Photographs, Familiar Destinations?

**Zero-shot visual navigation with successor representations**

A robot reaches the spot shown in a kitchen photograph and keeps going. At step 50 it stops somewhere else. A first-arrival score credits the trip. A person waiting for a delivery would have a different question. Where did it stop?

![Kitchen goal 1188, trial 7. The robot enters the requested region at step 11 and stops outside it at step 50.](assets/goal-1188-trial-7.gif)

**[Score this trajectory yourself](https://erliangao88-alt.github.io/new-photographs-familiar-destinations/)** · [New single-frame study](versions/v3.0.0/README.md) · [English report](versions/v3.0.0/reports/single-frame-navigation-en.pdf) · [中文报告](versions/v3.0.0/reports/single-frame-navigation-zh.pdf) · [19 videos](versions/v3.0.0/videos/)

## Three studies, one question

Can a navigator distinguish a new destination from a familiar place that happens to earn the same credit? We revisit [VUSFA](https://arxiv.org/abs/1908.06376) in AI2-THOR, measuring first arrival, voluntary STOP and the training destinations each final pose would also satisfy.

| Study | Observation history | Training and test panel | What changed |
|---|---|---|---|
| [v1.0.0](versions/v1.0.0/README.md) | Four frames | One kitchen, 5 trained goals, round 1,665 | A first audit of 675 held-out photographs, including image swaps and a successor-value check |
| [v2.0.0](versions/v2.0.0/README.md) | Four frames | Four rooms, 20 trained goals, 19 references, round 1,959 | 2,690 held-out photos, eight new layouts, controlled recoloring and an endpoint audit |
| [v3.0.0](versions/v3.0.0/README.md) | One current frame | Four rooms, 20 trained goals, 19 references, round 2,500 | Three training views replaced. Repeated the four-room experiments and paired two ways of running the same policy |

The reference panels differ between versions. Within each study we compare the correct-stop rate for visually similar and dissimilar requests. When we restrict the comparison to success regions that cannot overlap a scored training destination, the gap narrows in every version.

| High minus low similarity, percentage points | All novel requests | Disjoint requests |
|---|---:|---:|
| Kitchen | +13.72 | +0.54 |
| Four rooms, four frames | +6.63 | +0.36 |
| Four rooms, one frame | +2.07 | +0.22 |

These are within-study comparisons. A difference between rows cannot isolate the effect of frame count.

## A photograph can select an old destination

The v3 sampled Actor reached 826 of 26,900 new requests and stopped correctly on 627. Of those stops, **373 also qualified for a familiar goal**. On 950 separate known-goal tasks, using the training encoder means instead of sampling the two latent codes raised correct stops from 147 to 929.

What did this more reliable familiar-route policy do with a new photo? On **320 requests with disjoint success regions**, the mean-code policy stopped at a training destination 270 times and at the requested new destination zero times. The old goal most similar to the supplied photograph earned 192 stops. The corresponding count for the alternative photograph was 66. With sampled codes the counts were 22 and 28. The inference rule changes the conclusion we can draw about visual attraction.

[Same start, two photographs](versions/v3.0.0/reports/single-frame-navigation-en.pdf#page=6) · [Recompute the numbers](versions/v3.0.0/evaluation/FAMILIAR_REPRODUCTION.md) · [New layouts](versions/v3.0.0/unseen/) · [Changing the furniture](versions/v3.0.0/appearance/)

## Can a familiar place become a useful landmark?

A landmark could guide a robot into the right neighbourhood yet draw it away from the last few metres. We propose matching two equally familiar landmarks, rewarding STOP at only one, then introducing nearby services with separate stopping regions. Regional arrival, correct service STOP and premature landmark STOP would distinguish guidance from attraction. This is a proposed experiment.

[Download v3.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v3.0.0) · [v2.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v2.0.0) · [v1.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v1.0.0) · [License](LICENSE) · [Attribution](NOTICE.md)
