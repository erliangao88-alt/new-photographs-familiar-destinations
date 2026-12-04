# New Photographs, Familiar Destinations?

**The original single-kitchen study · v1.0.0**

In AI2-THOR's FloorPlan1 kitchen, the round-1,665 Actor was trained on five reference photographs. We froze it and tested all 675 other cardinal views, using ten reachable starts per image. Scoring the same run for arrival and correct STOP revealed how often an ostensibly new destination shared a valid stopping pose with an old one.

| Goal set | Episodes per controller | Actor arrivals | Actor correct stops | SF lookahead arrivals | SF lookahead correct stops |
|---|---:|---:|---:|---:|---:|
| Five trained goals | 50 | 47 | 46 | 40 | 40 |
| 337 low-similarity goals | 3,370 | 148 | 102 | 72 | 53 |
| 338 high-similarity goals | 3,380 | 663 | 566 | 432 | 407 |

The Actor reached the requested held-out region in 811 of 6,750 trials and stopped correctly in 668 trials. In 551 of those successes, the final pose also qualified for a trained goal. High-similarity goals had a 13.72 percentage-point correct-stop advantage (95% interval 10.70 to 16.74). With disjoint stopping zones, the gap was 0.54 points (−0.50 to 1.66). Among the high-similarity image-swap trials, the Actor stopped at the requested destination 56/400 times and at the paired alternative 6/400 times.

## Replay a pass-through

Goal 1188, trial 7 entered the requested region at step 11. At step 50 it stopped at a location that qualified for two trained goals. Switch the criterion in the interactive replay to see how the same run changes score. [Interactive replay](https://erliangao88-alt.github.io/new-photographs-familiar-destinations/)

## Recompute from the tagged source

In a checkout of tag v1.0.0, run the following with Python 3.10 or newer.

```sh
python evaluation/reproduce.py
```

The offline scorer uses the Python standard library. The archive includes 13,600 main-evaluation trajectories and 1,600 additional image-exchange trajectories. The frozen model contains 27,297,933 bytes and has SHA-256 `f16a353a87f3fb4b259e220c1515a5185c8ad8784dd776c1eb04315c0fc625f3`.

[Versioned source and setup](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/tree/v1.0.0) · [Original English report](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/v1.0.0/report/new-photographs-familiar-destinations.pdf) · [v1 release](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v1.0.0) · [Four-room extension](../v2.0.0/README.md)

The [full original project guide](full-guide.md) preserves the implementation notes, reproduction commands and expected output from the earlier main page.
