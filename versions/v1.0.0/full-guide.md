# New Photographs, Familiar Destinations?

**Zero-shot visual navigation with successor representations**

In an AI2-THOR kitchen, we test how well VUSFA uses successor features (SF) to navigate to the place shown in a new goal photograph.

[Read the English report (PDF)](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/report/new-photographs-familiar-destinations.pdf) · [Recompute the results](#recompute-the-results) · [Explore the evaluation data](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/evaluation/)

**The robot entered the goal region at step 11. It kept moving and stopped at step 50. Should this count as success?**

![Animated top-down replay of the VUSFA Actor navigating to held-out goal 1188. It enters the goal region at step 11, then stops outside it at step 50.](https://raw.githubusercontent.com/erliangao88-alt/new-photographs-familiar-destinations/f6e2855f636e68e3f216daf60cd7d78872ec8cba/assets/goal-1188-trial-7.gif)

**[Score this run yourself](https://erliangao88-alt.github.io/new-photographs-familiar-destinations/)** · Replay the route and switch between arrival and correct STOP.

*Goal 1188, trial 7.* The Actor started 2.56 m from the requested view. At step 11 it was 0.97 m away with a 15° heading error. Its final STOP was 1.14 m from the requested view, at a pose that qualified for two training goals. The same recorded route therefore earns credit for arrival and misses the correct-stop criterion.

This study revisits the zero-shot protocol of [Siriwardhana et al. (2019)](https://arxiv.org/abs/1908.06376). We ask how often a new goal photograph leads the robot to a destination that also qualifies for a familiar training goal.

## Does the stopping advantage survive spatial separation?

![The Actor's high-minus-low visual-similarity gap in correct stopping is 13.72 percentage points (95% interval 10.70 to 16.74) across all 675 held-out goals and 0.54 points (−0.50 to 1.66) among 435 goals whose success regions are disjoint from every training goal.](https://raw.githubusercontent.com/erliangao88-alt/new-photographs-familiar-destinations/f6e2855f636e68e3f216daf60cd7d78872ec8cba/assets/similarity-gap.png)

Across all held-out goals, correct stopping was **13.72 percentage points** more common in the high-similarity group. Among goals whose success regions were spatially separate from every training goal, the gap was **0.54 points**. Both estimates use the same frozen Actor and count an active STOP within 1 m of the goal by navigable distance and less than 25° from its heading. The intervals come from resampling target floor positions.

## Recompute the results

From the repository root, run the offline scoring script with **Python 3.10+**.

```sh
python evaluation/reproduce.py
```

Two lines from the expected Actor output give the arrival count, correct stops and the comparison plotted above.

```text
  Held-out arrivals 811; correct stops 668; also valid for a training goal 551
  High minus low correct stopping: 13.72 pp; disjoint-goal subset: 0.54 pp.
```

The [scoring script](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/evaluation/reproduce.py) reads the recorded paths from the [trajectory archive](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/evaluation/data/audit.zip) in [release v1.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v1.0.0). It runs on CPU with the Python standard library and needs no simulator, downloaded visual encoder or retraining. The archive contains **13,600** main-evaluation trajectories and **1,600** additional goal-exchange trajectories. See the [evaluation directory](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/evaluation/) for the registration, scoring code and live-policy evaluation requirements.

## What the robot actually did

We froze one policy in AI2-THOR's FloorPlan1 kitchen. Five target photographs had been used in training. All other 675 cardinal views were held out and ranked by their maximum frozen ResNet-50 cosine similarity to the training views. Each target was tested from ten reachable, initially unsolved poses. Both controllers received the same starts, headings and random seeds, with a 500-step limit per episode.

An **arrival** is any visit within 1 m of the assigned goal by navigable distance and within a heading error strictly below 25°. A **correct stop** requires the agent to issue STOP there. Each percentage below uses all episodes in its row.

| Goal set | Episodes per controller | Actor arrival | Actor correct stop | SF lookahead arrival | SF lookahead correct stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained, 5 goals | 50 | 47 (94.00%) | 46 (92.00%) | 40 (80.00%) | 40 (80.00%) |
| Held out, 337 low-similarity goals | 3,370 | 148 (4.39%) | 102 (3.03%) | 72 (2.14%) | 53 (1.57%) |
| Held out, 338 high-similarity goals | 3,380 | 663 (19.62%) | 566 (16.75%) | 432 (12.78%) | 407 (12.04%) |

In §5 of the preprint, the Actor reached its assigned held-out goal in **811 of 6,750** episodes and stopped correctly in **668**. In **551 of those 668** successful stops, the very same final pose would also satisfy a training goal. In §6, the high-minus-low difference in correct-stop rates was **13.72 percentage points** (95% interval 10.70–16.74). Among the 435 held-out targets whose success regions were disjoint from all trained destinations, the Actor stopped correctly in 30/1,440 high-similarity trials and 45/2,910 low-similarity trials. The difference fell to **0.54 points** (−0.50 to 1.66). The report also scores the same paths at 0.50 m and 0.25 m, and clusters its uncertainty estimates by target floor position.

In the original VUSFA implementation, entering the exact discrete target state ends an episode automatically. The local spatial tolerances allow us to study recognition and overlapping endpoints explicitly. The percentages above measure our kitchen experiment; the report separately audits the neighbourhood structure of the authors' four released scenes.

### What changed when we exchanged the goal image?

In §7.1 of the preprint, each pair of photographs was tested from ten shared starts. We kept the start pose and seed fixed, supplied each image in turn, and scored each final STOP against both destinations. Each row contains 400 episodes (20 pairs × 10 starts × 2 images). Subtracting the alternative-image stop rate from the supplied-image stop rate gives the difference in the last column.

| Controller | Similarity | STOP at supplied goal | STOP at alternative goal | Difference (percentage points) |
| --- | --- | ---: | ---: | ---: |
| Actor | High | 56/400 | 6/400 | 12.50 |
| Actor | Low | 1/400 | 0/400 | 0.25 |
| SF lookahead | High | 50/400 | 0/400 | 12.50 |
| SF lookahead | Low | 1/400 | 2/400 | −0.25 |

Both controllers stopped more often at the supplied goal on high-similarity pairs. Each stopped correctly only once on low-similarity pairs, leaving too few correct stops to judge whether it distinguished the images. The archive records the main Actor trials in `actor.jsonl` and the goal exchanges in `extra_actor.jsonl` and `extra_sf.jsonl`. The [paired scoring script](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/evaluation/cross_score.py) also computes intervals by resampling goal pairs.

## Model, training and evaluation

Four recent observations and a target photograph pass through a frozen visual backbone. The variational state and goal encodings feed a successor-feature predictor and a goal-weight head. Their inner product estimates value, and the Actor also receives the predicted successor features. We kept this central VUSFA design while adapting training to synchronous PPO, five actions including STOP, dense potential-based rewards and auxiliary route-action supervision.

| Training setting | Value |
| --- | --- |
| Task | One fixed-layout kitchen, five image goals, random feasible starts and headings |
| Sampling | 2,048 balanced logical robots × four steps, giving 8,192 new transitions per round |
| Optimization | Four PPO passes, minibatch 512, Adam, initial learning rate 0.00002, discount 0.958 |
| Motion | Forward/backward 0.25 m, left/right 15°, explicit STOP |
| Representation | Frozen legacy ResNet-50. The SF loss trains its predictor with the shared variational encoder detached on this loss path. |

The **Actor** evaluates a frozen policy with sampled state and goal encodings. The **SF lookahead controller** retains the Actor's STOP decision. When it continues, four independent simulator copies preview forward, backward, left and right; the controller ranks the legal moves by the successor value of their resulting observation histories. This supplementary controller has access to simulated next observations and omits the immediate reward from its ranking. [Barreto et al. (2017)](https://proceedings.neurips.cc/paper_files/paper/2017/file/350db081a661525235354dd3e19b8c05-Paper.pdf) instead learn action-conditioned successor features for generalized policy improvement.

## Files and runtime

| Location | Contents |
| --- | --- |
| [training/](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/training/) | PyTorch training code, the five-goal run configuration and setup requirements |
| [evaluation/](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/evaluation/) | Paired inference, goal exchange, trajectory records, and offline scoring |
| [checkpoints/round_01665.pt](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/checkpoints/round_01665.pt) | Frozen local model at round 1,665, after 13,639,680 environment steps |
| [report/](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/report/) | English PDF of the study |

The checkpoint is **27,297,933 bytes**, SHA-256 `f16a353a87f3fb4b259e220c1515a5185c8ad8784dd776c1eb04315c0fc625f3`. The image encoder is distributed separately; its [download and checksum](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/NOTICE.md) identify the exact legacy weights. Fresh navigation rollouts and training also require the calibrated kitchen assets and custom Windows LoCoBot player described in the [training setup](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/training/). Offline rescoring uses the recorded trajectories directly.

## License and attribution

Our original project code and locally trained policy parameters are released under the [MIT License](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/LICENSE). [Provenance and attribution](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/blob/f6e2855f636e68e3f216daf60cd7d78872ec8cba/NOTICE.md) identifies the original VUSFA paper and source revision, the pretrained visual weights, and AI2-THOR. When discussing the results, cite the report as *New Photographs, Familiar Destinations? Success criteria, visual similarity and spatial overlap in VUSFA zero-shot navigation* and identify the checkpoint or repository revision used.
