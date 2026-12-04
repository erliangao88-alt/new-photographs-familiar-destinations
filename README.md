# New Photographs, Familiar Destinations?

**Zero-shot visual navigation with successor representations**

A robot reaches the region shown in a kitchen photograph and keeps going. Fifty steps into its run, it stops somewhere else. If we score only arrival, it succeeded. If we asked it to deliver something at the photographed location, where did it finish the job?

![Top-down replay of kitchen goal 1188, trial 7. The robot enters the requested region at step 11 and stops outside it at step 50.](assets/goal-1188-trial-7.gif)

**[Score this run yourself](https://erliangao88-alt.github.io/new-photographs-familiar-destinations/)** · [Four-room study and bilingual reports](versions/v2.0.0/README.md) · [Original kitchen study](versions/v1.0.0/README.md)

*Goal 1188, trial 7.* The robot started 2.56 m from the requested view. At step 11 it was 0.97 m away and faced within 15° of the requested heading. Its final STOP was 1.14 m away, at a pose acceptable for two training goals.

## When does a new photo lead back to an old destination?

The original kitchen experiment tested 675 held-out goal images from ten starts each. The Actor reached the requested pose region **811 times in 6,750 episodes** and stopped there **668 times**. Of those correct stops, **551 also qualified for a training goal**. Visually similar images had a **13.72 percentage-point** advantage in correct stopping. Among the 435 goals with disjoint stopping regions, the advantage was **0.54 points**. [Kitchen results and reproduction](versions/v1.0.0/README.md)

![Kitchen study. The high-minus-low visual similarity gap was 13.72 percentage points overall and 0.54 among disjoint goals.](assets/similarity-gap.png)

The four-room study asks whether the same pattern appears across a kitchen, living room, bedroom and bathroom. A separately trained policy completed **26,900** native trials with **2,690** held-out images. It reached the requested region **1,798** times and stopped correctly **1,487** times. **1,040** correct stops also earned credit for a scored training destination. The room-averaged high-minus-low correct-stop gap was **+6.63 points** overall and **+0.36 points** with disjoint regions (95% interval −0.08 to +0.82). [Four-room data and methods](versions/v2.0.0/evaluation/)

## What happens when the furniture changes?

We changed the color of one known target in each room. In the **same recolored world**, across 200 paired native starts, the Actor stopped correctly **127 times with the original photo** and **47 times with the updated photo**. Changing the request cost 40.0 percentage points in correct stops (95% paired interval −47.5 to −32.5). The effect was visible for each of the four objects. [Goal photographs, four conditions and raw trajectories](versions/v2.0.0/appearance/)

In eight previously unseen rooms, the Actor reached 49 requested pose regions and stopped correctly 27 times in 1,470 native trials. A supplement pairs familiar and unseen tasks by image similarity and starting difficulty. [Unseen rooms](versions/v2.0.0/unseen/) · [Selected successful native replays](versions/v2.0.0/videos/)

A question for the next experiment is whether a familiar landmark can guide a robot to a nearby new facility. If training previously rewarded stopping at the landmark, the same experience might also cause the robot to stop one destination early. The four-room report proposes comparing equally familiar landmarks with different histories of STOP reward. [English and Chinese reports](versions/v2.0.0/reports/)

These studies revisit VUSFA's zero-shot evaluation and build on earlier work measuring distance to trained targets. The original VUSFA Table 1 reports automatic arrival over all enumerated goal states. Our released trajectories let readers compare an arrival with an explicitly chosen STOP. [VUSFA](https://arxiv.org/pdf/1908.06376) · [Zhu et al.](https://cs.stanford.edu/groups/vision/pdf/zhu2017icra.pdf) · [Navigation evaluation criteria](https://arxiv.org/abs/1807.06757)

[Download v2.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v2.0.0) · [Download v1.0.0](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/releases/tag/v1.0.0) · [License](LICENSE) · [Attribution](NOTICE.md)
