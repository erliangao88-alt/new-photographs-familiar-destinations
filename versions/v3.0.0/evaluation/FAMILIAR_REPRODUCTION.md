# Scoring the single-frame successor-feature navigation study

These files describe one frozen policy from training round 2,500. The training run had 20 goal photographs. We excluded one destination from the evaluation panel following a review of training performance, after initial control runs and before the final analyses. This leaves 19 known destinations, distributed 5/4/5/5 across the rooms in the order below. We removed that reference from the similarity calibration, old-zone labels and swap design. **All 20 training images remain ineligible for novel-goal sampling.** The requested view is never the omitted view. No gradient update occurs during assessment.

## Recompute from recorded trajectories

Run these commands from the extracted familiar_reproduction.zip or from the repository's evaluation directory with Python 3.12 and NumPy. The score verifier requires neither Unity nor a GPU.

~~~sh
python reproduce_familiar.py --protocol native --method actor --expanded-goals-per-room -1
python reproduce_familiar.py --protocol native --method sf
python reproduce_familiar.py --protocol native --method mean
python reproduce_familiar.py --protocol cardinal --method actor
python reproduce_familiar.py --protocol cardinal --method sf
python compare_decisions.py
python swap_specificity.py
python additional_checks.py --out rebuilt
~~~

The optional argument --v2 ../../v2.0.0/evaluation to additional_checks.py reconstructs the previous-version comparison when run from this repository. It requires the two releases' raw known-goal trials. Without it, the reconstructed output omits that cross-version comparison.

The native Actor output has 950 known-goal trials (153 arrivals, 147 correct stops), 26,900 novel-goal trials, and 320 swap arms. The diagnostic mean mode reports 929 correct stops among the 950 paired known-goal trials. The corresponding native controls cover 320 additional stratified novel trials and the same 320 swap arms. These controls and the dedicated SF subset never increase the primary Actor denominators. Cardinal scoring covers 28,170 Actor episodes plus 640 SF episodes. The included verifier checks unique keys, starts, seeds, action counts, stop decisions, old-region membership and the 1, 0.5 and 0.25 m criteria. It replays cardinal state transitions. Native continuous distances come from the archived simulator measurements.

## Tasks and endpoints

FloorPlan1, FloorPlan201, FloorPlan301 and FloorPlan401 are the kitchen, living room, bedroom and bathroom. The native Player attempts 0.25 m translations, 15-degree turns and explicit STOP. Collision masks are temporary. The four-heading graph uses measured transitions, 90-degree turns and graph walking distance. One bedroom goal at 240 degrees has no heading within 25 degrees on this graph. The native protocol supports it. The graph eligibility file gives both the full set and its reachable subset. Every novel graph goal admits a solution.

The first hit requires walking distance at most 1 m and heading error strictly below 25 degrees. A correct stop additionally requires a STOP decision at a qualifying pose. Starts lie at least 1 m away outside the qualifying region. The 500-action cap includes STOP. Starts and all random streams are tied to each job. In the primary controller each decision samples both latent vectors and one masked categorical action. The mean-latent diagnostic changes only the two latent draws to their means. The SF supplement keeps the sampled Actor's STOP gate. For moves it observes all four simulated successors, scoring the legal ones using the mean successor representation and the expected goal-weight vector. The procedure uses extra simulator access.

## Data organization and interpretation

- Each *.native.jobs.json includes the scored known controls, eight stratified held-out images and four swap pairs per room. Each swap pair has ten starts with both instructions, sharing random streams. Each *.expanded.jobs.json completes the native Actor census. Each *.cardinal.jobs.json covers its own four-heading protocol. Use (scene, experiment, goal, trial) as a primary key within each protocol and controller.
- Each test image is ranked by its maximum frozen ResNet-50 cosine to the scored same-room references. The split is at the middle of the ranked list. Room-specific thresholds transfer to new rooms of the same type. Similarity groups for the living room were recomputed after the panel change. Existing novel trials with identical photograph, start, seed and scoring protocol could be reused because these labels never enter the policy. Old endpoints were rescored against the final references. All final files are keyed to that panel.
- For radius r, a shared successful pose is possible only if some old reference lies within 2r and its orientation differs by at most 50 degrees. We use small numerical tolerances on this screen. Disjoint means that no such reference exists among the 19 scored destinations. Footprints can still fail to intersect after passing this screen. The archived geometry audit also tests finite anchor overlap directly.
- additional_checks.py produces the report's primary high-minus-low intervals. Each room contributes equally. Goals are resampled 4,000 times within room and similarity group, preserving the ten starts per photograph. Pooled results weight by trial count. Radius-specific disjoint sets are rebuilt separately in overlap_sensitivity.csv. The separate native.actor.census.json holds overlap strata fixed to the 1 m design and resamples within those strata. Its intervals therefore need not coincide. Paired image-swap intervals resample image pairs within rooms. The exploratory paired mean-control interval resamples the 19 destinations with all 50 starts retained per destination.
- first_decision.json records the separate first-step effect of state and goal noise. The optional first_decision.py verification needs the training code, the model and the downloadable feature cache. The coverage manifest hashes the archived inputs. The numerical results and separate source directory in GitHub are linked by the release tag v3.0.0.
