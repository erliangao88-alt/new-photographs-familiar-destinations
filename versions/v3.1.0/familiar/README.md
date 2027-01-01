# Native 15° turns in four familiar rooms

The 2,690 held-out destinations each have ten registered starts. Within a trial, both variants receive the same weights, goal, initial pose, collision mask rule and stream of random action quantiles. The sampled Actor draws the current observation and goal latents afresh at each decision. The mean Actor replaces both draws with their posterior means. Both sample legal actions. Neither controller receives goal coordinates. Each can take up to 500 actions. The 950 known-goal controls and the 320 photo-swap requests are separate panels.

## Recalculate

From this folder use Python 3.11+ with NumPy, retaining the sibling [v3.0.0 evaluation](../../v3.0.0/evaluation/).

~~~sh
python -B analyze.py --out recounted
~~~

The script checks the exact plans, start poses and random seeds, action bounds, STOP and time limits, thresholds at all three radii and final attribution to the 19 scored training references. It reads the measured walking distances in each trace. The archived sampled runs and the first 320 stratified novel mean-code trials come from v3.0.0. The four compressed files here add 26,580 new trials. No run is counted twice in the 26,900. All twenty training views remain outside the novel-goal universe.

- [Counts and matched differences](checks/summary.json) include estimates and 95% intervals in the order estimate, lower, upper. The effect of encoding is mean minus sampled in percentage points.
- [Per-trial outcomes](checks/paired_trials.csv) include the first decision, first hit (−1 if absent), end status and training-reference assignment. A timeout never counts as a STOP. The ended_outside indicator counts a visit only if the final position or orientation fails the criterion. The timeout_inside and arrived_before_500 fields distinguish timeouts inside the region and the strict action cutoff.
- [Counts per stratum](checks/cells.csv) include visits without correct stops, attributed to old destinations, other locations and timeouts. Correct stops are divided into dual and exclusive credit.
- [Cumulative outcomes](checks/budgets.csv) use the observed prefixes, with the denominator fixed at all starts in the subset.
- [Similarity contrasts](checks/contrasts.csv) give high minus low in each mode, and the paired change in that difference. The primary calculation averages rooms equally. A pooled version is provided. Each radius uses its own geometric partition. For radius r, disjoint means every scored reference is more than 2r away or differs by more than 50° in orientation, subject to numerical tolerance. Possible overlap does not guarantee a shared pose.

[Radius composition](checks/radius_composition.csv) distinguishes a fresh geometric partition from holding the original disjoint group fixed. Its last column scores old references using the original 1 m threshold throughout.

We resample whole goal clusters within each room and similarity group for each subset (4,000 draws), carrying the two modes together. Image swaps draw the four photo pairs in each room with replacement 10,000 times and retain both requests at all ten starts. All intervals are pointwise. A proximity check compares the most visually similar training reference with a different reference as close as possible in start-to-reference distance. Membership is nonexclusive. The two-photo swap offers a stronger test of the effect of the request.

## Landmark hubs (report §8.1)

Run `python -B hubs.py --out recounted` after the first command. The [vote counts](checks/landmark_edges.csv) include every request and reference pair in the same room. Each row is a candidate edge, including pairs with zero votes. A vote requires an explicit STOP uniquely credited to one old reference. Ten starts always remain in the denominator. The ambiguous count is per request and repeats across references. Do not sum it over references.

[In-degrees](checks/landmark_degrees.csv) count distinct requests reaching each threshold from six to ten votes. Use the mean-code leader at six votes in each room for all columns in Table 8. The four IDs are 2610, 2268, 1624 and 2124. They received 623 of the 873 edges at six votes and 380 of 509 at eight. With sampled codes five edges went to the bathroom sink (1673) and one to the bathroom window (2124). Each arm uses the same 1,497 disjoint photographs and 14,970 trial assignments.

## Rebuild walking distances

An optional audit runs with SciPy and Shapely 2 in addition to NumPy. Run `python -B geometry.py --out walking-check.json` in this directory. It uses the original collision fields and v3 distance solver to recalculate each pose-to-goal walking distance and terminal distances to all scored references. It checks every 1 m, 0.5 m and 0.25 m threshold against the archived trajectories.

## Regenerate the expanded mean-code runs

Follow the [simulator staging guide](../../v3.0.0/evaluation/SIMULATION.md) through its staging step, including the checkpoint, matching assets and feature arrays. In a new working directory point `$scripts` to this folder and `$scratch` to the staged evaluation folder. Use the original CUDA and Unity environment.

~~~powershell
python -B "$scripts/simulate.py" --data "$scratch" --out chunks --worker A
python -B "$scripts/package.py" --data "$scratch" --chunks chunks --output regenerated
python -B "$scripts/analyze.py" --data regenerated --baseline "$scripts/../../v3.0.0/evaluation" --out rescored
~~~

The engine calls the same v3.0.0 native evaluator in mean mode, with the expansion schedule instead of the known-only command-line default. Workers use distinct IDs and claim disjoint batches of up to 480 trials. The optional `--cache-dir` takes a new scratch path for the same asset revision. It memoizes native replies using room, operation, exact pose bytes and action and periodically checks cache hits against the renderer. No coordinates are rounded for this lookup. Numerical changes in a renderer, model backend or batch size can change a categorical draw. The archived trajectories define the recorded comparison.
