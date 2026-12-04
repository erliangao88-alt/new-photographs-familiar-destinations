# Familiar-room result reproduction

This archive contains frozen round-1,959 rollouts in FloorPlan1, FloorPlan201, FloorPlan301 and FloorPlan401. The policy trained on 20 goal images. Its frozen evaluation uses 19 training-reference images and 2,690 held-out cardinal goal images. The Actor receives a repeated RGB goal image and the four most recent RGB observations. Each episode has separate, seeded streams for state latent noise, goal latent noise and the categorical action draw.

Run these commands after extracting the archive. The verifier requires Python and NumPy.

```sh
python reproduce_familiar.py --protocol native --method actor --expanded-goals-per-room -1
python reproduce_familiar.py --protocol native --method sf
python reproduce_familiar.py --protocol cardinal --method actor
python reproduce_familiar.py --protocol cardinal --method sf
```

The native Actor census covers ten registered starts for every held-out goal and fifty for each of the 19 training references. There are also 160 paired starts, each evaluated with two disjoint goal images from the same similarity group. The SF supplement repeats all 320 original stratified native Actor trials and all 320 swap arms with identical starts and random seeds. The cardinal census uses starts drawn from its four-heading graph. Its SF supplement reuses those Actor starts. Each protocol caps an episode at 500 decisions.

The native Player translates 0.25 m along the current heading and turns 15°. Off-grid moves use native collision tests and their returned camera frames. A collision temporarily masks the failed action until another move succeeds. The cardinal protocol uses the measured four-heading native RGB and transition tables, with 90° turns and shortest walking distance on the cardinal grid. One tested bedroom training reference faces 240°, which lies 30° from the nearest cardinal heading. Its STOP zone is empty on the four-heading graph. The native 15° protocol supports this reference. All held-out goal images have cardinal headings and an eligible graph STOP state. The native protocol uses its calibrated walkable-domain geodesic. A visit requires walking distance at most the stated radius and absolute heading error below 25°. A correct STOP also requires the policy to choose STOP there. The verifier reconstructs cardinal state transitions and checks all recorded native poses, distances and decisions for scoring consistency. Reproducing the simulator itself additionally requires the same native Player, assets, collision fields and model files.

The gallery ranks maximum frozen ResNet-50 cosine to the evaluated same-room training references. Each room's held-out median determines the high and low groups. The main disjoint subset excludes images for which an old goal and the held-out goal might share a successful pose. Their centers must be at most 2 m apart in walking distance and their headings at most 50° apart for overlap to be possible under the 1 m scoring rule. The audit also checks shared qualifying poses directly on the native anchor catalog and on the cardinal graph. Small numerical tolerances are used for the necessary center/heading distances.

The project reports room-equal high-minus-low contrasts. For the original native stratified sample, estimates use the known gallery counts in the room, similarity and overlap cells as prevalence weights. Confidence intervals resample goals within the four observed rooms. The full census also reports variation under this resampling of goals. Paired-image contrasts resample target pairs. These intervals describe these four fixed scenes.

Files ending in `native.jobs.json` register the 19-reference evaluation, the original held-out stratified sample and the matched swaps. The additional `expanded.jobs.json` files register every remaining held-out target in a fixed, outcome-independent order. The corresponding `expanded.actor.jsonl` records complete the native census. A trial key consists of scene, experiment, goal, and trial index. For swaps the goal pair, common start, seed and alternate goal are recorded explicitly. All archived orientations and cameras use the scene's original 24-heading anchor numbering.

`native.actor.census.json` contains the native held-out estimates. `native_census.actor.summary.json` also contains the known-goal baseline and swap counts. The `pass_through` fields distinguish a wrong stop at any old reference, a wrong stop outside the old zones and a timeout. A stop in multiple old zones counts as a single episode in these classes. Membership of the most visually similar old endpoint is a separate overlapping indicator. The accessibility-matched reference is the other training reference whose start-to-goal walking distance is closest to that of the visually nearest target. Swapping goal images while keeping a start and seed fixed provides a second check on whether attraction follows the specific photo.

`familiar_coverage_manifest.json` lists the archive members' SHA-256 hashes and the exact per-scene coverage. `final_portable_qa.json` contains the four corresponding verifier outputs.


