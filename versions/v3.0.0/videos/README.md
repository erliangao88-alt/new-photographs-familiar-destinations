# Successor-feature navigation in four AI2-THOR rooms

**One-frame VUSFA · frozen round 2,500 · 19 successful active stops.** Watch the camera on the left and the target photograph on the right. Each step shows the action just taken, the remaining walkable distance and the absolute heading error. The green STOP label marks a voluntary stop within 1 m of the reference pose and with less than 25° of heading error.

The gallery selects one successful run per destination. **Nine clips replay the quantitative audit. Ten show additional trials chosen for distance.** The extra trials never enter a success-rate calculation. For example, the [armchair demonstration](movies/05-armchair.mp4) succeeded with a new start and seed after the 50 registered trials produced no successful stop. All clips use the same frozen Actor with sampled observation and goal latents and sampled actions.

[CSV index](index.csv) · [Full metadata](clips.json) · [Verification results](verification.json) · [Extra trials](recorder/supplemental_attempts.jsonl)

## Watch by room

“Start” is the shortest walkable distance to the reference pose. “Walked” is the sum of actual translations. A successful run may travel less than the initial distance because the robot can stop inside the target region. IDs follow the training catalogue. Audit trial IDs are zero-based. Extra trial IDs identify separate sampling runs.

### Kitchen (FloorPlan1)

| ID | Video | Photo | Source | Start (m) | Walked (m) | STOP error (m / yaw) |
|---|---|---|---|---:|---:|---:|
| G00 | [Cabinet](movies/00-cabinet.mp4) | [Goal](reference/00-cabinet.png) | Audit 47 | 4.43 | 4.75 | 0.91 / 15 deg |
| G01 | [Front window](movies/01-front-window.mp4) | [Goal](reference/01-front-window.png) | Audit 39 | 4.05 | 3.75 | 0.71 / 0 deg |
| G02 | [Brown door](movies/02-brown-door.mp4) | [Goal](reference/02-brown-door.png) | Audit 48 | 4.02 | 4.50 | 0.88 / 15 deg |
| G03 | [Storage rack](movies/03-storage-rack.mp4) | [Goal](reference/03-storage-rack.png) | Audit 0 | 5.12 | 6.50 | 0.71 / 0 deg |
| G04 | [Stool](movies/04-stool.mp4) | [Goal](reference/04-stool.png) | Extra 20 | 3.72 | 4.25 | 0.66 / 15 deg |

### Living room (FloorPlan201)

| ID | Video | Photo | Source | Start (m) | Walked (m) | STOP error (m / yaw) |
|---|---|---|---|---:|---:|---:|
| G05 | [Armchair](movies/05-armchair.mp4) | [Goal](reference/05-armchair.png) | Extra 10019 | 3.82 | 3.00 | 0.98 / 0 deg |
| G06 | [Dining table](movies/06-dining-table.mp4) | [Goal](reference/06-dining-table.png) | Audit 5 | 3.42 | 3.50 | 0.92 / 15 deg |
| G07 | [Balcony doors](movies/07-balcony-doors.mp4) | [Goal](reference/07-balcony-doors.png) | Audit 40 | 4.60 | 6.25 | 0.77 / 0 deg |
| G09 | [Television](movies/09-television.mp4) | [Goal](reference/09-television.png) | Extra 11014 | 3.49 | 2.75 | 0.98 / 15 deg |

### Bedroom (FloorPlan301)

| ID | Video | Photo | Source | Start (m) | Walked (m) | STOP error (m / yaw) |
|---|---|---|---|---:|---:|---:|
| G10 | [Bed with laptop](movies/10-bed-with-laptop.mp4) | [Goal](reference/10-bed-with-laptop.png) | Extra 5 | 3.57 | 3.00 | 0.77 / 15 deg |
| G11 | [White door](movies/11-white-door.mp4) | [Goal](reference/11-white-door.png) | Extra 0 | 2.50 | 2.25 | 0.37 / 15 deg |
| G12 | [Writing desk](movies/12-writing-desk.mp4) | [Goal](reference/12-writing-desk.png) | Audit 4 | 2.89 | 3.75 | 0.85 / 15 deg |
| G13 | [Bedroom window](movies/13-bedroom-window.mp4) | [Goal](reference/13-bedroom-window.png) | Extra 10004 | 3.20 | 2.75 | 0.98 / 15 deg |
| G14 | [Tall dresser](movies/14-tall-dresser.mp4) | [Goal](reference/14-tall-dresser.png) | Extra 45 | 3.55 | 3.00 | 0.71 / 15 deg |

### Bathroom (FloorPlan401)

| ID | Video | Photo | Source | Start (m) | Walked (m) | STOP error (m / yaw) |
|---|---|---|---|---:|---:|---:|
| G15 | [Bathtub and curtain](movies/15-bathtub-and-curtain.mp4) | [Goal](reference/15-bathtub-and-curtain.png) | Audit 45 | 3.54 | 3.00 | 0.71 / 15 deg |
| G16 | [Metal rack](movies/16-metal-rack.mp4) | [Goal](reference/16-metal-rack.png) | Extra 3 | 3.69 | 3.25 | 0.70 / 15 deg |
| G17 | [Pedestal sink](movies/17-pedestal-sink.mp4) | [Goal](reference/17-pedestal-sink.png) | Extra 4 | 2.30 | 1.75 | 0.82 / 15 deg |
| G18 | [Bathroom window](movies/18-bathroom-window.mp4) | [Goal](reference/18-bathroom-window.png) | Extra 2 | 2.80 | 2.00 | 0.84 / 15 deg |
| G19 | [White wall shelves](movies/19-white-wall-shelves.mp4) | [Goal](reference/19-white-wall-shelves.png) | Audit 13 | 3.02 | 3.50 | 0.74 / 15 deg |

### How far could the robot start?

Fifteen starts are at least 3 m from the reference, including eleven at least 3.5 m away. Four destinations have no such start in the ordinary reset pool. Across every standard position and all 24 headings, the greatest possible distances are 2.500 m for the white door, 2.995 m for the writing desk, 2.305 m for the pedestal sink and 2.850 m for the bathroom window. Each selected start is within 0.11 m of that destination’s maximum.

The [fine collision survey](recorder/survey.json) also examines continuous room geometry. Some off-grid positions fall farther away. Every clip here starts on the standard reset grid to keep the physical setup consistent.

## What the videos preserve

- **Audit** clips follow the recorded actions in order. The native simulator rendered the views again, and the verifier compared every action, resulting pose and distance with the corresponding evaluation trace. `replay_cpu_draw_mismatches` counts optional CPU policy draws that differed from the recorded draw on this replay. The original action log determines the route.
- **Extra** clips come from independent, closed-loop episodes. Some starts were selected to face approximately along a direct route or in the opposite direction. The policy chose every subsequent action. [All 330 completed extra attempts](recorder/supplemental_attempts.jsonl) are retained, including failures. The verifier checks that no extra attempt duplicates an audited combination of room, goal, initial pose ID and seed.
- The source observation and target are 224 × 224 RGB images. The video doubles each tile for display and shows four decisions per second. The first and final frames hold for one second each. There is no interpolated camera motion. The encoder decodes both tiles on every frame and checks them against their source images. Its recorded worst frame-wise mean absolute pixel errors are below 4 on the 0–255 scale.
- The [trajectory records](tracking/) store the initial pose plus one pose per action in `[x, y, z, yaw]` order. Units are metres and degrees. Actions 0–4 denote forward, backward, left, right and STOP. An unobstructed translation is 0.25 m and a turn is 15°. The `node_ids` field includes runtime cache IDs for off-grid poses. Use pose coordinates to identify a location across runs.

## Check the release

From this extracted folder, Python 3.11+ with NumPy suffices for the basic checks. FFmpeg adds a complete video decode.

```sh
python verify.py
python verify.py --ffmpeg ffmpeg
```

With the training source and its environment available, the following command also recomputes walkable distances from the packaged collision fields and checks the nine audit traces. Set the evaluation path to the directory containing the four `FloorPlan*.native.actor.jsonl` files or their gzip equivalents.

```sh
python verify.py --ffmpeg ffmpeg --training /path/to/training --evaluation /path/to/native/results
```

Expect 19 successful active stops, 807 actions and 270 successful translations. The released [full verification log](verification.json) records a maximum absolute difference below 0.000001 m between the stored and recomputed walkable distances.

## Recording provenance

The [frozen identity](recorder/freeze.json) pins the one-frame model. The [recorder](recorder/) contains the scripts used on a Windows machine with AI2-THOR, its native player, the corresponding room assets, frozen visual weights and the evaluation code. To rerun collection, copy the scripts and `freeze.json` into a **fresh writable directory** and keep the published attempt log separate. Set `VUSFA_ROOT` to the training package, `VUSFA_EVAL` to the folder containing `grid_engine.py` and the native traces, and `VUSFA_CHECKPOINT` to the frozen model. Point `VUSFA_VISION_WEIGHTS` at the visual checkpoint if needed. Configure `VUSFA_RENDER_ADAPTER` and `VUSFA_RENDERER_NAME` for the local native player. For encoding, set `VUSFA_FFMPEG` and, where needed, `VUSFA_FONT` and `VUSFA_FONT_BOLD` to fonts supporting Chinese text.

These are the collection settings. Keep the registered evaluation data read-only and separate from all recording outputs.

```sh
python record.py --goals 10 11 12 13 14 15 16 17 18 19
python record.py --goals 5 --waves 10
python record.py --goals 0 1 2 3 4
python record.py --goals 6 7 --waves 0
python search.py --goals 5 9 13 --waves 6 --lanes 8
python search.py --goals 9 --waves 20 --lanes 8 --minimum 3 --offset 11000
python survey.py
python encode.py
```

The search stops after a qualifying wave. Different renderers and numerical backends can change fresh stochastic rollouts. Use the released action and pose arrays to check the exact selected routes.
