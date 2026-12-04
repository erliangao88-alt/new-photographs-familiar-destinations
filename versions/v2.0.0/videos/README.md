# Recorded native navigation

Each movie shows one selected successful run of the frozen round-1,959 Actor. The left camera tile follows the robot in the fixed-layout Unity room. The right tile is its target image. The recorder preserves one native observation per action, with brief holds on the first and last frames. These deliberately selected successes illustrate the behavior and should be read alongside the independent evaluation rates.

The starting distance in the table is the shortest walkable route from the initial pose to the target. Travel is the sum of realized horizontal translations. Blocked moves, turns and STOP contribute zero. STOP pose gives world x, z in metres and heading in degrees. The residual reports walkable distance and absolute heading error relative to the target at the final STOP.

| Room | Target and movie | Start distance (m) | Travel (m) | Actions | STOP pose (x, z, yaw) | Residual (m, deg) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| FloorPlan1 | [Cabinet](movies/00-cabinet.mp4) | 3.521 | 3.000 | 29 | 1.241, -0.851, 180° | 0.985, 0° |
| FloorPlan1 | [Front window](movies/01-front-window.mp4) | 3.574 | 4.250 | 40 | 0.587, -1.182, 255° | 0.839, 15° |
| FloorPlan1 | [Refrigerator](movies/02-refrigerator.mp4) | 3.544 | 3.000 | 27 | -0.027, 1.264, 285° | 0.678, 15° |
| FloorPlan1 | [Storage rack](movies/03-storage-rack.mp4) | 3.555 | 2.750 | 28 | 1.662, -0.601, 180° | 0.904, 0° |
| FloorPlan1 | [Stool](movies/04-stool.mp4) | 3.601 | 3.000 | 35 | 1.334, 0.244, 255° | 0.749, 15° |
| FloorPlan201 | [Armchair](movies/05-armchair.mp4) | 4.757 | 4.000 | 28 | -4.121, 3.983, 15° | 0.776, 15° |
| FloorPlan201 | [Dining table](movies/06-dining-table.mp4) | 4.294 | 4.250 | 36 | -4.017, 1.612, 180° | 0.927, 0° |
| FloorPlan201 | [Dark sofa](movies/08-dark-sofa.mp4) | 5.087 | 5.000 | 47 | -3.516, 4.395, 165° | 0.796, 15° |
| FloorPlan201 | [Television](movies/09-television.mp4) | 3.865 | 3.250 | 26 | -3.500, 5.065, 15° | 0.867, 15° |
| FloorPlan301 | [Bed with laptop](movies/10-bed-with-laptop.mp4) | 3.571 | 2.750 | 30 | 1.238, 0.555, 225° | 0.981, 15° |
| FloorPlan301 | [Writing desk](movies/12-writing-desk.mp4) | 3.209 | 3.250 | 32 | 1.145, -0.343, 180° | 0.947, 0° |
| FloorPlan301 | [Bedroom window](movies/13-bedroom-window.mp4) | 3.202 | 2.500 | 18 | 1.055, -0.281, 195° | 0.834, 15° |
| FloorPlan301 | [Tall dresser](movies/14-tall-dresser.mp4) | 3.553 | 2.750 | 18 | 0.438, 0.090, 255° | 0.948, 15° |
| FloorPlan401 | [Bathtub and curtain](movies/15-bathtub-and-curtain.mp4) | 3.536 | 3.000 | 31 | -1.556, 0.977, 75° | 0.729, 15° |
| FloorPlan401 | [Metal rack](movies/16-metal-rack.mp4) | 3.717 | 3.750 | 33 | -2.299, 1.028, 255° | 0.804, 15° |
| FloorPlan401 | [Toilet](movies/18-toilet.mp4) | 3.010 | 2.250 | 15 | -1.185, 2.022, 75° | 0.848, 15° |
| FloorPlan401 | [White wall shelves](movies/19-white-wall-shelves.mp4) | 3.132 | 2.500 | 19 | -2.294, 2.446, 345° | 0.718, 15° |

Sixteen clips start in the standard reset pool. The bedroom desk clip starts at a continuous pose checked by the native simulator. Across the 19 evaluated training images, two additional demonstration requests encountered the following 3 m qualification limits.

* For one bedroom image, the farthest standard reset pose was 2.500 m away. The farthest 25 mm survey center was 2.712 m away and the mapped polygon's geodesic upper bound was 2.729 m.
* For one bathroom image, the farthest standard reset pose and survey center were 2.305 m and 2.989 m away. Tested boundary poses could exceed 3 m. The native Player tried a 0.25 m forward move at all 24 headings in each of 44 position checks. This yields 1,056 blocked attempts with exactly zero displacement at 43 distinct coordinates, one checked twice. This observation covers those positions and headings.

## Verify the evidence

Run **python verify.py** with Python and NumPy. Each MP4 and compact track is checked against its SHA-256. The verifier checks the distance/heading thresholds, 0.25 m translation lengths and direction, 15° turns, cumulative travel, terminal STOP and recorded boundary outcomes.

Run **python verify.py --ffmpeg ffmpeg --training ../training** to additionally decode every MP4 and recompute all walking distances with the study's original collision-field code. Adjust the training directory to its installed location and install its NumPy, SciPy and Shapely dependencies. FFmpeg must include H.264 decoding. The full verification on the study machine is saved in [verification.json](verification.json).

[clips.json](clips.json) contains file hashes, start, target and STOP poses, seeds, action counts, original route hashes and decoded camera checks. The compact NPZ files hold x,y,z,yaw, action IDs, native node IDs, frame-aligned walkable distance, heading error and target pose. Actions 0–4 represent forward, backward, left, right and STOP. Target PNGs preserve each original 224 × 224 visual reference. All scene coordinates are local to the named room.

## Recorder source

The [recorder](recorder) directory archives the frozen CPU Actor sampler, renderer bridge, movie encoder, validation and source geometry probes. Its original SHA-256 values identify the source versions; the archive exposes environment variables for machine-specific paths and rendering hardware. Existing movies and tracks require no simulator. To replay the capture software in an authorized installation, use the training setup, supply VUSFA_ROOT, VUSFA_THOR_ROOT, VUSFA_MODEL and VUSFA_VISION_WEIGHTS, and make an isolated writable copy of the recorder directory. Its default hardware check expects D3D11 adapter 1 with an 890M renderer; VUSFA_RENDER_ADAPTER and VUSFA_RENDERER_NAME can select another installed adapter. The initial recording used this hardware check. The native environment and published policy must match their recorded hashes.

The original recorder creates local RGB-bearing route archives on execution. Its standard entry point is record.py. Setting VUSFA_CONTINUOUS_STARTS=1 activates the explicit native start qualification. The archived export_videos.py consumes those full-frame archives and writes H.264 movies to its local encoded directory or VUSFA_MOVIE_OUTPUT. It uses Pillow and FFmpeg with libx264, plus an installed Chinese-capable font. VUSFA_FFMPEG and VUSFA_FONT override the executable and font. The encoded movies, compact telemetry and references shipped here suffice for verification; the large per-step uncompressed-RGB sequences are external to this bundle.
