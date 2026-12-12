# Assignment 2: Traffic intersection analytics

CPU-only analysis of a recorded, fixed-camera four-way intersection. The program
detects and tracks vehicles, counts completed entry-to-exit journeys, builds a
4 × 4 movement matrix, and estimates visible queues and waiting times for each
arm. It saves an annotated video and JSON results and prints a summary.

This project is independent of Assignment 1. It uses pretrained weights without
training. Speed estimation is optional in the assignment and is not implemented.

## Project structure and responsibilities

| File or folder | Responsibility |
|---|---|
| `analyze_traffic.py` | CLI, input checks, YOLO inference, processing loop, output files and terminal summary |
| `settings.py` | Read the project-local `.env`, resolve paths and apply typed runtime overrides |
| `intersection.json` | Shared camera geometry, tracker defaults and recording-specific review metadata |
| `tracking.py` | ByteTrack proposals, canonical ID association/recovery and supported truck-part grouping |
| `traffic.py` | Vehicle histories, directed entry/exit events, completed counts, matrix and legacy stop state |
| `measurements.py` | Separate queue/wait measurements; reads journeys without changing tracking or counting state |
| `video.py` | Timestamp decoding, analysis/render clocks, picture-change checks, annotations and encoding |
| `data/videos/` | Input recordings |
| `tests/` | Synthetic regressions, selected real-frame checks and clip-specific review labels |
| `outputs/` | Generated results; created when processing starts |

## Dependencies and installation

Use Python 3.12 on Linux. The code uses POSIX directory locking through
`fcntl`; native Windows execution is not supported by this implementation.
Open a terminal in `vinfotech_cv_submission/`, the folder containing both
assignment directories. Linux commands below start there; the Windows section
first explains how to copy the extracted submission into WSL.

```bash
python3.12 -m venv assigment_2/.venv
assigment_2/.venv/bin/python -m pip install -r assigment_2/requirements.txt
assigment_2/.venv/bin/python -m pip check
cp -n assigment_2/.env.example assigment_2/.env
```

The copy command preserves an existing local `.env`. Edit that file to select
your input and output paths. An existing configured environment does not need to
be recreated. If Ubuntu cannot create a venv because `ensurepip` is missing,
install its Python 3.12 venv support first.

`requirements.txt` pins NumPy, OpenCV, CPU PyTorch/torchvision, Ultralytics,
`lap` and `python-dotenv`. OpenCV handles video and geometry; YOLO detects
vehicles; ByteTrack proposes tracks; `lap` solves the custom one-to-one
association; NumPy handles measurements; dotenv reads local settings.

The pretrained `yolo11n.pt` is loaded from the project directory. Ultralytics
downloads it if absent, so the first uncached run needs internet access.
No API credentials are required. Recreate the virtual environment on another
computer instead of shipping the local `.venv`.

### Windows PowerShell — WSL 2

On Windows, run this project inside WSL 2 with Ubuntu 24.04 LTS (x86-64).
This supplies the Linux `fcntl` module and Python 3.12 environment required by
the unchanged code. See the official [WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install)
and [Ubuntu WSL instructions](https://ubuntu.com/wsl/docs/stable/howto/install-ubuntu-wsl2/).

First extract the submission ZIP on Windows. If Ubuntu 24.04 is not already
installed, open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart Windows if requested and complete Ubuntu's first-launch user setup.
Then open PowerShell and launch Ubuntu:

```powershell
wsl -d Ubuntu-24.04
```

Run the remaining commands **inside the Ubuntu terminal**. Replace the quoted
Windows-folder example with your extracted submission's actual WSL path.
The example maps `C:\Users\YOUR_WINDOWS_USER\Downloads\vinfotech_cv_submission`
to `/mnt/c/Users/YOUR_WINDOWS_USER/Downloads/vinfotech_cv_submission`.
Use a fresh destination under your Linux home directory:

```bash
sudo apt update
sudo apt install -y python3.12-venv libgl1 libglib2.0-0t64
mkdir -p "$HOME/projects"
cp -a "/mnt/c/Users/YOUR_WINDOWS_USER/Downloads/vinfotech_cv_submission" "$HOME/projects/"
cd "$HOME/projects/vinfotech_cv_submission"
python3.12 -m venv assigment_2/.venv
assigment_2/.venv/bin/python -m pip install -r assigment_2/requirements.txt
assigment_2/.venv/bin/python -m pip check
cp -n assigment_2/.env.example assigment_2/.env
```

Edit `.env` using Linux-format paths, then run the supplied full video. This
example uses a separate output directory to preserve the submitted results:

```bash
assigment_2/.venv/bin/python -B assigment_2/analyze_traffic.py \
  --video "assigment_2/data/videos/screencast-from-2026-12-10-20-26-27.mp4" \
  --config assigment_2/intersection.json \
  --output assigment_2/outputs/windows_full
```

For a shorter run, use:

```bash
assigment_2/.venv/bin/python -B assigment_2/analyze_traffic.py \
  --video "assigment_2/data/videos/screencast-from-2026-12-10-20-26-27_short.mp4" \
  --config assigment_2/intersection.json \
  --output assigment_2/outputs/windows_short
```

Run the tests and locate the full-run outputs from the same Ubuntu terminal:

```bash
PYTHONDONTWRITEBYTECODE=1 assigment_2/.venv/bin/python -B -m unittest discover -s assigment_2/tests -v
ls -lh assigment_2/outputs/windows_full/annotated.mp4 assigment_2/outputs/windows_full/results.json
```

The commands and project paths have been reviewed against the Linux CLI.
Windows/WSL execution has not been tested in this workspace. Native Windows
`Scripts\python.exe` execution remains unsupported by this implementation.

## Environment configuration

The application automatically reads `assigment_2/.env`, independently of the
shell's working directory. `.env.example` lists every supported application
environment setting. It selects the supplied full video and a separate
`outputs/daylight_submission` destination.

Configuration precedence:

1. Values in the selected intersection JSON.
2. Values in the project `.env`.
3. Exported shell variables.
4. Explicit `--video`, `--config` and `--output` arguments for those paths.

The selected JSON still supplies geometry and any runtime values not overridden
by the environment. Paths in `.env` are relative to `assigment_2/`; CLI paths
are relative to the shell's current directory. Absolute paths also work. Quote
values containing spaces. Environment values are read without variable expansion.

| Setting | Example value | Meaning |
|---|---|---|
| `TRAFFIC_VIDEO` | `data/videos/screencast-from-2026-12-10-20-26-27.mp4` | Input recording |
| `TRAFFIC_CONFIG` | `intersection.json` | Camera configuration |
| `TRAFFIC_OUTPUT` | `outputs/daylight_submission` | Output directory |
| `TRAFFIC_MODEL` | `yolo11n.pt` | Pretrained detector weights |
| `TRAFFIC_ANALYSIS_FPS` | `15` | Maximum analysis sampling rate |
| `TRAFFIC_OUTPUT_FPS` | `30` | Annotated playback rate |
| `TRAFFIC_IMAGE_SIZE` | `960` | YOLO inference image size |
| `TRAFFIC_CONFIDENCE` / `TRAFFIC_IOU` | `0.1` / `0.5` | Detector score and overlap thresholds |
| `TRAFFIC_TORCH_THREADS` | `4` | CPU thread limit; the existing local file uses 8 |
| `TRAFFIC_OUTPUT_WIDTH` | `1280` | Maximum rendered width; does not resize inference input |
| `TRAFFIC_VEHICLE_CLASSES` | `[1,2,3,5,7]` | COCO bicycle, car, motorcycle, bus and truck IDs |

The remaining `TRAFFIC_*` and `TRAFFIC_TRACKER_*` values in the example
configure motion windows, stationary motion, confirmation times, recovery gaps
and ByteTrack thresholds. Booleans and lists use JSON syntax. Detector confidence
must be no higher than ByteTrack's low-confidence threshold. No environment
setting automatically creates or recalibrates intersection geometry.

The example uses 15 analysis FPS to reduce CPU inference work relative to the
30 FPS source while retaining frequent tracking observations. This is an
engineering compromise, not a measured accuracy guarantee or an optimal-FPS claim.
Rendering at 30 FPS preserves the source playback cadence; boxes hold their last
observed positions between measurements. Both rates are capped by source FPS.
Duplicate-picture suppression can reduce actual detector calls below the nominal
analysis rate. Raising analysis FPS generally increases CPU work; raising output
FPS does not add detections or repair a choppy source.

## Input video and intersection configuration

The supplied full MP4 is
`data/videos/screencast-from-2026-12-10-20-26-27.mp4`: 1920 × 1080,
30 FPS, 20,950 frames and approximately 698.33 seconds (11 minutes 38 seconds).
The short MP4 is 99.733 seconds and is a development input, not the final
10–15 minute submission window.

`intersection.json` contains normalized coordinates in [0, 1] for the junction,
each arm's road and queue polygons, entry/exit gates and stop lines. North is the
upper-left road, South the lower-right, East the right and West the left,
following the assignment's image-based direction convention.

Reuse this one configuration for the same uncropped camera view. A different
camera angle, crop, pan or zoom requires reviewing its geometry. Resolution
scaling alone is handled by normalized coordinates.

The `recordings` map stores human-reviewed metadata by input filename, sharing
the same geometry. The full filename has daylight confirmation and cycle
boundaries at 10, 92, 172 and 252 seconds. The recorded review notes red at
9/91/171/251 seconds and green at 10/92/172/252 seconds, supporting three cycles
with one-second onset sampling uncertainty. This is human review, not automatic
signal recognition. A new filename does not inherit daylight/cycle confirmation;
review its footage before adding metadata. Explicit filename-bound custom
configurations reject mismatched filenames.

## Complete processing flow

1. Parse the three CLI path options, load environment/configuration, validate
   paths and geometry, and open the video with its presentation timestamps.
2. Decode sequentially. Separate clocks schedule analysis and rendering.
   Repeated or near-identical sampled pictures are not treated as fresh motion
   evidence; elapsed time still advances.
3. Run pretrained YOLO11n on the CPU, retain configured vehicle classes, suppress
   near-duplicate boxes and discard detections outside the configured road.
4. Feed detections to ByteTrack. The custom layer uses predicted motion, overlap,
   colour history, journey progress and ambiguity checks to assign canonical IDs
   before analytics. Supported cab/body fragments may be grouped as one vehicle.
5. Store each canonical vehicle's observations. Directed gate crossings and
   progress checks confirm entry and exit. Once a journey completes, increment
   its origin count and its matrix cell exactly once.
6. Independently measure near-stationary queue intervals and stop-to-stop-line
   waits using the same observations and journey eligibility. Keep uncertain
   histories separate from valid numeric wait samples.
7. Render current source pictures with boxes, canonical IDs, arm/queue zones,
   stop lines, running origin totals and observation timestamps. A bounded
   encoder worker writes the annotated video.
8. Finalize measurements and encoding, save JSON and print the summary.
   Successful completion replaces each final output file from its temporary file.

## Run commands

Show the actual supported CLI options:

```bash
assigment_2/.venv/bin/python -B assigment_2/analyze_traffic.py --help
```

Process the supplied full recording, explicitly selecting its input, shared
camera configuration and output directory:

```bash
assigment_2/.venv/bin/python -B assigment_2/analyze_traffic.py \
  --video "assigment_2/data/videos/screencast-from-2026-12-10-20-26-27.mp4" \
  --config assigment_2/intersection.json \
  --output assigment_2/outputs/daylight_submission
```

Alternatively, run without path options after configuring `.env`:

```bash
assigment_2/.venv/bin/python -B assigment_2/analyze_traffic.py
```

The existing local `.env` currently selects the short clip and
`outputs/short_repaired`; copying with `cp -n` preserves those choices.
The explicit full-video command overrides those paths. Choose a fresh output
directory if you need to preserve an earlier run: reusing one replaces its
`annotated.mp4` and `results.json`. A lock prevents concurrent writes to the
same directory. Exit 0 means processing completed, not that accuracy was verified.
Handled input/output errors return 1; invalid CLI usage returns argparse's code 2.

## Generated outputs and metrics

The explicit full-video command writes:

```text
assigment_2/outputs/daylight_submission/
├── annotated.mp4
└── results.json
```

The annotated video includes vehicle boxes, canonical IDs, arm zones, queue
zones, stop lines, observation times and cumulative completed counts by origin.
The terminal prints the same origin counts, turning matrix, independent
queue/wait table, processing time and recording qualification. No CSV or console
log is saved automatically; JSON satisfies the assignment's CSV-or-JSON requirement.
An interrupted run can leave `annotated.partial.mp4`.

After a successful run, locate the required files with:

```bash
ls -lh assigment_2/outputs/daylight_submission/annotated.mp4
ls -lh assigment_2/outputs/daylight_submission/results.json
```

| JSON field | Interpretation |
|---|---|
| `arm_order` | Matrix order: North, South, East, West |
| `entry_counts` | Completed journeys grouped by the arm they entered from; incremented after confirmed exit |
| `turning_matrix` | Rows are entry arms, columns exit arms; diagonal cells can represent supported U-turns |
| `counted_vehicles` | Sum of completed origin counts and matrix cells |
| `queue_wait_measurements.arms` | Current queue maxima, average/maximum wait in seconds, sample counts and uncertainty summaries |
| `queue_wait_measurements.tracks` | Supported stopped/UNKNOWN intervals, measurement eligibility, stop/crossing brackets and wait exclusions |
| `tracks` | Canonical IDs, boxes/timestamps, journey events and legacy stop/wait diagnostics |
| `arms` | Legacy queue/wait statistics; **not** the independent table printed in the terminal |
| `excluded_tracks_by_reason` | Excluded/incomplete tracking histories, not a count of distinct physical vehicles |
| `video`, `output_frames` | Decoded-source metadata and number of encoded frames |
| `analysis_fps`, `output_fps`, `inference_frames` | Requested/capped sampling rates and actual detector calls |
| `processing_seconds`, `stage_seconds` | Wall-clock processing time and stage timings; not accuracy measurements |
| `recovered_id_fragments`, `grouped_vehicle_parts` | Association/grouping events; not ground-truth correctness scores |
| `configuration`, `recording_qualification` | Effective settings and recording-duration/daylight/cycle checks |

Use `queue_wait_measurements.arms` for the reported queue/wait results. An
unavailable wait is JSON `null`, not zero. `visible_candidate_maximum` is a
diagnostic that can include unresolved fragments; it is not the submitted queue
maximum. Nominal analysis FPS is not processing throughput. Throughput can be
computed as decoded frames / processing seconds; processing seconds / video
duration is the real-time factor, with values above 1 meaning slower than playback.

## Latest full-video run

The supplied 698.333-second daylight recording has completed processing. Its
existing final files are:

- `assigment_2/outputs/daylight_submission/annotated.mp4`
- `assigment_2/outputs/daylight_submission/results.json`

The JSON reports 20,950 decoded and encoded frames, 15 FPS analysis, 30 FPS output,
10,214 detector calls and 1,352.922 seconds processing wall time with eight CPU
threads. That is approximately 15.49 decoded frames/second and 1.94 times the
video duration. These are this run's measurements, not an isolated benchmark.
The final MP4 metadata matches the full recording duration and frame count.
No saved console log or original process exit status is available.

There are 261 completed journey records. The matrix, origin counts and counted
track records agree arithmetically. Rows and columns are North, South, East, West:

| Entry / exit | North | South | East | West |
|---|---|---|---|---|
| North | 0 | 74 | 3 | 5 |
| South | 48 | 0 | 25 | 9 |
| East | 6 | 41 | 0 | 23 |
| West | 5 | 7 | 15 | 0 |

The final terminal-facing values come from **`queue_wait_measurements.arms`**:

| Arm | Entry count | Maximum queue | Average wait (s) | Maximum wait (s) | Valid wait samples |
|---|---|---|---|---|---|
| North | 82 | 6 | 19.674 | 33.271 | 8 |
| South | 82 | 2 | 22.362 | 36.752 | 8 |
| East | 70 | 5 | 32.984 | 60.534 | 18 |
| West | 27 | 1 | 48.712 | 62.186 | 5 |

These queue/wait values are estimates from supported observations. Queues are
visible lower bounds; censored, uncertain and unresolved histories reduce wait
coverage. The separate top-level `arms` values are legacy diagnostics, use
different stop rules and are not the final queue/wait table above.
Physical detection, identity, turning, queue and waiting-time accuracy has not
been independently validated across this full clip. Arithmetic agreement and
recording qualification do not establish that accuracy.

## Assumptions and known limitations

- **Counting scope:** require an observed inward entry and confirmed outward
  exit. Parked/non-through histories do not count. Boundary-incomplete or lost
  journeys are excluded, so actual entering traffic can be undercounted.
- **Identity:** displayed IDs are custom canonical IDs, not native ByteTrack
  IDs or guaranteed physical identities. Occlusion, nearby similar vehicles,
  turns and cab/body splits can fragment or mix tracks. Grouping assumes one
  attached truck/trailer is one vehicle and may miss or incorrectly merge parts.
- **Position:** box bottom-centres approximate road contact. Perspective,
  clipped boxes, shadows and changing vehicle extent can shift crossing times.
  Entry requires progress beyond a 0.25-height uncertainty band or a supported
  corner exit; this can delay confirmation while retaining the candidate time.
- **Stopped rule:** independent measurements need at least three observations
  over a motion window (example: one second), with motion at most 0.08 box
  heights/second. This is an image-space rule, not calibrated physical speed.
  Hysteresis tolerates jitter; very slow motion can resemble a stop.
- **Queue membership:** creeping can retain the first-stop history while
  supported moving intervals leave the stopped count. An established member has
  a 0.2-height queue-zone margin; departure also checks sustained forward motion.
  Positions more than 0.25 heights inside the junction are outside approach queues.
- **Queue scope:** maxima use overlapping supported stopped intervals of valid
  histories with observed junction entry and sufficient progress or completion.
  Exit loss need not erase their queue evidence. Off-camera and unresolved
  vehicles make these visible lower bounds.
- **Wait definition:** first confirmed queue stop to stop-line crossing,
  including creeping. Averages include only queued vehicles with valid complete
  waits and eligible journeys; vehicles that never stopped are not samples.
- **Unknown history:** already queued starts, uncertain crossings and incomplete
  observations remain unavailable. Gaps longer than the motion window interrupt
  queue evidence. A confidently recovered upstream identity can retain elapsed
  wait endpoints, but crossing gaps or extent discontinuities can invalidate a wait.
- **Crossing uncertainty:** stop-line confirmation uses a 0.2-height contact band
  and bounded endpoint tolerance on the same approach. Timing brackets wider than
  the motion window are excluded from numeric waits. The three-second setting
  preserves legacy stop state and limits stop-line candidate age; it is not the
  independent measurement layer's minimum stop duration.
- **Legacy compatibility:** original `Track` stop fields remain because tracking
  reads them. The separate measurement layer does not replace or mutate them.
- **Capture and performance:** fixed framing and visible queues are required.
  A higher encoded FPS cannot restore missing source pictures or detections.
  Processing is offline CPU work; runtime depends on hardware and scene density.

With more time, collect independent source-matched labels across full cycles,
measure detection/identity/counting errors, improve remaining occlusion and
truck-part cases, and calibrate road-contact/stop-line geometry and motion
thresholds across camera views. Validate all-arm queue peaks and wait brackets
before claiming numerical accuracy.

## Tests and validation status

Run the existing automated tests without bytecode writes:

```bash
PYTHONDONTWRITEBYTECODE=1 assigment_2/.venv/bin/python -B -m unittest discover -s assigment_2/tests -v
```

Tests cover synthetic trajectories, entry/exit pairs, identity-recovery safeguards,
duplicate handling, queues/waits, timestamps, environment precedence, shared
configuration and selected real frames from the short MP4. Four saved-video
regressions require two current production-format JSON reports:

- `tests/fixtures/saved_video/after_short/results.json`: the existing 99.733-second
  short MP4, for the tow/North-car and 33 reviewed journey checks.
- `tests/fixtures/saved_video/after_prefix/results.json`: a lossless first-80-second
  cut of the full recording, for three-vehicle ownership/history and Jeep/stationary
  car checks. Its input basename is `daylight_prefix_80s.mp4`.

Each report contains the real `video.path`, canonical `tracks` with timestamped
boxes, counted/entry/exit events, stop/wait histories and the 4×4 `turning_matrix`.
The tests retain their original assertions. Bundled reports must match their
manifest's JSON and six application-source hashes; this preserves stale-evidence
protection across Git checkouts that reset timestamps. Older external reports
without a manifest retain their existing modification-time checks. A full report
cannot be substituted for a prefix: later events change completion and histories.
`TRAFFIC_REGRESSION_ROOT` can select another fixture root for these four tests.

If the supplied fixture folder is absent, restore it using the unchanged
application and the existing final output files (required for protection hashes):

```bash
assigment_2/.venv/bin/python -B assigment_2/tests/restore_saved_video_fixtures.py
```

This optional restoration command requires FFmpeg with libx264. It processes only
the 99.733-second short clip and an 80-second prefix, never the complete long clip.
It verifies every decoded prefix frame against the source, writes provenance and
run logs beside the test fixtures, and keeps short/prefix annotated runs under a
new `outputs/saved_video_regressions_*` directory. Existing fixture directories
are rejected; use `--output tests/fixtures/saved_video_new` for a later rebuild
and select that directory with `TRAFFIC_REGRESSION_ROOT` when running tests.
The final daylight MP4 and JSON are hash-checked and never regenerated.
The generated lossless prefix is a large, rebuildable local test input and is
Git-ignored. Keep the saved JSON reports, labels and provenance manifest with the
tests; the unit regressions read those reports rather than decoding the prefix.
For a later rebuild, use a new directory and select it explicitly:

```bash
assigment_2/.venv/bin/python -B assigment_2/tests/restore_saved_video_fixtures.py \
  --output tests/fixtures/saved_video_new
TRAFFIC_REGRESSION_ROOT="$PWD/assigment_2/tests/fixtures/saved_video_new" \
  PYTHONDONTWRITEBYTECODE=1 assigment_2/.venv/bin/python -B -m unittest discover -s assigment_2/tests -v
```

The restoration ran the complete suite: **182 passed, 0 failed, 0 errors and
0 skipped**. All 179 original tests remain, including the four restored real-video
checks; three added tests verify evidence hashes and checkout-timestamp handling.
Original expected labels and assertions are unchanged. Evidence is in
`tests/fixtures/saved_video/tests.log`, `test_results.json` and `manifest.json`.
Dependency checks previously passed; a fresh installation on another computer
was not performed. Passing these development checks does not establish whole-video
accuracy.

The fresh short run has 33 completed records and passes all 33 reviewed journey
checks plus the selected tow/North-car check. The fresh prefix has 25 completed
records; selected checks confirm three separate van/SUV/truck histories, the
West-to-North Jeep and the stationary car remaining unentered before 80 seconds.
These labels are partial development inventories. They do not validate every
physical vehicle, detection, queue or wait in either clip. Later confirmations
can backdate an event in a full report, which is another reason not to truncate
that report and present it as an independently processed prefix.

Clip-specific JSON labels in `tests/` are visually reviewed, model-assisted
development cases. They must not be applied to unrelated recordings. Earlier
reviews reported tow-part ID fragmentation and incomplete queue/wait coverage.
The current full-video outputs are documented above. Historical report paths and
timings are not treated as current evidence. Full-video accuracy and any percentage
target remain unverified. The full recording is not rerun for fixture restoration
or this documentation update. Observed regression failures must be reported;
expected labels and algorithm thresholds are not changed to make them pass.

## Submission checklist

Submit the recorded 10–15 minute daylight clip, its current annotated video,
results JSON and this code/README with assumptions and the approach below.
The selected clip must cover at least three human-verified full signal cycles.
Include both assignments in one Git repository and a ZIP of the same code.
The self-contained ZIP includes the required videos, final JSON and YOLO11n
weights. Required outputs are not Git-ignored; the three delivery MP4s use Git LFS.
Duplicate short/prefix run outputs and the rebuildable prefix input remain local
and are omitted from delivery; the saved JSON fixtures, labels, manifests and test
logs are included. Exclude local environments, caches and `.env`; include
`.env.example` and pinned requirements. See `../SUBMISSION.md` for packaging and
Git LFS instructions. Large-asset links are unnecessary for the ZIP.

## Approach (under 200 words)

Pretrained YOLO11n detects vehicles on a CPU. ByteTrack proposes tracks, and a
custom association layer uses motion, overlap and colour history to reconnect
fragments before analytics. Journey-progress and ambiguity checks reduce identity
handover; supported truck parts can form one vehicle.

Directed entry and exit gates establish each journey. Confirmed exits increment
the origin count and one cell of a four-by-four movement matrix. Parked and
incomplete journeys are excluded.

A separate measurement layer finds near-stationary intervals in approach zones.
Queue maxima use overlapping supported stopped intervals of eligible vehicles.
Waiting runs from first confirmed stop to stop-line crossing, including creeping.
Only valid observed queued waits enter averages; initial queues, long gaps and
uncertain crossings remain unavailable. Legacy stop fields remain for tracking
compatibility.

Analysis at 15 FPS reduces inference work compared with the 30 FPS source.
Independent rendering preserves source playback cadence with last-observed boxes.
JSON records histories, timing, settings and uncertainty alongside an annotated
video and printed summary.

The fixed view makes manual zones practical. Occlusion, fragmented identities,
approximate road contact and incomplete queue visibility limit accuracy; real-video
manual validation remains necessary.
