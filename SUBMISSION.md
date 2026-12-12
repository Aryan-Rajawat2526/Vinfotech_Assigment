# Vinfotech submission

Both assignments are delivered in this directory, in one repository and one
self-contained ZIP. Keep the existing `assigment_1` and `assigment_2` names.
Each project has its own README, requirements, environment example, inputs,
tests, assumptions, limitations and approach write-up within 200 words.

## Setup and execution

Run these Linux commands from this directory, using Python 3.12:

```bash
python3.12 -m venv assigment_1/.venv
assigment_1/.venv/bin/python -m pip install -r assigment_1/requirements.txt
python3.12 -m venv assigment_2/.venv
assigment_2/.venv/bin/python -m pip install -r assigment_2/requirements.txt
cp -n assigment_2/.env.example assigment_2/.env
```

Assignment 1 runs without a local `.env`; its defaults point to its own inputs.
The second project's example selects the full daylight recording. Existing
local `.env` files are never overwritten by the copy command.

```bash
assigment_1/.venv/bin/python -B assigment_1/inspect_assembly.py \
  --folder assigment_1/data/test_images --output outputs/review
assigment_2/.venv/bin/python -B assigment_2/analyze_traffic.py \
  --video assigment_2/data/videos/screencast-from-2026-12-10-20-26-27.mp4 \
  --config assigment_2/intersection.json --output assigment_2/outputs/review
```

The review destinations preserve the supplied final outputs. Assignment 1 exits
1 when it finds component faults; that is an inspection result. Assignment 2
uses Linux/POSIX directory locking. Neither project requires the other's code
or environment. See their READMEs for single-image commands and settings.

## Delivered results and tests

- Assignment 1: three good references, six original inputs, six annotated images
  and `outputs/test/summary.csv`. Its saved suite has 57 passing tests with no
  failures, errors or skips.
- Assignment 2: the full 698.333-second daylight recording, its annotated MP4,
  `outputs/daylight_submission/results.json`, shared intersection configuration,
  YOLO11n weights, the short source clip and saved-video regression fixtures.
  Its saved suite has 182 passing tests with no failures, errors or skips.

```bash
cd assigment_1
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover -s tests -v
cd ..
PYTHONDONTWRITEBYTECODE=1 assigment_2/.venv/bin/python -B -m unittest discover -s assigment_2/tests -v
```

Passing development tests is not an independent accuracy benchmark. Assembly
inspection is limited to observable configured features. Traffic queues/waits
are estimates with incomplete-history exclusions and visible lower bounds;
use `queue_wait_measurements.arms`, not legacy top-level `arms`, for the final
queue/wait table. Full-video physical accuracy has not been independently measured.

Assignment 1 delivers exactly nine company input images plus six required
annotations. Its automated tests create temporary inputs from the company images
and clean them up on exit. No separate generated dataset or preparation command
is needed, and the existing assertions and transformation conditions are retained.
Assignment 2's required saved JSON fixtures and their provenance remain included.
Duplicate short/prefix video runs are development artifacts omitted from the
package. Executed-test/consistency evidence remains included.
The lossless 80-second prefix can be rebuilt from the included full source using
the fixture restoration command and FFmpeg/libx264; unit tests need its saved JSON,
not that extra video. Local environments, local `.env`, caches, unused YOLO26n
weights and the extra sample WebM are excluded.

## Git and large assets

The following three MP4s are tracked with Git LFS through `.gitattributes`:

- `assigment_2/data/videos/screencast-from-2026-12-10-20-26-27.mp4`
- `assigment_2/data/videos/screencast-from-2026-12-10-20-26-27_short.mp4`
- `assigment_2/outputs/daylight_submission/annotated.mp4`

Install Git LFS on a machine that will clone, commit or publish this repository,
then run `git lfs install` and `git lfs pull` as appropriate. The ZIP is built
from working files and contains complete videos, never LFS pointers. Extracting
and running the ZIP requires no Git or Git LFS, and no external asset links.

The submission preparation initializes one local repository and stages the
delivery files without committing or configuring/pushing a remote. A hosted
repository URL and publication remain the owner's final delivery step. Use a
remote with suitable LFS support/storage before publishing these large assets.
The original case-study PDF is supplied separately and is not a runtime input.
