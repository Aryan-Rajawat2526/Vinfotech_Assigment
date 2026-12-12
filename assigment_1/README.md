# Assembly verification

CPU-only inspection for Vinfotech Case Study 1. Only NumPy and OpenCV are required.
The supplied dataset contains **3 reference images and 6 test images**.
The original files and PDF are preserved. Case Study 2 is outside scope.

All Assignment 1 source code, tests, dependencies, documentation and generated
`outputs/` are in `assigment_1/`. Its Python environment is `assigment_1/.venv/`,
which is ignored by Git. Both projects now live in `vinfotech_cv_submission/`.
Inputs are in `assigment_1/data/`; the original workspace dataset is preserved.
The original assignment PDF is supplied separately and is not a runtime input.
Commands below run from `vinfotech_cv_submission/` (the folder containing
`assigment_1/` and `assigment_2/`) unless noted.
The checkout can be saved anywhere on the computer; no command requires this
developer's home directory or laptop name. Open a terminal in that checkout's
root and keep the supplied folder names and relative layout together:

```text
vinfotech_cv_submission/
├── assigment_1/
│   └── data/
│       ├── reference_good/
│       └── test_images/
└── assigment_2/
```

Choose the Linux/macOS or Windows PowerShell commands below. Python is called
directly from the virtual environment, so environment activation is not required.
Relative output paths resolve inside `assigment_1/`; relative input paths resolve
from the shell's current directory. Absolute output paths are also supported.
Use `data/` only for inputs and `outputs/` for generated reports. Omitting
`--output` uses `ASSEMBLY_OUTPUT_DIR` from `.env` (or the shell environment).
An explicit `--output` takes priority. For example, using the `.env` output:

```bash
assigment_1/.venv/bin/python assigment_1/inspect_assembly.py --folder assigment_1/data/test_images
```

The six files in `data/test_images/`, `test_01.png` through `test_06.png`,
preserve the supplied original image contents. Correct reference assemblies are
loaded from `data/reference_good/`, as configured in `.env` and the code defaults.

```text
assigment_1/
├── .gitignore
├── .env.example
├── .env                 # local, ignored; defaults work without this file
├── .venv/
├── data/
├── inspect_assembly.py
├── assembly/
├── tests/
├── outputs/
├── requirements.txt
└── README.md
```

## Setup and run

Use Python 3.12+ (required by the pinned NumPy version). The Windows examples
select Python 3.12 explicitly for reproducibility. Install Python separately
before running setup; virtual environments must be created on each computer.

### Linux / Ubuntu / macOS

From the repository root, create the environment and install dependencies:

```bash
python3 -m venv assigment_1/.venv
assigment_1/.venv/bin/python -m pip install -r assigment_1/requirements.txt
```

If Ubuntu reports missing `ensurepip`, install the venv package for the Python
version being used (for example `sudo apt install python3.12-venv`) before
creating the environment on a new machine.

Inspect one image:

```bash
assigment_1/.venv/bin/python assigment_1/inspect_assembly.py --image assigment_1/data/test_images/test_01.png --output outputs/single
```

Inspect the test-image folder (output destination comes from `.env`):

```bash
assigment_1/.venv/bin/python assigment_1/inspect_assembly.py --folder assigment_1/data/test_images
```

### Windows PowerShell

From the repository root, using an installed 64-bit Python 3.12 (x86-64) and the `py` launcher:

```powershell
py -3.12 -m venv .\assigment_1\.venv
.\assigment_1\.venv\Scripts\python.exe -m pip install -r .\assigment_1\requirements.txt
```

If `py` is unavailable but `python --version` reports Python 3.12+, use
`python -m venv .\assigment_1\.venv` for the first command. The remaining
commands use the environment's `python.exe`, without an activation script.
The Ubuntu `sudo apt` command above does not apply to Windows or macOS.

Inspect one image:

```powershell
.\assigment_1\.venv\Scripts\python.exe .\assigment_1\inspect_assembly.py --image .\assigment_1\data\test_images\test_01.png --output outputs/single
```

Inspect the test-image folder:

```powershell
.\assigment_1\.venv\Scripts\python.exe .\assigment_1\inspect_assembly.py --folder .\assigment_1\data\test_images
```

On either platform, the folder command writes annotated images and `summary.csv`
to `assigment_1/outputs/test/` by default, preserving input filenames.
Paths containing spaces are quoted. Runtime validation has been performed on
Linux; native Windows execution has not been tested in this workspace.

Use `--references PATH` to select another folder containing correct examples of
**this same assembly**. Default references resolve relative to the script, so it
also runs from another working directory. Outputs must be outside input and
reference folders. Exit codes: **0** all OK, **1** inspection faults found,
**2** invalid input, unsupported image quality/view, or calibration/output errors.
Code 1 is an inspection result, not a crash. Runtime requires no internet or model downloads.

## Optional station configuration

Copy the documented defaults if you want local settings. From the repository
root, use the command for your platform.

Linux/macOS:

```bash
cp assigment_1/.env.example assigment_1/.env
```

Windows PowerShell:

```powershell
Copy-Item .\assigment_1\.env.example .\assigment_1\.env
```

The CLI always reads `assigment_1/.env`, independently of the working directory.
Use `--env-file PATH` to select another file. Precedence is built-in defaults,
then the selected file, then process environment variables; explicit
`--references`/`--output` arguments override their respective path settings.
Paths in configuration are relative to `assigment_1`. Explicit relative
`--references`/input paths retain their existing shell-relative behaviour.
The loader supports `KEY=value`, quoted values and `#` comments, using only the
standard library. It does not execute shell commands or expand variables.
Keep forward slashes in `.env` paths on either platform, as shown in
`.env.example`; quote paths containing spaces. If you move the dataset elsewhere,
use the new location in `--image`/`--folder`, and set `ASSEMBLY_REFERENCE_DIR` or
pass `--references` for the relocated correct-reference folder.

| Setting | Default | Purpose |
|---|---|---|
| `ASSEMBLY_REFERENCE_DIR` | `data/reference_good` | Correct assemblies of this design |
| `ASSEMBLY_OUTPUT_DIR` | `outputs/test` | Default report destination |
| `ASSEMBLY_OPENCV_THREADS` | `1` | CPU worker limit |
| `ASSEMBLY_SEARCH_RADIUS_PX` | `32` | General localization search radius |
| `ASSEMBLY_WASHER_SEARCH_RADIUS_PX` | `40` | Corner-washer localization search radius |
| `ASSEMBLY_POSITION_TOLERANCE_PX` | `8` | General accepted position error |
| `ASSEMBLY_FASTENER_TOLERANCE_PX` | `10` | Corner-bolt and bearing-screw accepted position error |
| `ASSEMBLY_OCCLUDED_SCREW_TOLERANCE_PX` | `18` | Partly hidden upper motor screw position error |
| `ASSEMBLY_MIN_SHARPNESS` | `2.0` | Denoised Laplacian-variance quality gate |
| `ASSEMBLY_MIN_CONTRAST` | `35.0` | Normalized contrast-range quality gate |

Pixel settings use registered 1288 × 896 plate coordinates, not physical millimetres.
**Search radius and acceptance tolerance are different:** finding a washer 33
pixels away does not make it acceptable; it still fails the 8-pixel tolerance.
Invalid/unknown file settings fail with exit code 2 before reports are written.
Increasing quality gates can also reject the calibration references. Revalidate
good/faulty images whenever settings change; defaults reproduce the submitted tests.

Component names, quantities, coordinates, measurement rings/sectors, colour
features, geometric checks and report colours remain fixed in code. These describe
this assembly, rather than deployment settings. Direct Python use of `Inspector`
uses built-in defaults unless a `Settings` instance is passed explicitly.
Effective settings, including CLI path overrides, remain available to the optional
validation utility. Normal inspection saves only annotated images and `summary.csv`.
Only `.env.example` belongs in the submitted repository/ZIP; `.env` stays local.

## Automated test inputs

Normal inspection uses only the three company references and six original test
images. The regression tests apply deterministic noise, blur, lighting, pose and
controlled part edits in temporary storage, which is cleaned up on exit.
The expected faults, transformation seeds and quality checks are preserved.
These software probes do not establish accuracy on independent camera captures.

## Approach — interview explanation

This pipeline inspects one fixed gear assembly using Python, NumPy and OpenCV on
a CPU. Three good reference images calibrate appearance, while an explicit
component specification defines 27 visible checks. I chose classical vision
because the camera and assembly are fixed and labelled fault training data is
unavailable.

The neutral station surround corrects global colour casts. Four plate
corners register each image to common coordinates, correcting small shifts,
rotation and mild perspective. Quality checks request recapture for insufficient
detail. Plate-based normalization, local contrast and small filters reduce
lighting and noise effects.

Fasteners and the connector use local geometry. Gears and retainers use colour
and radial measurements, excluding occluded sectors. The pinion's circular hub
determines position independently; its surrounding gear appearance must also
pass. A visible shaft alone is insufficient.

The program prints OK/NOT OK, names failed requirements, and saves green/red
annotations plus a CSV summary. It checks visible presence and placement, not
torque, electrical continuity or concealed surfaces. Synthetic tests cover
controlled variations; performance on independent captures and arbitrary gear
occlusions remains unproven.

## How it works

- `assembly/geometry.py`: find the actual four-corner plate boundary and apply a
  homography to 1288 × 896 pixels. The neutral station border compensates global
  colour casts for both segmentation and the returned inspection image.
  Registration does not depend on a bolt or gear. If blue segmentation cannot
  locate a plate-sized surface, a dominant hue/saturation fallback supports
  contrasting coatings, with the same geometry guards.
- `assembly/components.py`: 27 named visible checks, covering the PDF's 14
  categories. Bolts and their washers are separate checks. The output washer/nut
  is checked as one required assembly to avoid inventing independent washer faults.
- `assembly/config.py`: validated station settings, loaded once per CLI run.
  No dependency or per-image environment-file read is added.
- `assembly/preprocessing.py`: normalize colour against the blue coating; use
  relative hue and local edge contrast rather than fixed brightness for detection.
  For a different separable coating, estimate its hue in the empty upper-left
  plate region, normalize exposure with a scalar, and map only coating pixels
  to the canonical background. Hardware hue is preserved. Synthetic red, green
  and purple coatings are tested with exposure changes, noise, and real source faults.
  A 3×3 median filter is enabled when the median pixel residual exceeds one
  normalized intensity level. A small bilateral filter then suppresses remaining
  noise while preserving boundaries, before HSV masks and Sobel edges. References
  and queries use identical rules. Quality checks use median/Gaussian-smoothed
  grayscale so moderate noise cannot conceal severe defocus. Reject inadequate
  illumination, severe blur, and low contrast before judging parts.
- `assembly/local_checks.py`: reference-independent head/washer contrast and
  geometric fastener evidence. Circular washer rims alone cannot satisfy the head
  check. Connector housing candidates use local contrast ratios 1.12, 1.3 and 1.5,
  with the same size/fill/placement checks at each level. The socket must be
  neutral-coloured and darker than the adjacent housing, rather than the distant
  blue background. Thresholds are socket/housing ratio ≤0.70 and neutral fraction
  ≥0.65. A bright rectangle alone is insufficient. There is no absolute white-pixel
  brightness cutoff. The pinion's bright circular hub is localized separately
  from the tooth appearance, preventing a noisy radial minimum from becoming
  false position evidence.
- `assembly/inspection.py`: calibrate radial evidence at localized reference
  component centres. Default search is 32 canonical pixels, or 40 for corner
  washers. Nominal position tolerances
  are 8 pixels, 10 for bolts/bearing screws, and 18 for the visible segment of the
  occluded motor screw, whose apparent shape changes with gear phase. These are
  engineering assumptions, not supplied mechanical tolerances. Pinion appearance
  is verified within 3 pixels of its observed hub, using the existing radial
  acceptance threshold. Placement uses the hub itself, so this does not widen
  the 8-pixel placement tolerance. Shaft-only and eccentric-gear controls must fail.
  Compound-gear placement also uses a separately observed shaft hub, compared
  with its mean location in the references. Broad radial appearance minima
  cannot pull that observed position back inside tolerance. Appearance must
  still match within 8 pixels of the hub, allowing plate/gear-plane parallax;
  the placement tolerance remains 8 pixels. If a hub cannot be observed, the
  original radial check remains available, with its weaker placement evidence.
- `assembly/reporting.py`: map annotations back through the homography. Replace
  each annotation and CSV atomically to avoid partially written artifacts.
  Structured records and decoded image hashes remain in memory for validation;
  the normal inspector does not write JSON files.
- `inspect_assembly.py`: single-image/folder CLI; calibrates references once per
  run. One corrupt image is reported without preventing the rest of a batch.

## Outputs and interpretation

Each image produces `<original_filename>.annotated.png`. `summary.csv` contains
the image name, verdict, inspection status, fault names, inspection time,
annotation path and any inspection error. The console prints the verdict,
fault names and summary table. No per-image JSON or `summary.json` is written.
All output paths below are relative to `assigment_1/`:

- `outputs/test/`: the six original annotated images and required `summary.csv`.
- `outputs/validation/`: cleanup test logs and output-consistency evidence.

These are separate report destinations. Ordinary inspection does not generate
validation logs. Reusing an output directory replaces its
reports; select another `--output` to preserve an earlier run. The cleanup
validation preserves the existing six annotations and CSV in `outputs/test/`.

Internally, every component record includes its name, status, expected/observed position,
offset, method-specific error, evidence, and visibility notes. Error measures are
**not probabilities** and are not interchangeable between methods. Green means visible evidence passes;
red marks a failed expected location. Numbered legends prevent crowded labels.
Misplaced components have an explicit **MISPLACED** label and measured offset;
an arrow and second red outline identify the observed position.

- `present`: evidence matches within the allowed placement region.
- `misplaced`: sufficiently strong evidence is localized outside that region.
- `missing_or_misplaced`: the expected location fails and the search cannot
  confidently establish the cause. The part may be absent, outside the search,
  or visually different. The program does not pretend it can distinguish these.
- Unsupported images produce NOT OK with `inspection_status: incomplete`, a
  specific `error_code`, no fabricated component faults, and a **RECAPTURE
  REQUIRED** annotation when decoding succeeded. The CLI exits 2. Unreadable
  images cannot have an annotation. CSV separates incomplete inspections from faults.

Internal visibility records name the checks that cannot verify hidden surfaces.
An OK verdict applies to the configured **visible** evidence, not the concealed
interiors. Reports do not establish electrical continuity, torque, or hidden assembly order.

### Reading the annotations

- Insufficient sharpness triggers recapture before checking individual parts.
  This is an incomplete inspection, not a claim that all parts are missing.
- A visible bolt or washer outside its placement tolerance is **misplaced**.
  The assembly is NOT OK because required parts must also be in the correct place.
- The washer search can locate a displaced ring beyond the general search
  boundary. Its acceptance tolerance remains unchanged.

## Validation

Run from `vinfotech_cv_submission/`. The tests create their own temporary inputs
from the original company images and clean them up on exit. No separate fixture
dataset or preparation command is required. Existing regression assertions and
transformation conditions are retained.

Linux/macOS:

```bash
cd assigment_1
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover -s tests -v
cd ..
```

Windows PowerShell:

```powershell
Push-Location .\assigment_1
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -B -m unittest discover -s .\tests -v
Pop-Location
```

References resolve to `data/reference_good/` by default. Relative output paths
start inside `assigment_1/`, while explicit input/reference paths follow the
shell's current directory.

The regression suite covers:

- Supplied images, reviewed missing-part findings and leave-one-reference-out checks.
- Pose, exposure, colour casts, shadows, compression and resolution changes.
- Gear phase, controlled removals/displacements and independent washer/head checks.
- Pinion displacements, shafts without gears and eccentric gears around unmoved shafts.
- Bad quality/views, invalid files, CLI errors, metadata and atomic reports.
- Source/fixture hashes, distinct contents, expected-fault scoring and stale,
  duplicate or incomplete result rejection.
- Contrasting plate coatings, near-tolerance gear movement, displaced fasteners
  and recapture-image provenance.
- Fixture generation isolated from primary inputs, plus refusal to overwrite
  changed source or original-fixture content.

Original assertions, expected faults, transformation seeds and condition counts
are retained. Fixture generation is confined to temporary storage. The storage
regression checks that generation cannot modify the source pack.
These deterministic regressions do not reproduce physical relighting, new
occlusions or raised-part parallax and are not a factory accuracy benchmark.

Cleanup validation completed successfully:

- **57 tests passed; 0 failures, 0 errors, 0 skipped.** All 56 existing tests
  remain, plus one storage-isolation regression. Log: `outputs/validation/tests.log`.
- All six original results were rechecked: three OK and three NOT OK. CSV fields
  and annotated pixels match the saved outputs. Evidence:
  `outputs/validation/original_consistency.json`.
- Core inspection code, primary input bytes and all seven existing files under
  `outputs/test/` remain unchanged.

## Submission contents

The primary company results are the six original annotations and
`outputs/test/summary.csv`. Input originals are `data/test_images/test_01.png`
through `test_06.png`; the three references are in `data/reference_good/`.
Keep `data/` inside the project so the documented paths continue to work.

Keep all tests and `tests/fixture_generation.py` with the code to retain the
regression coverage. Test-only inputs are created in system temporary storage;
they are never mixed into the company input folder or included in delivery.
`outputs/validation/` contains the executed-test log and output-consistency evidence.

Exclude virtual environments, caches and local `.env` from the final repository
and ZIP; include `.env.example`, requirements, tests and the required original
outputs. Both assignments belong in one final repository and a ZIP of the same
code. This Assignment 1 cleanup does not validate Assignment 2.

Packaging note: the final ZIP/repository includes the original company inputs,
`outputs/test/`, `outputs/validation/`, all tests and their temporary-input helper.
See `../SUBMISSION.md`.

Manual visual review and the program agree on the original supplied images:

| Image | Verdict | Failed requirement |
|---|---|---|
| good_ref_01.png | OK | — |
| good_ref_02.png | OK | — |
| good_ref_03.png | OK | — |
| test_01.png | NOT OK | Output washer/nut assembly; retaining nut visibly absent |
| test_02.png | OK | — |
| test_03.png | OK | — |
| test_04.png | NOT OK | Idler circlip |
| test_05.png | OK | — |
| test_06.png | NOT OK | Idler gear and idler circlip |

The six test images have no official labels. Expectations come from visual review.
Leave-one-reference-out excludes the query image from calibration, but all supplied
images were visible during development; it is not a blind final evaluation.
The provided data is sufficient for the take-home submission. Independent
captures would be needed to measure unseen-image performance; the interview will
supply new images. Inspection time in the console and CSV
measures alignment and inspection, excluding file reading, annotation writing,
and the separately printed reference calibration time.

## Assumptions and limits

- **Assembly and station:** same design and hardware materials, a fully visible plate, neutral station
  surround, and a near-overhead camera. Arbitrary backgrounds are not supported.
- **Coating:** the original blue path is retained. A fallback supports saturated,
  contrasting coatings, tested synthetically in red, green and purple. The
  upper-left sampling region must remain empty. Neutral coatings or coatings
  visually merging with brass/retainers are unsupported and require different
  acquisition/calibration; there is no claim of reliable inspection on every
  paint colour. Digital recolouring does not reproduce changed physical reflections.
- **Planar registration:** mild perspective is corrected on the **plate plane**. It does not remove
  raised-part parallax, new occlusions, lens distortion, or extreme viewing angles.
- **Capture bounds:** view guards require four corners away from the border, minimum side length
  400 source pixels, apparent aspect 1.20–1.75, opposite-side ratio at most 1.25,
  and corner angles 65–115 degrees. These are image-geometry bounds, not calibrated
  physical camera angles. Accepted image quality requires normalized, denoised
  Laplacian variance at least 2 and contrast range at least 35; these are station-specific heuristics.
- **Lighting:** passing the listed exposure/shadow tests does not guarantee every shadow,
  coloured light, glare, or reflection. Extreme exposure and severe loss of detail
  require recapture. Validation on the intended camera is essential.
- **Pinion localization:** the shaft must expose a bright neutral circular hub,
  with radius 8–24 canonical pixels and circular fill at least 0.65. Local
  brightness is relative to its surroundings. A hidden or visually different
  shaft cannot be localized reliably; arbitrary hub materials are not supported.
  The surrounding gear must still pass radial appearance verification.
- **Gear phase:** gear rotation is allowed to vary. Three references still cannot represent every
  possible shadow, reflection, gear occlusion, or material change.
- **Visible evidence:** OK means all **observable configured checks** pass. Bearing interiors, motor
  surfaces behind the pinion, and the concealed portion of the upper motor screw
  remain unverified. Partial checks are named in the annotated legend and documented here.
- **Fault attribution:** missing fasteners can reveal or remove overlapping surfaces, producing multiple
  related failures. A single view cannot always attribute one mechanical cause.
- **Mechanical/electrical scope:** the connector check verifies housing appearance/location; it cannot prove
  electrical contact. Torque, hidden stack order, and gear engagement depth are
  outside the available evidence.
- **Fault types:** these are presence/placement checks. Surface damage, damaged threads, and a
  partly broken head that retains visible head geometry need separate inspection.
- **Resolution and tolerances:** small displacements below effective visual resolution, movement masked by
  occlusion, and missing subparts with indistinguishable remaining appearance may
  be missed. Nominal pixel tolerances are not a guaranteed displacement sensitivity.

## Production acceptance

This is a hardened, tested inspection baseline, not a certified factory system.
Before autonomous acceptance, collect independent good/faulty captures across
actual lighting and viewpoints, define acceptable false-accept/false-reject rates,
calibrate physical placement tolerances and quality limits, and obtain another
view or a manual check for concealed hardware. Measure these conditions on the
deployment CPU. A custom detector/anomaly model is an alternative when enough
representative data exists; it would still require independent validation.
