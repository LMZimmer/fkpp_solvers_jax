# fisher_kpp_jax

Fisher-KPP tumour growth forward solvers in JAX, with the treatment effects
of a Stupp protocol (resection, re-resection, chemotherapy, radiotherapy),
and scripts that fit them to patient data with CMA-ES.

The time loop is explicit Euler, jitted, and runs on a GPU when one is
visible (CPU otherwise). Grid in mm, time in days, the seed at t = 0.

## Solvers

All three are imported from `fisher_kpp_jax` and take their parameters the
same way.

| Class | Model | State fields | Status |
| --- | --- | --- | --- |
| `FKPPSolver` | isotropic Fisher-KPP on white/gray matter maps, `du/dt = div(D grad u) + rho u (1 - u)` | `cell_density` | checked against the reference solve |
| `TwoCompartmentWithNutrientFKPPSolver` | proliferative and necrotic cells with a nutrient field | `proliferative`, `necrotic`, `nutrient` | **not verified yet** |
| `AnisotropicFKPPSolver` | Fisher-KPP with per-axis diffusivity from a DTI tensor field | `cell_density` | **not verified yet** |

Verification status:

- `FKPPSolver` reproduces an independent reference solution;
  `scripts/run_reference_solves.py` reruns the comparison and writes
  `reference_solves/reference_solves.log`.
- `TwoCompartmentWithNutrientFKPPSolver` (the two-species model) has no
  independent reference. The stored fields in `reference_solves/` are a
  regression baseline of this code against itself, and the nutrient and
  necrosis values of its default config are placeholders.
- `AnisotropicFKPPSolver` (the DTI model) has only been run on synthetic
  phantoms in the tests; no real tensor field and no reference solution
  exist for it.

Treat results of the last two as unvalidated.

Every solver has the treatments built in. The treatment parameters default
to neutral values (no resection, no chemotherapy, no radiotherapy), and a
run that leaves them neutral is the plain untreated model. `StuppFKPPSolver`
is a former name of `FKPPSolver`; saved configs that name it still load.

## Configs

A config is a JSON object (or a Python dict) keyed by solver parameter
name, plus a `"solver"` entry naming the class. Default configs with every
parameter are in `fisher_kpp_jax/configs/`:

| File | Run |
| --- | --- |
| `FKPPSolver.json` | untreated isotropic run |
| `FKPPSolver_stupp.json` | isotropic run with resection, chemotherapy and radiotherapy |
| `TwoCompartmentWithNutrientFKPPSolver.json` | untreated two-species run |
| `TwoCompartmentWithNutrientFKPPSolver_stupp.json` | treated two-species run |
| `AnisotropicFKPPSolver.json` | untreated DTI run |

```python
from fisher_kpp_jax import FKPPSolver, read_config, write_config

config = FKPPSolver.get_default_config()   # fisher_kpp_jax/configs/FKPPSolver.json
config["white_matter_pbmap"] = "/data/patient/wm_pbmap.nii.gz"
config["gray_matter_pbmap"] = "/data/patient/gm_pbmap.nii.gz"
config["gaussian_seed_positions"] = [[0.6, 0.5, 0.4]]
config["stopping_time"] = 150

solver = FKPPSolver(config)                # or FKPPSolver(**config)
result = solver.solve(store_result=True, outdir="runs/example")
density = result.final_state["cell_density"]

# A saved run is reproduced from its config; the caller names the class.
rerun = FKPPSolver(read_config("runs/example/config.json")).solve()
write_config(config, "my_config.json")
```

Rules for the entries:

- **Volumes** (tissue maps, tensors, `rt_dose`) are NIfTI paths, absolute or
  relative to the config file, or arrays when built in Python. The voxel
  size and affine come from the NIfTI header. A cavity (`resection_cavity`,
  `reresection_cavity`) is `{"segmentation": <NIfTI path>, "label": <int>}`
  or a boolean array.
- **Seed**: `gaussian_seed_positions` is a list of `[x, y, z]` rows, each a
  fraction of the grid per axis. One row is a single seed, several rows are
  summed. `gaussian_seed_diffusion_time` and `gaussian_seed_mass` take one
  value for every seed or one value per seed. The seed is zeroed outside the
  tissue.
- **Horizon**: at most one of `stopping_time` and `time_after_resection`
  (days); with neither the run lasts 100 days.
- **Time step**: at most one of `n_steps`, `dt` (days) and `steps_per_day`;
  with none the solver uses its stability estimate, and a coarser step is
  raised to that estimate with a warning.
- **Snapshots**: `snapshot_times` (a list of days) records the state into
  `result.time_series`.
- **Precision**: `"f32"` (default) or `"f64"`.
- `"inf"` stands for infinity (`resection_time: "inf"` means no resection),
  and keys starting with `_` are comments.
- An unknown key raises, and so does a `"solver"` entry that names another
  class than the one constructed.

`solve(store_result=True, outdir=...)` writes `config.json`, `result.json`
and the final fields as NIfTI into `outdir`.

## CMA-ES fit with a search space

`scripts/patient_cmaes_fit.py` fits one patient's longitudinal tumour
segmentations with CMA-ES. The loss is 1 minus a weighted mean Dice between
the thresholded model density and the segmented tumour over the patient's
exams. `--solver standard` fits `FKPPSolver`, `--solver twospecies` the
two-species model.

### Search space

A search space is a JSON file; the ones for the fit are in
`fisher_kpp_jax/search_spaces/` (`patient_fit_search_space.json` is the
default for `--solver standard`). In it:

- an entry `{"min": ..., "max": ..., "scale": "log" | "linear"}` is a
  **fitted factor**; the optimizer works on the unit cube and the order of
  the entries is the coordinate order;
- any other entry is a **fixed value** written into every run;
- `"solver"` must name the class of `--solver`, and keys starting with `_`
  are comments.

```json
{
  "solver": "FKPPSolver",
  "front_speed_mm_per_day": {"min": 0.03, "max": 0.25, "scale": "log"},
  "front_width_mm": {"min": 1.0, "max": 8.0, "scale": "log"},
  "seed_sigma_mm": {"min": 2.0, "max": 16.0, "scale": "log"},
  "seed_peak_density": {"min": 0.5, "max": 1.0, "scale": "linear"},
  "growth_length_mm": {"min": 0.21, "max": 50.0, "scale": "log"},
  "seed_bbox_x": {"min": 0.0, "max": 1.0, "scale": "linear"},
  "seed_bbox_y": {"min": 0.0, "max": 1.0, "scale": "linear"},
  "seed_bbox_z": {"min": 0.0, "max": 1.0, "scale": "linear"},
  "rt_alpha": {"min": 1e-05, "max": 0.1, "scale": "log"},
  "chemo_kill_rate": {"min": 1e-05, "max": 0.01, "scale": "log"},
  "diffusivity_ratio": 10.0,
  "rt_alpha_beta_ratio": 8.0,
  "chemo_decay_rate": 9.24,
  "gaussian_seed_scale": 1.0
}
```

Most factors are not solver parameters; the script derives the solver
parameters from them for every evaluation:

| Factors | Give |
| --- | --- |
| `front_speed_mm_per_day`, `front_width_mm` | `white_matter_diffusivity` and `rho` |
| `seed_sigma_mm`, `seed_peak_density` | `gaussian_seed_diffusion_time` and `gaussian_seed_mass` |
| `growth_length_mm` (with the front speed) | the time from the seed to the pre-op scan, and with it the treatment timeline |
| `seed_bbox_x/y/z` | the seed position inside the bounding box of the pre-op tumour core |
| `rt_alpha`, `chemo_kill_rate` | written into the config as they are |

Everything that is neither a factor nor a fixed value comes from the base
config (`--config`, default `fisher_kpp_jax/configs/FKPPSolver_stupp.json`),
with the patient's tissue maps, resection cavity and dose map filled in by
the script.

### Patient data

```
<patient-root>/<patient>/<pre-op session>/tissue_segmentation/{gm,wm}_pbmap.nii.gz
<patient-root>/<patient>/<pre-op session>/tumor_segmentation/tumor_seg.nii.gz
<patient-root>/<patient>/<session>/longitudinal/recurrence_preop.nii.gz
<patient-root>/<patient>/<CRT start session>/longitudinal/dose_warped_longitudinal.nii.gz
```

Segmentation labels: 1 necrotic, 2 edema, 3 enhancing, 4 cavity.
`--session-labels` is a tsv that marks which session is the pre-op exam, the
post-op exam and the start of chemoradiotherapy.

### Running a fit

```bash
python scripts/patient_cmaes_fit.py fit \
    --name fit_sub-01 \
    --output-dir /path/to/fits \
    --patient sub-01 \
    --patient-root /path/to/processed \
    --session-labels /path/to/session_labels.tsv \
    --sessions 01-08 \
    --solver standard \
    --search-space fisher_kpp_jax/search_spaces/patient_fit_search_space.json \
    --no-sweep-init \
    --gpus 0,1
```

- `--gpus` starts one worker per listed device; the population size
  defaults to four members per worker.
- **Starts**: `--no-sweep-init` starts from the centre of the search space;
  `--init-values name=value,...` gives a manual start in physical units;
  `--init-from-sweep <dir>` takes the best runs of a sensitivity sweep
  (`scripts/patient_sensitivity_analysis.py`). Each start is one restart.
- `--n-seeds 2` fits two seeds (the three `seed_bbox` factors are expanded
  into one block per seed).
- `--objective preop` fits the pre-op exam alone with an untreated run.
- A restart ends when the loss has stalled (`--stop-loss-improvement` over
  `--stop-window` generations) and the search has contracted
  (`--stop-spread`), or after `--generations` (default 200).
- `--dry-run` evaluates the starts once and prints the timings; start the
  fit afterwards with `--resume`. `--resume` also continues an interrupted
  fit.
- A worker that was given a GPU but ends up on the CPU aborts the run. If
  that happens, launch with `env -u LD_LIBRARY_PATH python ...`.

Other commands: `starts` prints the resolved starts without running
anything, and `resolve --fit-dir <dir> --gpu <id>` re-solves the best
evaluation of a finished fit.

### Stopping criterion

Each restart is tested after every generation and ends when **both** of
these hold:

1. **No progress.** The best loss found so far fell by less than
   `--stop-loss-improvement` (default 0.001) over the last `--stop-window`
   generations (default 20). The start evaluation counts as the first
   value, so no restart ends before generation 20.
2. **Contracted.** The largest per-factor standard deviation of the
   sampling distribution, `max_i sigma * sqrt(C_ii)`, is below
   `--stop-spread` (default 0.01) in unit-cube coordinates: every factor is
   pinned to within 1 % of its range.

Neither test ends a restart alone. A stalled loss under a wide distribution
is still searching, and a narrow distribution whose loss still falls is
still descending.

`--generations` (default 200) is the maximum. A restart that never meets
the rule, for example one whose step size does not contract, ends there.
`--stop-window 0` switches the rule off, so every restart runs its full
`--generations`.

How a restart ended is recorded per restart in `summary.json`:
`converged` (the rule), `generations` (the maximum) or `interrupted`,
together with the last spread (`final_max_spread`). The generation lines of
the log print the spread as "max spread".

With a `--resolution-schedule` of several stages the rule is tested in the
last stage only, and its window counts from the start of that stage, so a
restart always ends at its final resolution.

A failed solve does not stop anything: it gets loss 1 and the fit goes on.

### Output

Everything is written into `<output-dir>/<name>/`:

| File | Holds |
| --- | --- |
| `spec.json` | the patient, sessions, timeline, search space, objective and CMA-ES settings of the fit |
| `search_space.json`, `base_config.json`, `starts.json` | the inputs as used |
| `restart_<k>/evaluations.csv` | one row per evaluation: factors, derived parameters, loss, per-session Dice |
| `restart_<k>/trace.npz`, `state.npz` | the optimizer's trajectory and the resume checkpoint |
| `summary.json` | the restarts ranked by best loss and the overall best |
| `best/` | the re-solved best run: config, result and one field per session |

`scripts/visualize_patient_best_run.py` renders a fit directory, and
`scripts/visualize_cmaes_trajectory.py` plots the optimizer's trajectory.

The other `scripts/*_cmaes_fit*.py` files are wrappers around this script
for specific cohorts; they set the patient inputs and pass every other
option through.
