# fisher_kpp_jax

Fisher-KPP tumour growth forward solvers in JAX, and a CMA-ES script that
fits them to a patient's tumour segmentations. The solvers run on a GPU when
one is visible, on the CPU otherwise.

## Solvers

| Class | Model | Status |
| --- | --- | --- |
| `FKPPSolver` | isotropic growth and diffusion on white/gray matter maps | checked against a reference solve |
| `TwoCompartmentWithNutrientFKPPSolver` | proliferative and necrotic cells with a nutrient field | **not verified yet** |
| `AnisotropicFKPPSolver` | diffusion along a DTI tensor field | **not verified yet** |

Every solver can also apply a Stupp protocol (resection, chemotherapy,
radiotherapy). The treatment parameters are off by default, which gives the
plain untreated model.

`python scripts/run_reference_solves.py` reruns the reference comparison.

## Run a solver

A config is a JSON file (or a dict) of solver parameters. Start from a
default in `fisher_kpp_jax/configs/`: `FKPPSolver.json` is untreated,
`FKPPSolver_stupp.json` has the treatments switched on.

```python
from fisher_kpp_jax import FKPPSolver

config = FKPPSolver.get_default_config()
config["white_matter_pbmap"] = "/data/patient/wm_pbmap.nii.gz"
config["gray_matter_pbmap"] = "/data/patient/gm_pbmap.nii.gz"
config["gaussian_seed_positions"] = [[0.6, 0.5, 0.4]]   # fractions of the grid
config["stopping_time"] = 150                            # days

result = FKPPSolver(config).solve(store_result=True, outdir="runs/example")
density = result.final_state["cell_density"]
```

`outdir` receives `config.json`, `result.json` and the final fields as
NIfTI. Volumes are given as NIfTI paths; keys starting with `_` are
comments; an unknown key raises.

## Fit a patient with CMA-ES

`scripts/patient_cmaes_fit.py` searches the parameters of a search space so
that the simulated tumour overlaps the patient's segmentations (Dice) at
every exam.

### 1. Patient data

```
<patient-root>/<patient>/<pre-op session>/tissue_segmentation/{gm,wm}_pbmap.nii.gz
<patient-root>/<patient>/<pre-op session>/tumor_segmentation/tumor_seg.nii.gz
<patient-root>/<patient>/<later session>/longitudinal/recurrence_preop.nii.gz
<patient-root>/<patient>/<CRT start session>/longitudinal/dose_warped_longitudinal.nii.gz
```

plus a tsv (`--session-labels`) with the columns `subject`, `session`,
`label` (`preop`, `postop`, `follow-up`) and `date`. Segmentation labels:
1 necrotic, 2 edema, 3 enhancing, 4 cavity.

### 2. Search space

A JSON file. An entry with `min`, `max` and `scale` is fitted, any other
entry is held fixed. The default for `FKPPSolver` is
`fisher_kpp_jax/search_spaces/patient_fit_search_space.json`:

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

The script turns these into solver parameters: front speed and width give
the diffusivity and growth rate, the seed entries give the seed's size and
position inside the pre-op tumour, and the growth length gives the time
from the seed to the pre-op scan. To change what is fitted, copy the file
and edit the ranges, or replace a range by a number to fix it.

### 3. Run

```bash
python scripts/patient_cmaes_fit.py fit \
    --name fit_sub-22 \
    --output-dir /path/to/fits \
    --patient sub-22 \
    --patient-root /path/to/processed \
    --session-labels /path/to/session_labels.tsv \
    --sessions 01-08 \
    --solver standard \
    --search-space fisher_kpp_jax/search_spaces/patient_fit_search_space.json \
    --no-sweep-init \
    --gpus 0,1
```

- `--solver standard` is `FKPPSolver`.
- `--sessions` takes a range (`01-08`) or a list (`ses-01,ses-02,ses-04`).
- `--no-sweep-init` starts from the centre of the search space.
- `--gpus` starts one worker per listed device.
- `--n-seeds 2` fits two seeds instead of one.
- `--objective preop` fits the pre-op scan alone, without treatments.
- `--resume` continues an interrupted fit.
- Replace `fit` by `starts` (and drop `--name`, `--output-dir`, `--gpus`)
  to check the inputs without running anything.
- If a GPU worker reports that it runs on the CPU, launch with
  `env -u LD_LIBRARY_PATH python ...`.

### 4. When it stops

A run stops when both hold: the best loss improved by less than 0.001 over
the last 20 generations, and the search has narrowed every parameter to
within 1 % of its range. Otherwise it stops after `--generations` (default
200). `--stop-window 0` switches the rule off.

### 5. Results

In `<output-dir>/<name>/`:

- `summary.json`: the best parameters, loss and per-exam Dice;
- `restart_0/evaluations.csv`: every evaluation;
- `best/`: the best run solved again, with one density volume per exam.

`python scripts/visualize_patient_best_run.py --fit-dir <dir> --output-dir
<dir>` renders the best run as PDFs.

Full detail on every option is in the docstring of
`scripts/patient_cmaes_fit.py` and in `python scripts/patient_cmaes_fit.py
fit --help`.
