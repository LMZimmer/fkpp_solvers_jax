# fisher_kpp_jax

Fisher-KPP tumour growth forward solvers in JAX, and a CMA-ES script that
fits them to a patient's tumour segmentations. The solvers run on a GPU when
one is visible, on the CPU otherwise.

## Solvers

| Class | Model | Status |
| --- | --- | --- |
| `FKPPSolver` | isotropic growth and diffusion on white/gray matter maps | checked against a reference solve |
| `TwoCompartmentWithNutrientFKPPSolver` | proliferative and necrotic cells with a nutrient field | checked against a reference solve |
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

`scripts/predict_gbm_cmaes_fit.py` fits the plain `FKPPSolver` (no
treatments) to one patient's pre-operative tumour segmentation. CMA-ES
searches the parameters of a search space so that the tumour grown from a
seed overlaps the segmented tumour core (Dice) at the scan. The script is
named after the cohort it was written for and works on any patient folder
of the layout below.

### 1. Patient data

```
<data-root>/<patient>/wm_pbmap.nii.gz     white matter probability map
<data-root>/<patient>/gm_pbmap.nii.gz     gray matter probability map
<data-root>/<patient>/tumor_seg.nii.gz    labels: 1 necrotic, 2 edema, 3 enhancing
```

All three on one grid. The tumour core that is fitted is labels 1 and 3.

### 2. Search space

A JSON file. An entry with `min`, `max` and `scale` is fitted, any other
entry is held fixed. The default is
`fisher_kpp_jax/search_spaces/patient_fit_search_space.json`; the entries
this fit uses are:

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
  "diffusivity_ratio": 10.0
}
```

The script turns these into solver parameters: front speed and width give
the diffusivity and growth rate, the seed entries give the seed's size and
its position inside the tumour core, and the growth length gives the time
from the seed to the scan. The default file also holds treatment entries,
which this fit leaves out. To change what is fitted, copy the file and edit
the ranges, or replace a range by a number to fix it.

### 3. Run

```bash
python scripts/predict_gbm_cmaes_fit.py fit \
    --patient Patient-001 \
    --data-root /path/to/patients \
    --output-dir /path/to/output \
    --search-space fisher_kpp_jax/search_spaces/patient_fit_search_space.json \
    --n-seeds 1 \
    --gpus 0
```

- `--n-seeds` is the number of tumour seeds (default 2).
- `--gpus` starts one worker per listed device.
- `--resume` continues an interrupted fit.
- `queue --gpus 0,1` instead of `fit --patient ...` fits every patient
  folder under `--data-root`, one fit at a time per listed GPU.
- If a GPU worker reports that it runs on the CPU, launch with
  `env -u LD_LIBRARY_PATH python ...`.

### 4. When it stops

A fit stops when both hold: the best loss improved by less than 0.001 over
the last 20 generations, and the search has narrowed every parameter to
within 1 % of its range. Otherwise it stops after `--generations` (default
200). `--stop-window 0` switches the rule off.

### 5. Results

In `<output-dir>/`:

- `predictions/<patient>/fkpp_1seed_pred.nii.gz`: the fitted tumour cell
  density at the scan;
- `predictions/<patient>/fkpp_1seed_parameters.json`: the fitted parameters
  and the Dice;
- `fits/<patient>_1seed/`: the fit itself, with `summary.json` (best
  parameters and loss) and `restart_0/evaluations.csv` (every evaluation).

### Fits with treatments

`scripts/patient_cmaes_fit.py` fits a whole series of exams with resection,
chemotherapy and radiotherapy. It needs dated sessions, a post-operative
segmentation and a dose map; see its docstring.
