#!/usr/bin/env python
"""
Pre-operative CMA-ES fits of the predict-gbm patients: patient_cmaes_fit.py
with --objective preop, one fit per patient, plus a queue that runs them on a
few GPUs and collects, per patient, the tumour cell density at the pre-op
scan and the fitted parameters.

  python scripts/predict_gbm_cmaes_fit.py list
  python scripts/predict_gbm_cmaes_fit.py fit --patient Patient-001 --gpus 0
  python scripts/predict_gbm_cmaes_fit.py fit --patient Patient-001 --gpus 0 --name Patient-001_dryrun --dry-run
  python scripts/predict_gbm_cmaes_fit.py queue --gpus 0,1,2,3 --jobs-per-gpu 2
  python scripts/predict_gbm_cmaes_fit.py resolve --fit-dir <output>/fits/Patient-001_2seed --gpu 0
  python scripts/predict_gbm_cmaes_fit.py export

Patient data
------------
DATA_ROOT/<patient>/ holds the pre-op exam only: wm_pbmap.nii.gz and
gm_pbmap.nii.gz (the solver's tissue maps), tumor_seg.nii.gz (labels 1
necrotic, 2 edema, 3 enhancing) and the processed sequences, all on one grid.
There are no sessions, no dates, no post-op segmentation and no dose map.

The fit
-------
The fit is patient_cmaes_fit.py's, unchanged: the untreated growth from the
seed(s) to the pre-op scan, the core (labels 1 and 3) scored at a profiled
threshold, the treatment factors not fitted. That script assembles every
patient from a dated session table with a post-op session and a dose map,
which a pre-op fit never reads; this script therefore replaces two of its
functions before handing over to its main (they are looked up in its
namespace, as patient_cmaes_fit_respond.py replaces the timeline rule):

  build_problem       -> ``problem_builder``: the same assembly from the
                         patient's three files alone. The one session is
                         PREOP_SESSION_ID; its date is PLACEHOLDER_DATE (the
                         Session record needs one; nothing is computed from
                         it), the timeline is empty and recorded as such.
  check_patient_data  -> ``check_preop_data``: the label counts, the pre-op
                         label check and the grid comparison of the three
                         files.

Every other option of patient_cmaes_fit.py's fit command works unchanged
(--generations, --popsize, --seed, --search-space, --resume, --dry-run, ...);
an option given on the command line overrides the defaults injected here.

Design choices
--------------
1. Seeds: --n-seeds, default DEFAULT_N_SEEDS (2), shared width and peak.
2. Dice: --dice, default plain, 2 overlap / (model + reference). Every fitted
   patient has a non-empty core, so the plain Dice is defined for every
   evaluation; the soft Dice's 0.5 mL would outweigh the smallest cores. A
   resumed fit keeps the Dice of its spec.json.
3. No tumour core (no label 1 or 3 in tumor_seg.nii.gz): nothing is fitted;
   the prediction is an all-zero map on the segmentation's grid and the
   parameters file says so.
4. Starts: no sweep exists, so CMA-ES starts at the centre of the unit cube
   (every seed at the centre of the core's box), one restart.
5. --popsize defaults to POPSIZE (patient_cmaes_fit.py's "auto" would give 4
   members on one worker).

Output (--output-dir, default OUTPUT_DIR)
-----------------------------------------
  fits/<patient>_<n>seed/              the fit directory of patient_cmaes_fit.py
  logs/<patient>_<n>seed.log           the queue's log of the fit, ends with EXIT_CODE=
  claims/<patient>_<n>seed             the queue's claim file (below)
  predictions/<patient>/fkpp_<n>seed_pred.nii.gz        the cell density at the pre-op scan
  predictions/<patient>/fkpp_<n>seed_parameters.json    the fitted parameters and the scores
  predictions/fkpp_<n>seed_parameters.csv               one row per patient (``export``)

The prediction is the re-solved best evaluation's pre-op frame
(fits/<name>/best/preop_cell_density.nii.gz), the field the fit scored.

Queue
-----
``queue`` runs one fit per job, each its own process with one worker, on
slots: every device of --gpus takes --jobs-per-gpu fits at a time. A slot
takes the next unfinished job when its fit ends. The fits do not depend on
the slot layout (same population, same random seed), so the number of GPUs
changes the wall time only. Started again, the queue skips exported fits,
exports finished ones and continues interrupted ones with --resume (give the
same fit options again). A failed job does not stop the others and makes the
queue exit with 1. A fit directory without spec.json stops the queue before
any job starts.

Several queues may run at the same time on the same output directory (for
example a second one on GPUs that became free): a job is taken under an
exclusive lock on its claim file, held until the fit ends and released by
the operating system when the queue dies, so no job runs twice and no claim
goes stale. The claim files are left in place.

Each job's environment drops LD_LIBRARY_PATH (a JAX CPU fallback otherwise)
and sets NUMPY_MADVISE_HUGEPAGE=0. Options the queue does not know are
passed on to every fit (e.g. --generations 5 --stop-window 0 for a timing
test into another --output-dir).
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import patient_cmaes_fit as fit  # noqa: E402
from fisher_kpp_jax import read_config  # noqa: E402
from patient_sensitivity_analysis import (  # noqa: E402
    CORE_LABELS,
    LABEL_PREOP,
    SOFT_DICE_EPSILON_ML,
    PatientData,
    Protocol,
    Session,
    Timeline,
    check_preop_labels,
    load_segmentation,
    protocol_from_config,
    snapshot_file,
)
from sensitivity_analysis import read_json, write_json  # noqa: E402

# --- the data and the defaults ---

DATA_ROOT = Path("/mnt/Drive2/lucas/predict_gbm")
OUTPUT_DIR = Path("/mnt/Drive4/lucas/predict_gbm_cmaes_fit")
TISSUE_FILES: dict[str, str] = {"white_matter_pbmap": "wm_pbmap.nii.gz", "gray_matter_pbmap": "gm_pbmap.nii.gz"}
SEGMENTATION_FILE = "tumor_seg.nii.gz"
PREOP_SESSION_ID = "preop"
PLACEHOLDER_DATE = date(1900, 1, 1)  # predict-gbm has no dates; nothing is computed from it
NO_SESSION_LABELS = "/dev/null"  # the fit script records a session table's path; there is none

DEFAULT_N_SEEDS = 2  # design choice 1
DEFAULT_DICE = "plain"  # design choice 2
POPSIZE = 12  # design choice 5
FITS_DIR, LOGS_DIR, CLAIMS_DIR, PREDICTIONS_DIR = "fits", "logs", "claims", "predictions"

# The list's estimate: fit_sub01_preop_2026-10-11, one Quadro RTX 8000, the
# same grid (240 x 240 x 155) and step count (2400), one fit on the device.
REFERENCE_SECONDS_PER_EVALUATION = 2.09


# --- the pre-op-only problem ---


@dataclass(frozen=True)
class PreopPatientData(PatientData):
    """A patient with the pre-op exam alone: no later session, cavity or dose map."""

    def record(self) -> dict[str, Any]:
        return {
            "patient": self.patient,
            "root": str(self.root),
            "sessions": [{**self.preop.record(), "segmentation": str(self.preop_segmentation)}],
            "tissue": {key: str(path) for key, path in self.tissue.items()},
            "cavity_session": None,
            "dose_session": None,
            "dose": None,
            "note": (
                "pre-op exam only (predict-gbm): no later session, no resection cavity, no dose map; "
                f"the session date {PLACEHOLDER_DATE.isoformat()} is a placeholder, the dataset has no dates"
            ),
        }


@dataclass(frozen=True)
class PreopTimeline(Timeline):
    """The timeline of a run that ends at the pre-op scan: no event."""

    def record(self) -> dict[str, Any]:
        return {
            "note": "pre-op exam only: the run ends at the pre-op scan, no resection, no radiotherapy, no chemotherapy",
            "sessions": [{"id": s.id, "label": s.label, "offset_days": 0} for s in self.sessions],
            "resection": None,
            "rt_fractions": [],
            "chemo_offsets": [],
            "chemo_doses": [],
            "snapshot_offsets": self.snapshot_offsets,
            "horizon": {"offset_days": 0},
        }


@dataclass(frozen=True)
class PreopFitProblem(fit.FitProblem):
    """patient_cmaes_fit.FitProblem of a patient without a post-op session."""

    def resection_cavity(self) -> NDArray:
        """No cavity: nothing is excluded from the pre-op reference."""
        return np.zeros(nib.load(str(self.data.preop_segmentation)).shape[:3], dtype=bool)


def patient_data(data_root: str | Path, patient: str) -> PreopPatientData:
    """The patient's three files, checked to exist."""
    root = Path(data_root).resolve()
    directory = root / patient
    data = PreopPatientData(
        patient=patient,
        root=root,
        sessions=(Session(PREOP_SESSION_ID, LABEL_PREOP, PLACEHOLDER_DATE),),
        tissue={key: directory / file for key, file in TISSUE_FILES.items()},
        preop_segmentation=directory / SEGMENTATION_FILE,
        segmentations={},
        cavity_session="",
        dose_session="",
        dose=Path(os.devnull),
    )
    missing = [str(path) for path in (*data.tissue.values(), data.preop_segmentation) if not path.is_file()]
    if missing:
        raise FileNotFoundError("patient file(s) not found:\n  " + "\n  ".join(missing))
    return data


def problem_builder(default_dice: str) -> Callable[..., fit.FitProblem]:
    """
    The replacement of patient_cmaes_fit.build_problem (same parameters):
    the problem of a pre-op-only patient. session_labels and sessions are
    not read; ``default_dice`` is the Dice of a new fit (the fit script
    passes a resumed fit's own).
    """

    def build_preop_problem(
        config_path: str | Path,
        search_space_path: str | Path,
        patient: str,
        patient_root: str | Path,
        session_labels: str | Path,
        sessions: str,
        session_weights: str | Mapping[str, Any],
        loss: str,
        preop_time_range: tuple[float, float],
        steps_per_day: float,
        resolution_factors: Sequence[float],
        n_steps: Mapping[float, int] | None = None,
        protocol: Protocol | None = None,
        solver_mode: str = fit.DEFAULT_SOLVER_MODE,
        objective_scope: str = fit.DEFAULT_OBJECTIVE_SCOPE,
        n_seeds: int = fit.DEFAULT_N_SEEDS,
        dice: str = default_dice,
        soft_dice_epsilon_ml: float = SOFT_DICE_EPSILON_ML,
        preop_weight_factor: float = fit.DEFAULT_PREOP_WEIGHT_FACTOR,  # one session: its weight is 1 whatever the factor
    ) -> fit.FitProblem:
        if objective_scope != "preop":
            raise ValueError(f"predict-gbm holds the pre-op exam only: --objective must be preop, got {objective_scope!r}.")
        cls = fit.SOLVER_MODES[solver_mode]
        base = read_config(config_path, solver=cls)
        space = fit.read_fit_search_space(search_space_path, solver_mode, objective_scope, n_seeds)
        data = patient_data(patient_root, patient)
        weights = fit.parse_session_weights(session_weights, (PREOP_SESSION_ID,), PREOP_SESSION_ID)
        objective = fit.Objective(loss, (PREOP_SESSION_ID,), weights, objective_scope, dice, float(soft_dice_epsilon_ml))
        doses = protocol if protocol is not None else protocol_from_config(base)
        timeline = PreopTimeline(
            sessions=data.sessions,
            resection_offset=0,
            crt_start_offset=0,
            crt_session_id="",
            rt_offsets=(),
            concomitant_offsets=(),
            adjuvant_cycles=(),
            horizon_offset=0,
            n_rt_dropped=0,
            n_concomitant_dropped=0,
            concomitant_dose=doses.concomitant_dose,
        )
        constants = fit.resolved_constants(base, space, cls)
        seed_map, zooms, _ = fit.build_seed_map(data, constants["min_tissue_fraction"])
        factors = sorted({float(f) for f in resolution_factors} | {fit.FULL_RESOLUTION})
        if n_steps is None:
            counts = {factor: fit.n_steps_count(steps_per_day, preop_time_range[1], 0) for factor in factors}
        else:
            counts = {float(k): int(v) for k, v in n_steps.items()}
            absent = [factor for factor in factors if factor not in counts]
            if absent:
                raise ValueError(f"no n_steps for the resolution factor(s) {absent}.")
        return PreopFitProblem(
            base=base,
            space=space,
            data=data,
            timeline=timeline,
            seed_map=seed_map,
            objective=objective,
            preop_time_range=(float(preop_time_range[0]), float(preop_time_range[1])),
            steps_per_day=float(steps_per_day),
            n_steps=counts,
            constants=constants,
            voxel_size_mm=zooms,
            protocol=doses,
            solver_mode=solver_mode,
            objective_scope=objective_scope,
        )

    return build_preop_problem


def label_counts(segmentation: NDArray) -> dict[str, int]:
    labels, counts = np.unique(segmentation, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(labels, counts)}


def check_preop_data(data: PatientData) -> dict[str, Any]:
    """
    The replacement of patient_cmaes_fit's check_patient_data: the pre-op
    segmentation's labels (known ones, no cavity) and the tissue maps'
    shape and affine against it (nothing is resampled).

    Returns:
        The spec.json record (data_checks).
    """
    segmentation, image = load_segmentation(data.preop_segmentation)
    check_preop_labels(segmentation, str(data.preop_segmentation))
    affine = np.asarray(image.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    counts = label_counts(segmentation)
    record: dict[str, Any] = {
        "grid_shape": list(segmentation.shape),
        "voxel_size_mm": list(zooms),
        "affine": affine.tolist(),
        "sessions": {
            data.preop.id: {"file": str(data.preop_segmentation), "label_counts": counts, "dtype": str(image.get_data_dtype())}
        },
        "tissue": {},
        "dose": None,
    }
    print(f"patient {data.patient} ({data.root}); grid {list(segmentation.shape)}, voxel {zooms} mm; pre-op labels {counts}")
    for key, path in data.tissue.items():
        tissue = nib.load(str(path))
        shape = tuple(int(s) for s in tissue.shape[:3])
        if shape != tuple(segmentation.shape):
            raise ValueError(f"{path}: shape {shape} differs from the pre-op segmentation's {tuple(segmentation.shape)}.")
        if not np.allclose(np.asarray(tissue.affine, dtype=np.float64), affine, rtol=0, atol=1e-3):
            raise ValueError(f"{path}: the affine differs from the pre-op segmentation's (nothing is resampled).")
        values = np.asarray(tissue.dataobj, dtype=np.float64)
        record["tissue"][key] = {"file": str(path), "min": float(values.min()), "max": float(values.max())}
        print(f"  {key}: {path} range [{values.min():.4g}, {values.max():.4g}]")
    return record


def install(default_dice: str = DEFAULT_DICE) -> None:
    """Replace the two functions in patient_cmaes_fit's namespace (module docstring, The fit)."""
    fit.build_problem = problem_builder(default_dice)
    fit.check_patient_data = check_preop_data


# --- the jobs and their outputs ---


def all_patients(data_root: Path) -> list[str]:
    """The directories of the data root that hold a pre-op segmentation."""
    return sorted(p.name for p in data_root.iterdir() if (p / SEGMENTATION_FILE).is_file())


def core_label_counts(data_root: Path, patient: str) -> tuple[int, dict[str, int]]:
    """
    The number of core voxels (labels CORE_LABELS) of the pre-op segmentation
    and its label counts, read without the label checks of
    ``load_segmentation`` (the fit runs them; this is the queue's survey of
    every patient).
    """
    values = np.asarray(nib.load(str(data_root / patient / SEGMENTATION_FILE)).dataobj)
    labels = np.rint(values).astype(np.int64).ravel()
    if labels.min() < 0:
        raise ValueError(f"{data_root / patient / SEGMENTATION_FILE}: negative label values.")
    counts = {str(label): int(n) for label, n in enumerate(np.bincount(labels)) if n}
    return sum(counts.get(str(label), 0) for label in CORE_LABELS), counts


@dataclass(frozen=True)
class Job:
    """One patient's fit with one seed count."""

    patient: str
    n_seeds: int
    output_dir: Path
    data_root: Path = DATA_ROOT
    fit_name: str | None = None

    @property
    def name(self) -> str:
        return self.fit_name or f"{self.patient}_{self.n_seeds}seed"

    @property
    def fit_dir(self) -> Path:
        return self.output_dir / FITS_DIR / self.name

    @property
    def log(self) -> Path:
        return self.output_dir / LOGS_DIR / f"{self.name}.log"

    @property
    def claim(self) -> Path:
        return self.output_dir / CLAIMS_DIR / self.name

    @property
    def prediction(self) -> Path:
        return self.output_dir / PREDICTIONS_DIR / self.patient / f"fkpp_{self.n_seeds}seed_pred.nii.gz"

    @property
    def parameters(self) -> Path:
        return self.output_dir / PREDICTIONS_DIR / self.patient / f"fkpp_{self.n_seeds}seed_parameters.json"

    def state(self) -> str:
        """exported, fitted (best/ written, not exported), interrupted, broken (no spec.json) or new."""
        if self.prediction.is_file() and self.parameters.is_file():
            return "exported"
        if not self.fit_dir.exists():
            return "new"
        if (self.fit_dir / fit.BEST_DIR / fit.OBJECTIVE_FILE).is_file():
            return "fitted"
        return "interrupted" if (self.fit_dir / fit.SPEC_FILE).is_file() else "broken"


def _replace_json(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    write_json(temporary, record)
    os.replace(temporary, path)


def export_zero(job: Job, counts: Mapping[str, int]) -> None:
    """Design choice 3: the all-zero prediction of a patient without a tumour core."""
    image = nib.load(str(job.data_root / job.patient / SEGMENTATION_FILE))
    job.prediction.parent.mkdir(parents=True, exist_ok=True)
    temporary = job.prediction.with_name(f".tmp-{os.getpid()}-{job.prediction.name}")
    nib.save(nib.Nifti1Image(np.zeros(image.shape[:3], dtype=np.float32), image.affine), str(temporary))
    os.replace(temporary, job.prediction)
    _replace_json(
        job.parameters,
        {
            "patient": job.patient,
            "n_seeds": job.n_seeds,
            "fitted": False,
            "reason": f"the pre-op segmentation holds no label of {list(CORE_LABELS)} (no tumour core); the prediction is all zero",
            "label_counts": dict(counts),
            "prediction": str(job.prediction),
            "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )


def export_fit(job: Job) -> None:
    """
    The prediction and the parameters of a finished fit: the re-solved best
    evaluation's pre-op frame and its record (best/objective.json, the
    solver values of best/config.json, the restarts of summary.json).
    """
    best_dir = job.fit_dir / fit.BEST_DIR
    resolved = read_json(best_dir / fit.OBJECTIVE_FILE)["resolved"]
    if not resolved["success"]:
        raise RuntimeError(f"{best_dir}: the re-solve of the best evaluation failed ({resolved['error']}).")
    config = read_json(best_dir / "config.json")
    spec = read_json(job.fit_dir / fit.SPEC_FILE)
    summary = read_json(job.fit_dir / fit.SUMMARY_FILE)
    job.prediction.parent.mkdir(parents=True, exist_ok=True)
    temporary = job.prediction.with_name(f".tmp-{os.getpid()}-{job.prediction.name}")
    shutil.copyfile(best_dir / snapshot_file(PREOP_SESSION_ID), temporary)
    os.replace(temporary, job.prediction)
    solver_keys = (
        "white_matter_diffusivity", "rho", "diffusivity_ratio", "gaussian_seed_positions", "gaussian_seed_mass",
        "gaussian_seed_diffusion_time", "gaussian_seed_floor", "min_tissue_fraction", "stopping_time", "n_steps",
    )
    _replace_json(
        job.parameters,
        {
            "patient": job.patient,
            "n_seeds": job.n_seeds,
            "fitted": True,
            "solver": config["solver"],
            "prediction": str(job.prediction),
            "prediction_note": "cell density at the pre-op scan (model day preop_time), on the grid of the pre-op segmentation",
            "fit_directory": str(job.fit_dir),
            "dice": (spec["objective"].get("dice") or {"mode": "plain"})["mode"],
            "loss": resolved["loss"],
            "core_threshold": resolved["core_threshold_star"],
            "edema_threshold": resolved["edema_threshold_star"],
            "scores": resolved["per_session"][PREOP_SESSION_ID],
            "fitted_parameters": resolved["physical"],
            "derived": resolved["derived"],
            "seed_voxels": config["_fit"]["seed_voxels"],
            "solver_values": {key: config.get(key) for key in solver_keys},
            "n_evaluations": summary["n_evaluations"],
            "wall_time_s": summary["wall_time_s"],
            "restarts": [
                {key: r[key] for key in ("restart", "termination", "generations_done", "generations_max", "n_failed", "final_max_spread")}
                for r in summary["restarts"]
            ],
            "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )


def write_table(jobs: Sequence[Job], path: Path) -> int:
    """One row per exported job: the scores and the fitted parameters."""
    rows = []
    for job in jobs:
        if job.state() != "exported":
            continue
        record = read_json(job.parameters)
        row: dict[str, Any] = {"patient": job.patient, "n_seeds": job.n_seeds, "fitted": record["fitted"]}
        if record["fitted"]:
            row.update({key: record[key] for key in ("loss", "core_threshold", "edema_threshold")})
            row.update(record["scores"])
            row.update(record["fitted_parameters"])
            row.update(record["derived"])
        rows.append(row)
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# --- one fit ---


def _add_job_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help=f"fits/, logs/, claims/ and predictions/ (default {OUTPUT_DIR})")
    parser.add_argument("--data-root", default=str(DATA_ROOT), help=f"the patient directories (default {DATA_ROOT})")


def fit_main(argv: Sequence[str]) -> int:
    """One patient's fit and its export; unknown options go to patient_cmaes_fit.py's fit command."""
    parser = argparse.ArgumentParser(prog="predict_gbm_cmaes_fit.py fit", description="Pre-op fit of one predict-gbm patient.")
    parser.add_argument("--patient", required=True, help="the patient directory's name")
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS, help=f"the number of seeds (default {DEFAULT_N_SEEDS})")
    parser.add_argument("--dice", choices=fit.DICE_MODES, default=DEFAULT_DICE, help=f"the Dice of a new fit (default {DEFAULT_DICE})")
    parser.add_argument("--name", default=None, help="the fit directory's name (default <patient>_<n>seed)")
    _add_job_args(parser)
    args, rest = parser.parse_known_args(list(argv))
    job = Job(args.patient, int(args.n_seeds), Path(args.output_dir).resolve(), Path(args.data_root).resolve(), args.name)
    n_core, counts = core_label_counts(job.data_root, job.patient)
    if n_core == 0:
        export_zero(job, counts)
        print(f"{job.patient}: no tumour core (labels {counts}); all-zero prediction {job.prediction}")
        return 0
    install(args.dice)
    code = fit.main(
        [
            "fit",
            "--patient", job.patient,
            "--patient-root", str(job.data_root),
            "--session-labels", NO_SESSION_LABELS,
            "--sessions", PREOP_SESSION_ID,
            "--objective", "preop",
            "--no-sweep-init",
            "--n-seeds", str(job.n_seeds),
            "--output-dir", str(job.output_dir / FITS_DIR),
            "--name", job.name,
            "--popsize", str(POPSIZE),
            *rest,
        ]
    )
    if code == 0 and "--dry-run" not in rest and "--no-resolve" not in rest:
        export_fit(job)
        print(f"prediction: {job.prediction}\nparameters: {job.parameters}")
    return code


def job_of_fit_dir(fit_dir: Path) -> Job:
    """The job a fit directory <output>/fits/<name> belongs to."""
    spec = read_json(fit_dir / fit.SPEC_FILE)
    patient = spec["patient"]
    return Job(patient["patient"], int(spec["parametrisation"]["n_seeds"]), fit_dir.parent.parent, Path(patient["root"]), fit_dir.name)


def resolve_main(argv: Sequence[str]) -> int:
    """patient_cmaes_fit.py's resolve command on a fit directory of this script, then the export."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fit-dir", required=True)
    args, _rest = parser.parse_known_args(list(argv))
    install()
    code = fit.main(["resolve", *argv])
    if code == 0:
        job = job_of_fit_dir(Path(args.fit_dir).resolve())
        export_fit(job)
        print(f"prediction: {job.prediction}\nparameters: {job.parameters}")
    return code


# --- the queue ---


def job_environment() -> dict[str, str]:
    """The environment of a job (module docstring, Queue)."""
    environment = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    environment["NUMPY_MADVISE_HUGEPAGE"] = "0"
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def take_claim(job: Job) -> int | None:
    """An exclusive lock on the job's claim file (its descriptor), or None when another queue holds it."""
    job.claim.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(job.claim, os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def run_job(job: Job, gpu: str, fit_args: Sequence[str]) -> int:
    """Run (or continue, or only export) one job; the fit's log ends with EXIT_CODE=."""
    state = job.state()
    if state == "exported":
        return 0
    if state == "fitted":
        export_fit(job)
        return 0
    command = [
        sys.executable, str(Path(__file__).resolve()), "fit",
        "--patient", job.patient,
        "--n-seeds", str(job.n_seeds),
        "--output-dir", str(job.output_dir),
        "--data-root", str(job.data_root),
        "--gpus", gpu,
        *fit_args,
    ]
    if state == "interrupted":
        command.append("--resume")
    job.log.parent.mkdir(parents=True, exist_ok=True)
    with open(job.log, "a", encoding="utf-8") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.flush()
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=job_environment(), cwd=_ROOT, check=False).returncode
        log.write(f"EXIT_CODE={code}\n")
    return code


def run_queue(jobs: Sequence[Job], slots: Sequence[str], fit_args: Sequence[str]) -> int:
    """One thread per slot takes the next unclaimed job; the exit code is 1 if a job failed."""
    pending = list(jobs)
    results: dict[str, str] = {}
    lock = threading.Lock()

    def say(text: str) -> None:
        with lock:
            print(f"{datetime.now().isoformat(timespec='seconds')} {text}", flush=True)

    def slot(index: int, gpu: str) -> None:
        while True:
            with lock:
                if not pending:
                    return
                job = pending.pop(0)
            descriptor = take_claim(job)
            if descriptor is None:
                results[job.name] = "claimed by another queue"
                say(f"slot {index} (gpu {gpu}): {job.name} is claimed by another queue, skipped")
                continue
            start = time.monotonic()
            try:
                say(f"slot {index} (gpu {gpu}): start {job.name} ({job.state()}; log {job.log})")
                code = run_job(job, gpu, fit_args)
                outcome = f"exit {code}"
            except Exception as error:  # noqa: BLE001 - one job's failure must not end the slot
                outcome = f"error {type(error).__name__}: {error}"
            finally:
                os.close(descriptor)
            results[job.name] = f"{outcome}, {(time.monotonic() - start) / 3600.0:.2f} h"
            say(f"slot {index} (gpu {gpu}): end {job.name}: {results[job.name]}")

    threads = [threading.Thread(target=slot, args=(index, gpu)) for index, gpu in enumerate(slots)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failed = [name for name, result in results.items() if not result.startswith(("exit 0,", "claimed"))]
    skipped = [name for name, result in results.items() if result.startswith("claimed")]
    print(f"queue done: {len(results) - len(failed) - len(skipped)} ok, {len(skipped)} claimed by another queue, {len(failed)} failed")
    for name in failed:
        print(f"  FAILED {name}: {results[name]}")
    return 1 if failed else 0


def make_jobs(args: argparse.Namespace) -> list[Job]:
    """The jobs of --patients (default: every patient) and --n-seeds, one seed count after the other."""
    data_root, output_dir = Path(args.data_root).resolve(), Path(args.output_dir).resolve()
    known = all_patients(data_root)
    names = [p.strip() for p in args.patients.split(",") if p.strip()] or known
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise SystemExit(f"unknown patient(s) {unknown} under {data_root}.")
    return [Job(name, int(n), output_dir, data_root) for n in args.n_seeds.split(",") for name in names]


def survey(jobs: Sequence[Job], n_slots: int, verbose: bool) -> tuple[list[Job], dict[str, dict[str, int]]]:
    """
    Print the jobs' states and the estimate.

    Returns:
        The jobs to fit (not exported, with a tumour core) and the label
        counts of the patients without a core.
    """
    cores = {patient: core_label_counts(jobs[0].data_root, patient) for patient in dict.fromkeys(job.patient for job in jobs)}
    no_core = {patient: counts for patient, (n_core, counts) in cores.items() if n_core == 0}
    states = {job.name: ("no core" if job.patient in no_core else job.state()) for job in jobs}
    tally: dict[str, int] = {}
    for state in states.values():
        tally[state] = tally.get(state, 0) + 1
    print(f"{len(jobs)} job(s) in {jobs[0].output_dir}: " + ", ".join(f"{n} {state}" for state, n in sorted(tally.items())))
    for job in jobs:
        if verbose or states[job.name] in ("no core", "interrupted", "broken", "fitted"):
            print(f"  {job.name:<24} core {cores[job.patient][0]:>7} voxels  {states[job.name]}")
    remaining = [job for job in jobs if states[job.name] not in ("exported", "no core")]
    generations = int(fit.DEFAULT_GENERATIONS)
    hours = len(remaining) * REFERENCE_SECONDS_PER_EVALUATION * POPSIZE * (generations + 1) / 3600.0
    print(
        f"estimate for the {len(remaining)} job(s) to run: at most {hours:.0f} GPU-hours, about {hours / max(n_slots, 1):.0f} h on "
        f"{n_slots} slot(s) if a slot were a whole GPU (every fit run to {generations} generations of {POPSIZE} at "
        f"{REFERENCE_SECONDS_PER_EVALUATION} s per evaluation; the stop rule ends fits earlier, slots sharing a GPU are slower)"
    )
    return remaining, no_core


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patients", default="", help="comma-separated patients (default: every directory with a pre-op segmentation)")
    parser.add_argument("--n-seeds", default=str(DEFAULT_N_SEEDS), help=f"comma-separated seed counts, run in this order (default {DEFAULT_N_SEEDS})")
    _add_job_args(parser)


def queue_main(argv: Sequence[str], list_only: bool = False) -> int:
    """The queue and list subcommands (module docstring, Queue)."""
    parser = argparse.ArgumentParser(prog="predict_gbm_cmaes_fit.py queue", description="Run the pre-op fits on a few GPUs.")
    parser.add_argument("--gpus", required=not list_only, default="0", help="comma-separated device ids")
    parser.add_argument("--jobs-per-gpu", type=int, default=1, help="fits at a time per device (default 1)")
    parser.add_argument("--list", action="store_true", help="print the jobs and the estimate; start nothing")
    _add_selection_args(parser)
    args, fit_args = parser.parse_known_args(list(argv))
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus or args.jobs_per_gpu < 1:
        parser.error("--gpus must name a device and --jobs-per-gpu must be at least 1.")
    slots = [gpu for _ in range(args.jobs_per_gpu) for gpu in gpus]
    jobs = make_jobs(args)
    remaining, no_core = survey(jobs, len(slots), verbose=list_only or args.list)
    if list_only or args.list:
        return 0
    broken = [job.name for job in remaining if job.state() == "broken"]
    if broken:
        print(f"these fit directories exist without {fit.SPEC_FILE}; nothing was started, and they were not touched: {broken}")
        return 1
    for job in jobs:
        if job.patient in no_core and job.state() != "exported":
            export_zero(job, no_core[job.patient])
            print(f"{job.patient}: no tumour core; all-zero prediction {job.prediction}")
    if fit_args:
        print(f"passed on to every fit: {fit_args}")
    print(f"slots: {slots}")
    return run_queue(remaining, slots, fit_args)


def export_main(argv: Sequence[str]) -> int:
    """Write the predictions of every finished fit again, the all-zero ones, and the table per seed count."""
    parser = argparse.ArgumentParser(prog="predict_gbm_cmaes_fit.py export", description="Collect the predictions and the parameters.")
    _add_selection_args(parser)
    args = parser.parse_args(list(argv))
    jobs = make_jobs(args)
    missing = []
    for job in jobs:
        n_core, counts = core_label_counts(job.data_root, job.patient)
        if n_core == 0:
            export_zero(job, counts)
        elif (job.fit_dir / fit.BEST_DIR / fit.OBJECTIVE_FILE).is_file():
            export_fit(job)
        else:
            missing.append(job.name)
    for n in dict.fromkeys(job.n_seeds for job in jobs):
        path = jobs[0].output_dir / PREDICTIONS_DIR / f"fkpp_{n}seed_parameters.csv"
        print(f"{write_table([job for job in jobs if job.n_seeds == n], path)} patient(s) -> {path}")
    if missing:
        print(f"{len(missing)} job(s) without a finished fit: {missing}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"fit": fit_main, "resolve": resolve_main, "queue": queue_main, "export": export_main}
    if not argv or argv[0] not in (*commands, "list"):
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    if argv[0] == "list":
        return queue_main(argv[1:], list_only=True)
    return commands[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
