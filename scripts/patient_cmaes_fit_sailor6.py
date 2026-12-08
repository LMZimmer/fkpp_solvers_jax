"""
patient_cmaes_fit.py for the six SAILOR patients of the final selection
(sub-08, sub-09, sub-21, sub-22, sub-23, sub-24) on their corrected inputs
under INPUT_ROOT, plus a queue that runs the fits on a few GPUs.

Without a subcommand the script runs the queue, one fit per patient:

  python scripts/patient_cmaes_fit_sailor6.py --gpus 1,1 --list
  python scripts/patient_cmaes_fit_sailor6.py --gpus 1,1 --dry-run
  python scripts/patient_cmaes_fit_sailor6.py --gpus 1,1
  python scripts/patient_cmaes_fit_sailor6.py --gpus 1,1 --patients sub-08,sub-22 --n-seeds 1,2

The two rounds of the final selection (names <patient>_1seed_ratio and
<patient>_2seed):

  one seed, white-to-gray-matter diffusivity ratio fitted
    python scripts/patient_cmaes_fit_sailor6.py --gpus 1,1 --n-seeds 1 --suffix ratio \
        --search-space /home/home/lucas/projects/pde_solver_development/fisher_kpp_jax/search_spaces/patient_fit_search_space_diffusivity_ratio.json
  two seeds, ratio fixed (the default search space's 10)
    python scripts/patient_cmaes_fit_sailor6.py --gpus 6,6 --n-seeds 2

With a subcommand of patient_cmaes_fit.py it runs that command for one
patient:

  python scripts/patient_cmaes_fit_sailor6.py starts --patient sub-08
  python scripts/patient_cmaes_fit_sailor6.py fit --patient sub-08 --name sub-08_1seed --gpus 0
  python scripts/patient_cmaes_fit_sailor6.py resolve --fit-dir /mnt/Drive4/lucas/SAILOR/CMA-ES_SAILOR_6_final/sub-08_1seed --gpu 0

The fit itself is patient_cmaes_fit.py: this script injects the patient
defaults into the command line and hands over to patient_cmaes_fit.main.
Every option of patient_cmaes_fit.py works unchanged and given options
override the injected defaults (argparse keeps the last occurrence).

Inputs
------
INPUT_ROOT holds the patients in the standard layout
(<patient>/<session>/..., scripts/patient_sensitivity_analysis.py) with the
corrected segmentations, and the session labels of exactly these patients:

  processed data root   INPUT_ROOT
  session labels        INPUT_ROOT/session_labels.tsv
  sessions              the patient's rows of the session labels that have a
                        session folder under INPUT_ROOT/<patient>: the pre-op
                        session and every later one; all of them are the
                        objective's sessions. A row without a folder is left
                        out and reported (sub-22: ses-06 and ses-09 to
                        ses-11); a folder without a row is an error
  dose map              the layout's file, unless it holds negative values,
                        which the fit script and the solver refuse (sub-21 and
                        sub-23): the fit then reads a copy with the negative
                        values set to 0,
                        <output-dir>/CLIPPED_DOSE_DIR/<patient>/rt_dose_clipped.nii.gz
                        (patient_sensitivity_analysis.nonnegative_dose; the
                        patient's own file is not changed)

``PatientFiles`` replaces the fit script's ``patient_files`` so that such a
dose map is exchanged for its copy; the fit's spec.json and best/config.json
then name the copy. A fit that is continued (--resume) or re-solved (resolve)
reads the dose map its spec.json names, whatever made it, so resume or
resolve a fit of sub-21 or sub-23 through this script: patient_cmaes_fit.py
itself would read the layout's map and refuse it.

A new fit's files are checked by the fit script when it sets the fit up
(patient_sensitivity_analysis.check_patient_data: one grid and affine, known
labels, no cavity label before the resection, a finite nonnegative dose).
Before a fit is continued or re-solved, ``verify_fit_inputs`` loads the files
again and compares them with the fit's own spec.json: the patient record
(file paths, session labels and dates, cavity and dose sessions) and the data
checks (grid, affine, label counts per session before and after the cavity
correction, tissue ranges, dose range and nonzero count) must be the
recorded ones. A file changed since the fit was set up therefore stops the
command, naming what differs; nothing is continued on other inputs.

Defaults of a fit
-----------------
Injected: the inputs above; --no-sweep-init, so the one start is the fit
script's unit-cube centre (sub-24 has no sensitivity-analysis sweep, and of
the other five sweeps three ran on other sessions and one on other
segmentations; a given --init-from-sweep is used instead); --output-dir
OUTPUT_DIR; --popsize POPSIZE (the fit script's "auto" would give 4 members
on one worker). Everything else is the fit script's default: FKPPSolver, its
search space, --objective full, --loss core, one seed, and its stop rule: a
restart ends when the best loss so far has stalled and the search has
contracted, at the latest after --generations (200). The fit directory
receives DESIGN_FILE with the inputs it was set up on.

Queue
-----
One fit per patient and seed count (--n-seeds, default 1), named
<patient>_<n>seed[_<suffix>], one worker each, on the devices of --gpus: a device id
given twice takes two jobs at a time. Jobs run one seed count after the
other and within one the shortest horizon first. Options the queue does not
know are passed to every fit (--generations 50, --objective preop,
--preop-weight-factor 2, --search-space ...); they are checked against the
fit script's command line before anything starts. A round with other options
gets its own names with --suffix (<patient>_<n>seed_<suffix>, e.g. --suffix
ratio with the search space that fits the diffusivity ratio) or its own
--output-dir; without either the names do not tell rounds apart. Every
patient's inputs are loaded and checked before the first job starts
(``check_inputs``), so a data problem stops the queue before any solve.

The queue itself is patient_cmaes_fit_respond.run_queue. A job's log is
<output-dir>/<name>.log and ends with EXIT_CODE=; its environment drops
LD_LIBRARY_PATH (a JAX CPU fallback otherwise) and sets
NUMPY_MADVISE_HUGEPAGE=0. Started again with the same options, the queue
skips finished fits (summary.json and best/ exist) and continues interrupted
ones with --resume. A fit directory without spec.json stops the queue before
any job starts and is not touched. A failed job does not stop the others, is
never retried within a run, and makes the queue exit with 1. --dry-run
evaluates each start once under <name>_dryrun; those names are not skipped or
resumed, so an existing one stops the queue in the same way: remove it before
repeating the dry run. --list prints the jobs with their command lines and
starts nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import patient_cmaes_fit  # noqa: E402
from patient_cmaes_fit_respond import FIT_COMMANDS, fit_dir_of, run_queue  # noqa: E402
from patient_sensitivity_analysis import (  # noqa: E402
    DOSE_CLIPPED_FILE,
    LABEL_PREOP,
    PatientData,
    Session,
    check_patient_data,
    nonnegative_dose,
    patient_files,
    read_session_labels,
    select_sessions,
)
from sensitivity_analysis import read_json  # noqa: E402

PATIENTS: tuple[str, ...] = ("sub-08", "sub-09", "sub-21", "sub-22", "sub-23", "sub-24")  # the queue's default
INPUT_ROOT = Path("/mnt/Drive4/lucas/SAILOR/SAILOR_6_final")  # the patients' folders, corrected segmentations
SESSION_LABELS = INPUT_ROOT / "session_labels.tsv"
SESSION_FOLDERS = "ses-*"  # a patient's session folders under INPUT_ROOT/<patient>
OUTPUT_DIR = Path("/mnt/Drive4/lucas/SAILOR/CMA-ES_SAILOR_6_final")
CLIPPED_DOSE_DIR = "clipped_dose"  # under the output directory: <patient>/DOSE_CLIPPED_FILE (``clipped_dose``)
DESIGN_FILE = "sailor6_design.json"
POPSIZE = 12  # the value of the RESPOND fits

ABSENT = "<absent>"  # a record entry only one side has (``record_differences``)
QUEUE_SETS: tuple[str, ...] = ("--patient", "--name", "--resume", "--fit-dir", "--gpu")  # not to be passed through the queue


# --- the inputs of a patient ---


@dataclass(frozen=True)
class PatientInputs:
    """
    A patient's inputs under INPUT_ROOT (module docstring, Inputs).

    Attributes:
        patient: The subject id, "sub-08".
        root: The processed data root.
        session_labels: The session-labels tsv.
        sessions: The sessions of the fit, the pre-op one first, then by date.
        without_folder: The ids of the patient's tsv rows that have no
            session folder and are left out.
    """

    patient: str
    root: Path
    session_labels: Path
    sessions: tuple[Session, ...]
    without_folder: tuple[str, ...]

    @property
    def session_ids(self) -> tuple[str, ...]:
        """The session ids, the pre-op one first."""
        return tuple(s.id for s in self.sessions)

    @property
    def horizon_days(self) -> int:
        """The last session's day after the pre-op scan."""
        return (self.sessions[-1].date - self.sessions[0].date).days


def load_inputs(patient: str) -> PatientInputs:
    """
    The patient's inputs: its rows of the session labels that have a
    session folder. No volume is loaded.

    Raises:
        FileNotFoundError: No folder of the patient, or none of its pre-op session.
        ValueError: A session folder without a tsv row; the sessions do not
            make a design (``select_sessions``).
    """
    folder = INPUT_ROOT / patient
    if not folder.is_dir():
        raise FileNotFoundError(f"no folder of {patient} under {INPUT_ROOT} (the queue's patients are {list(PATIENTS)}).")
    rows = read_session_labels(SESSION_LABELS, patient)
    folders = sorted(p.name for p in folder.glob(SESSION_FOLDERS) if p.is_dir())
    unlabelled = sorted(set(folders) - {s.id for s in rows})
    if unlabelled:
        raise ValueError(f"{folder}: the session folder(s) {unlabelled} have no row in {SESSION_LABELS}.")
    preops = [s.id for s in rows if s.label == LABEL_PREOP]
    if len(preops) == 1 and preops[0] not in folders:
        raise FileNotFoundError(f"{folder}: no folder of the pre-op session {preops[0]}.")
    sessions = select_sessions(rows, [s.id for s in rows if s.id in folders and s.label != LABEL_PREOP])
    return PatientInputs(
        patient=patient,
        root=INPUT_ROOT,
        session_labels=SESSION_LABELS,
        sessions=tuple(sessions),
        without_folder=tuple(s.id for s in rows if s.id not in folders),
    )


def clipped_dose(data: PatientData, directory: Path) -> tuple[PatientData, dict[str, Any] | None]:
    """
    The patient's files with a dose map free of negative values
    (patient_sensitivity_analysis.nonnegative_dose): a map that holds some
    is exchanged for the copy ``directory``/<patient>/DOSE_CLIPPED_FILE with
    every negative value set to 0. The copy is made when it is not there
    (written under another name first and then renamed, so that fits
    starting at the same time never read half a file); one that is there
    must hold exactly the clipped values of the patient's map.

    Returns:
        The data and the record of the clipping (the source file, the copy,
        the voxel counts and the range before the clipping), None when the
        map has no negative value and is kept.

    Raises:
        RuntimeError: The copy that is there differs from the clipped map
            (the patient's dose map changed since the copy was made).
    """
    if float(np.asarray(nib.load(str(data.dose)).dataobj).min()) >= 0:
        return data, None
    target = Path(directory).resolve() / data.patient / DOSE_CLIPPED_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nonnegative_dose warns of its copy; the record below says the same
        fresh, record = nonnegative_dose(data, scratch)
        if record is None:
            return data, None
        if target.is_file():
            if not np.array_equal(np.asarray(nib.load(str(fresh.dose)).dataobj), np.asarray(nib.load(str(target)).dataobj)):
                raise RuntimeError(
                    f"{target} is not {data.dose} with its negative values set to 0: the dose map changed since the copy "
                    "was made. Fits set up on the copy read it; remove it only when none of them is to be continued."
                )
        else:
            os.replace(fresh.dose, target)
    record = {
        **record,
        "rule": "negative dose values set to 0 in a copy next to the fit directories; the source file is not changed",
        "file": str(target),
    }
    return replace(data, dose=target), record


@dataclass
class PatientFiles:
    """
    patient_sensitivity_analysis.patient_files with a dose map the solver
    takes (module docstring, Inputs): a new fit's map is exchanged for its
    clipped copy under ``dose_dir`` when it holds negative values
    (``clipped_dose``); with ``recorded_dose``, the dose map in an existing
    fit's spec.json, that file is the dose map.

    Attributes:
        dose_dir: Where clipped copies are kept.
        recorded_dose: The dose map of an existing fit, None for a new one.
        dose_clipping: The clipping record of the last call, None when the
            layout's map was kept or the recorded one was taken.
    """

    dose_dir: Path
    recorded_dose: Path | None = None
    dose_clipping: dict[str, Any] | None = None

    def __call__(self, root: str | Path, patient: str, sessions: Sequence[Session]) -> PatientData:
        data = patient_files(root, patient, sessions)
        if self.recorded_dose is None:
            data, self.dose_clipping = clipped_dose(data, self.dose_dir)
            return data
        if not self.recorded_dose.is_file():
            raise FileNotFoundError(f"the dose map the fit was set up on is not found: {self.recorded_dose}")
        return replace(data, dose=self.recorded_dose)


def record_differences(now: Any, recorded: Any, where: str = "") -> list[str]:
    """The entries in which two JSON records differ, as '<path>: now ..., recorded ...'."""
    if isinstance(now, dict) and isinstance(recorded, dict):
        return [
            difference
            for key in sorted(now.keys() | recorded.keys())
            for difference in record_differences(now.get(key, ABSENT), recorded.get(key, ABSENT), f"{where}/{key}")
        ]
    return [] if now == recorded else [f"{where}: now {now!r}, recorded {recorded!r}"]


def check_inputs(inputs: PatientInputs, dose_dir: Path) -> None:
    """
    Load a patient's files and run the fit script's data checks on them
    (check_patient_data raises on a problem), making the clipped copy of
    the dose map where one is needed. One line is printed.
    """
    files = PatientFiles(dose_dir)
    data = files(inputs.root, inputs.patient, inputs.sessions)
    with contextlib.redirect_stdout(io.StringIO()):  # the fit script prints the same table when it sets the fit up
        check_patient_data(data)
    clipped = "" if files.dose_clipping is None else f" ({files.dose_clipping['n_negative']} negative voxels set to 0 in this copy)"
    print(
        f"inputs of {inputs.patient}: {len(inputs.sessions)} sessions {inputs.session_ids[0]}..{inputs.session_ids[-1]} under {inputs.root}, "
        f"dose map {data.dose}{clipped}; the data checks pass",
        flush=True,
    )


def verify_fit_inputs(fit_dir: Path, spec: dict[str, Any], files: PatientFiles) -> None:
    """
    Load the input files of an existing fit and compare them with its
    spec.json (module docstring, Inputs).

    Raises:
        RuntimeError: The files no longer give the fit's patient record or
            data checks, naming the entries that differ.
    """
    record = spec["patient"]
    rows = read_session_labels(spec["session_labels"], record["patient"])
    sessions = select_sessions(rows, [s["id"] for s in record["sessions"][1:]])
    data = files(record["root"], record["patient"], sessions)
    with contextlib.redirect_stdout(io.StringIO()):
        checks = check_patient_data(data)
    now = json.loads(json.dumps({"patient": data.record(), "data_checks": checks}))
    differences = record_differences(now, {"patient": record, "data_checks": spec["data_checks"]})
    if differences:
        raise RuntimeError(
            f"the inputs of {record['patient']} are no longer those {fit_dir} was set up on (created {spec.get('created')}); "
            f"{len(differences)} entr{'y differs' if len(differences) == 1 else 'ies differ'}:\n  " + "\n  ".join(differences)
        )
    print(f"inputs of {record['patient']}: the files give the records of {fit_dir / 'spec.json'}", flush=True)


# --- the record and the command line of one fit ---


def design_record(spec: dict[str, Any], dose_clipping: dict[str, Any] | None) -> dict[str, Any]:
    """The DESIGN_FILE of a fit set up here, from the fit's spec.json."""
    record = spec["patient"]
    return {
        "script": Path(__file__).name,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patient": record["patient"],
        "inputs": (
            f"the patient's rows of the session labels that have a session folder under the data root (default {INPUT_ROOT}, "
            "the final six-patient selection with the corrected segmentations)"
        ),
        "patient_root": record["root"],
        "session_labels": spec["session_labels"],
        "sessions": [s["id"] for s in record["sessions"]],
        "dose": record["dose"],
        "dose_clipping": dose_clipping,
        "inputs_check": (
            "before the fit is continued or re-solved through the script, the files must give this fit's patient record and "
            "data checks (file paths, session labels and dates, grid, affine, label counts, tissue ranges, dose range)"
        ),
        "starts": "the unit-cube centre (--no-sweep-init) unless given otherwise (starts.json)",
        "notes": "see the module docstring of the script",
    }


def patient_of(argv: Sequence[str]) -> str:
    """The patient of a starts or fit command line."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--patient", default=None)
    args, _rest = parser.parse_known_args(list(argv[1:]))
    if args.patient is None:
        raise SystemExit(f"{argv[0]} needs --patient; the queue's patients are {list(PATIENTS)}.")
    return args.patient


def inject_defaults(argv: Sequence[str], inputs: PatientInputs) -> list[str]:
    """The argv with the patient defaults inserted after the subcommand (given options come later and win)."""
    command = argv[0]
    defaults: list[str] = []
    if command in ("starts", "fit"):
        defaults += [
            "--patient-root", str(inputs.root),
            "--session-labels", str(inputs.session_labels),
            "--sessions", ",".join(inputs.session_ids),
        ]
        if not any(option.split("=")[0] == "--init-from-sweep" for option in argv[1:]):
            defaults.append("--no-sweep-init")
    if command == "fit":
        defaults += ["--output-dir", str(OUTPUT_DIR), "--popsize", str(POPSIZE)]
    return [command, *defaults, *argv[1:]]


def run_one_fit(argv: Sequence[str]) -> int:
    """A starts, fit or resolve command of one patient."""
    argv = list(argv)
    if "-h" in argv or "--help" in argv:
        return patient_cmaes_fit.main(argv)
    command = argv[0]
    if command != "resolve":
        argv = inject_defaults(argv, load_inputs(patient_of(argv)))
    args = patient_cmaes_fit.build_parser().parse_args(argv)
    fit_dir = fit_dir_of(argv)
    existing = Path(args.fit_dir).resolve() if command == "resolve" else fit_dir if command == "fit" and args.resume else None
    files: PatientFiles | None = None
    if existing is not None:
        # A fit that exists: the dose map and the records of its spec.json.
        if not (existing / "spec.json").is_file():
            raise FileNotFoundError(f"{existing / 'spec.json'} not found: nothing to continue or re-solve.")
        spec = read_json(existing / "spec.json")
        files = PatientFiles(existing.parent / CLIPPED_DOSE_DIR, Path(spec["patient"]["dose"]))
        verify_fit_inputs(existing, spec, files)
    elif fit_dir is not None:
        files = PatientFiles(fit_dir.parent / CLIPPED_DOSE_DIR)
    if files is not None:  # starts reads no dose map and writes nothing
        patient_cmaes_fit.patient_files = files  # looked up in the fit script's namespace (build_problem)
    try:
        return patient_cmaes_fit.main(argv)
    finally:
        # The record of a fit set up here; an existing one is kept.
        if existing is None and fit_dir is not None and (fit_dir / "spec.json").is_file() and not (fit_dir / DESIGN_FILE).exists():
            record = design_record(read_json(fit_dir / "spec.json"), files.dose_clipping)
            (fit_dir / DESIGN_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"design record: {fit_dir / DESIGN_FILE}")


# --- the queue ---


@dataclass(frozen=True)
class Job:
    """One fit of the queue (the attributes patient_cmaes_fit_respond.run_queue reads: name, log, output_dir, command)."""

    inputs: PatientInputs
    n_seeds: int
    output_dir: Path
    dry_run: bool
    extra: tuple[str, ...]
    suffix: str = ""

    @property
    def name(self) -> str:
        suffix = f"_{self.suffix}" if self.suffix else ""
        return f"{self.inputs.patient}_{self.n_seeds}seed{suffix}" + ("_dryrun" if self.dry_run else "")

    @property
    def fit_dir(self) -> Path:
        return self.output_dir / self.name

    @property
    def log(self) -> Path:
        return self.output_dir / f"{self.name}.log"

    def state(self) -> str:
        """new, finished, interrupted or broken (module docstring, Queue)."""
        if not self.fit_dir.exists():
            return "new"
        if self.dry_run:
            return "broken"
        if (self.fit_dir / "summary.json").is_file() and (self.fit_dir / "best").is_dir():
            return "finished"
        return "interrupted" if (self.fit_dir / "spec.json").is_file() else "broken"

    def command(self, gpu: str) -> list[str]:
        command = [
            sys.executable, str(Path(__file__).resolve()), "fit",
            "--patient", self.inputs.patient,
            "--name", self.name,
            "--n-seeds", str(self.n_seeds),
            "--output-dir", str(self.output_dir),
            "--gpus", gpu,
            *self.extra,
        ]
        if self.dry_run:
            command.append("--dry-run")
        elif self.state() == "interrupted":
            command.append("--resume")
        return command


def queue_main(argv: Sequence[str]) -> int:
    """The queue (module docstring, Queue)."""
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name,
        description=(
            "Run the CMA-ES fits of the six SAILOR patients of the final selection on a few GPUs. Options not listed here are "
            "passed to every fit (patient_cmaes_fit.py fit). With a first argument starts, fit or resolve the script runs "
            "that command of patient_cmaes_fit.py for one --patient instead."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--gpus", required=True, help="comma-separated device ids, one job at a time per entry (an id given twice takes two jobs)")
    parser.add_argument("--patients", default=",".join(PATIENTS), help=f"comma-separated patients (default {','.join(PATIENTS)})")
    parser.add_argument("--n-seeds", default="1", help="comma-separated seed counts, run in this order (default 1)")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help=f"the fit directories and logs (default {OUTPUT_DIR})")
    parser.add_argument("--suffix", default="", help="appended to the names, <patient>_<n>seed_<suffix>, to tell a round with other options apart")
    parser.add_argument("--dry-run", action="store_true", help="evaluate each start once under <name>_dryrun")
    parser.add_argument("--list", action="store_true", help="print the jobs and their command lines; start nothing")
    args, extra = parser.parse_known_args(list(argv))

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        parser.error("--gpus names no device.")
    reserved = [option for option in extra if option.split("=")[0] in QUEUE_SETS]
    if reserved:
        parser.error(f"{reserved} cannot be passed through the queue, which sets them per job (patients: --patients).")
    patients = [p.strip() for p in args.patients.split(",") if p.strip()]
    seed_counts = [int(n) for n in args.n_seeds.split(",")]
    inputs = sorted((load_inputs(patient) for patient in dict.fromkeys(patients)), key=lambda i: (i.horizon_days, i.patient))
    output_dir = Path(args.output_dir).resolve()
    jobs = [
        Job(patient_inputs, n, output_dir, bool(args.dry_run), tuple(extra), args.suffix.strip("_"))
        for n in seed_counts
        for patient_inputs in inputs
    ]
    for job in jobs:  # the fit script's parser refuses an option it does not know, before anything starts
        patient_cmaes_fit.build_parser().parse_args(inject_defaults(job.command(gpus[0])[2:], job.inputs))

    states = {job.name: job.state() for job in jobs}
    print(f"{len(jobs)} job(s) on {gpus}, inputs under {INPUT_ROOT}, fits under {output_dir}")
    for job in jobs:
        print(f"  {job.name:<20} horizon {job.inputs.horizon_days:>4} d  sessions {len(job.inputs.sessions):>3}  {states[job.name]}")
    for patient_inputs in inputs:
        if patient_inputs.without_folder:
            print(f"  {patient_inputs.patient}: no session folder for the tsv rows {list(patient_inputs.without_folder)}; they are left out")
    remaining = [job for job in jobs if states[job.name] != "finished"]
    if args.list:
        for job in remaining:
            print(f"$ {shlex.join(job.command('<gpu>'))}")
        return 0

    broken = [job.name for job in remaining if states[job.name] == "broken"]
    if broken:
        print(f"these fit directories exist but cannot be continued; nothing was started, and they were not touched: {broken}")
        return 1
    for patient_inputs in inputs:
        if any(job.inputs is patient_inputs for job in remaining):
            check_inputs(patient_inputs, output_dir / CLIPPED_DOSE_DIR)
    return run_queue(remaining, gpus)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in FIT_COMMANDS:
        return run_one_fit(argv)
    return queue_main(argv)


if __name__ == "__main__":
    sys.exit(main())
