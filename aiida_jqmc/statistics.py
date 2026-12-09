"""Run-length estimates from finished calculations, for the caller to use or not.

These helpers compute numbers; they decide nothing. A caller (an AI agent or a
person) that wants an energy error bar of a given size can ask how many more
steps the central-limit scaling ``error ~ 1/sqrt(N)`` predicts, and then
extend the calculation with JqmcRestartWorkChain if it agrees with the
estimate. The scaling assumes that the binning already captures the
autocorrelation; check that the error bar is stable against the binning
before trusting it.
"""

# Copyright (C) 2024- Kosuke Nakano
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in
#   the documentation and/or other materials provided with the
#   distribution.
#
# * Neither the name of the jqmc project nor the names of its
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

import itertools
import math
import pathlib

from aiida import orm
from jqmc.output_json import merge_run, read_runs

from aiida_jqmc.calculations.jqmc import JOB_TYPES, results_filename

__all__ = (
    "MalformedOutputError",
    "NoRunRecordError",
    "additional_steps_for_target_error",
    "crossing",
    "energy_slope",
    "error_of_error",
    "extrapolation_error_factor",
    "job_results",
    "join_vmc_steps",
    "read_job_results",
    "retrieved_job_results",
    "run_jobs",
    "sampling_error_uncertainty",
    "steps_to_target_error",
    "vmc_indicators",
    "vmc_sampling_steps_for_target_error",
    "vmc_steps",
)


def additional_steps_for_target_error(
    accumulated_steps: int, warmup_steps: int, current_error: float, target_error: float
) -> int:
    """Additional measurements that bring ``current_error`` down to ``target_error``.

    Only the ``accumulated_steps - warmup_steps`` measurements after the warmup
    enter the estimate: ``N_needed = ceil(N_used * (current_error / target_error)**2)``.

    Returns:
        int: ``N_needed - N_used`` (0 when the target is already reached).
    """
    if target_error <= 0:
        raise ValueError(f"target_error must be positive, got {target_error}.")
    if not current_error > 0 or not math.isfinite(current_error):
        raise ValueError(f"current_error must be positive and finite, got {current_error}.")
    used = accumulated_steps - warmup_steps
    if used <= 0:
        raise ValueError(f"No measurement after the warmup ({accumulated_steps} steps, warmup {warmup_steps}).")
    if current_error <= target_error:
        return 0
    return math.ceil(used * (current_error / target_error) ** 2) - used


def steps_to_target_error(calculation: orm.ProcessNode, target_error: float) -> int:
    """Additional steps for a finished MCMC or LRDMC calculation (or its restart work chain).

    The counter and the energy error come from ``output_parameters`` of the last job (:func:`run_jobs`), the
    warmup from its input (jqmc's default when not given): an MCMC or LRDMC continuation restores the whole
    history of measurements, so the last job covers the whole run.

    Returns:
        int: Additional ``num_mcmc_steps`` to request when extending the calculation.
    """
    from jqmc.jqmc_miscs import cli_parameters

    job = run_jobs(calculation)[-1]
    results = job.outputs.output_parameters
    name = job.inputs.parameters["control"]["job_type"]
    job_type = JOB_TYPES[name]
    if job_type.warmup_key is None:
        raise ValueError(f"Only mcmc and lrdmc calculations have an energy error bar to target, got {name!r}.")
    section = job.inputs.parameters[name]
    warmup = section.get(job_type.warmup_key, cli_parameters[name][job_type.warmup_key])
    return additional_steps_for_target_error(results[job_type.counter_key], warmup, results["energy_error"], target_error)


def vmc_sampling_steps_for_target_error(calculation: orm.ProcessNode, target_error: float) -> int:
    """``num_mcmc_steps`` per optimization step for a target energy error of each VMC step.

    Uses the last optimization step of a finished VMC calculation (e.g. a short
    pilot): its sampling steps, warmup and energy error.

    Returns:
        int: The total ``num_mcmc_steps`` (warmup included) to give each step.
    """
    results = calculation.outputs.output_parameters
    if not JOB_TYPES[results["job_type"]].has_step_series or results["last_step"] is None:
        raise ValueError("A finished VMC calculation with at least one optimization step is required.")
    step = results["last_step"]
    # jqmc prints the sampling settings of every optimization step.
    steps = step["num_mcmc_steps"]
    warmup = step["num_mcmc_warmup_steps"]
    return steps + additional_steps_for_target_error(steps, warmup, step["energy_error"], target_error)


def energy_slope(energies: list[float], errors: list[float]) -> tuple[float, float]:
    """Weighted least-squares slope of the energy per optimization step, and its standard error.

    Model ``E_k = a + b k`` with weights ``1 / sigma_k**2``, as jqmc_workflow's plateau criterion uses it.

    Raises:
        ValueError: Fewer than two steps, or an error that is not finite and positive.
    """
    import numpy as np

    energy, sigma = np.asarray(energies, dtype=float), np.asarray(errors, dtype=float)
    if energy.size < 2:
        raise ValueError("At least two optimization steps are needed for a slope.")
    if not (np.isfinite(sigma) & (sigma > 0)).all():
        raise ValueError(f"Every energy error must be finite and positive, got {sigma.tolist()}.")
    w, k = 1.0 / sigma**2, np.arange(energy.size, dtype=float)
    s, sk, skk, se, ske = w.sum(), (w * k).sum(), (w * k * k).sum(), (w * energy).sum(), (w * k * energy).sum()
    delta = s * skk - sk**2
    return float((s * ske - sk * se) / delta), float(np.sqrt(s / delta))


class NoRunRecordError(Exception):
    """The results file of a jqmc job holds no run: it was not written, or is empty (jqmc stopped before it wrote the
    run record)."""


class MalformedOutputError(Exception):
    """The machine-readable output of a job is not the records of one run: a line is not a record, or the file holds
    the records of more than one run (e.g. two jobs ran in one job directory after a submission was repeated)."""


def read_job_results(folder: str | pathlib.Path, filename: str) -> dict:
    """The full results of one jqmc job, read from its results file ``filename`` in ``folder`` (e.g. a retrieved
    folder).

    The file holds the records of the job's run (jqmc's JSON Lines output); they are merged by jqmc's ``merge_run``.
    Unlike ``output_parameters``, the results include what grows with the run (for VMC, ``steps``: one record per
    optimization step), and the values are those jqmc wrote, NaN and infinity included. The key ``exception`` is
    added: the exception of the run's ``error`` record (``"TypeName: message"``), or None when the run has none.

    Args:
        folder: The directory holding the files of the job.
        filename: The name of the results file, :func:`aiida_jqmc.calculations.jqmc.results_filename`.

    Raises:
        NoRunRecordError: The file is missing or holds no record.
        MalformedOutputError: A line of the file is not a record, or the file holds more than one run: a job
            directory holds the records of one run only.
    """
    path = pathlib.Path(folder) / filename
    if not path.is_file():
        raise NoRunRecordError(f"{filename} was not written.")
    try:
        runs = read_runs(str(path))
    except (ValueError, KeyError, TypeError) as error:
        # jqmc's reader on a line that is not JSON (ValueError), not an object (TypeError) or has no `record` (KeyError).
        raise MalformedOutputError(f"{filename} has a line that is not a record ({type(error).__name__}: {error}).") from error
    if not runs:
        raise NoRunRecordError(f"{filename} holds no record.")
    if len(runs) > 1:
        raise MalformedOutputError(f"{filename} holds {len(runs)} runs, but the directory of one jqmc job holds one.")
    (records,) = runs
    results = merge_run(records)
    results["exception"] = records[-1]["exception"] if records[-1]["record"] == "error" else None
    return results


def retrieved_job_results(retrieved: orm.FolderData, filename: str) -> dict:
    """:func:`read_job_results` of the results file ``filename`` of the retrieved folder ``retrieved``; only that file
    is copied out of the repository."""
    if filename not in retrieved.base.repository.list_object_names():
        raise NoRunRecordError(f"{filename} was not retrieved.")
    with retrieved.base.repository.as_path(filename) as path:
        return read_job_results(path.parent, filename)


def job_results(calculation: orm.CalcJobNode) -> dict:
    """The full results of the JqmcCalculation ``calculation`` (also of one that failed: what jqmc wrote before it
    stopped), read from its retrieved results file (:func:`read_job_results`)."""
    return retrieved_job_results(calculation.outputs.retrieved, results_filename(calculation.inputs.parameters))


def run_jobs(node: orm.ProcessNode) -> list[orm.CalcJobNode]:
    """The jqmc jobs of one run, in the order they ran: a JqmcCalculation itself, or of a JqmcRestartWorkChain the
    jobs that finished successfully and its last job when that one failed after jqmc started its run (its
    ``output_parameters`` have a ``job_type``): the work chain stopped on it, and it continued the last successful
    job (or started the run). An earlier failed job is not part of the run: the job resubmitted after it ran its
    steps again.
    """
    if isinstance(node, orm.CalcJobNode):
        return [node]
    jobs = sorted((child for child in node.called if isinstance(child, orm.CalcJobNode)), key=lambda child: child.ctime)
    run = [job for job in jobs if job.is_finished_ok]
    if jobs and not jobs[-1].is_finished_ok and _started(jobs[-1]):
        run.append(jobs[-1])
    return run


def _started(job: orm.CalcJobNode) -> bool:
    """Whether jqmc started the run of the job ``job``: its ``output_parameters`` have a ``job_type``."""
    return "output_parameters" in job.outputs and job.outputs.output_parameters["job_type"] is not None


def join_vmc_steps(step_lists: list[list[dict]]) -> list[dict]:
    """The step records of one VMC run from those of its jobs (oldest first), joined by step number: step numbers
    are cumulative across restarts, and a step done again by a later job keeps the later record."""
    steps: dict = {}
    for records in step_lists:
        for step in records:
            steps[step["step"]] = step
    return [steps[number] for number in sorted(steps)]


def vmc_steps(node: orm.ProcessNode) -> list[dict]:
    """The records of every optimization step of a VMC run, read from its retrieved results files.

    ``output_parameters`` keeps only ``num_steps`` and ``last_step``; the retrieved files are stored with the
    calculation, so the step series is read when it is needed (``steps`` of :func:`job_results`, one dict per
    step, values as jqmc wrote them, NaN included).

    Args:
        node: A JqmcCalculation (also one that failed: the steps it recorded before it stopped), or a
            JqmcRestartWorkChain: then the jobs of its run (:func:`run_jobs`), joined by step number
            (:func:`join_vmc_steps`).

    Returns:
        list[dict]: The step records, ordered by step number.
    """
    step_lists = []
    for job in run_jobs(node):
        if not JOB_TYPES[job.inputs.parameters["control"]["job_type"]].has_step_series:
            raise ValueError(f"{job.process_label}<{job.pk}> is not a VMC calculation.")
        step_lists.append(job_results(job)["steps"])
    return join_vmc_steps(step_lists)


def vmc_indicators(calculations: list[orm.ProcessNode], window: int = 10) -> dict:
    """Numbers a caller can use to judge a VMC optimization, over its last ``window`` steps.

    ``calculations`` are VMC calculations (or their restart work chains) in
    order, e.g. an optimization and its continuations; their steps are joined.

    Returns:
        dict: ``steps`` (step numbers in the window), ``signal_to_noise_mean`` and
        ``signal_to_noise_last`` (largest generalized-force S/N of each step),
        ``energy_slope`` and ``energy_slope_error`` (Ha per step), and
        ``energy_last`` / ``energy_last_error``.
    """
    steps = []
    for calculation in calculations:
        steps.extend(vmc_steps(calculation))
    steps = [step for step in steps if step["energy"] is not None][-window:]
    if not steps:
        raise ValueError("No optimization step with an energy.")
    snr = [step["signal_to_noise_ratio"] for step in steps if step["signal_to_noise_ratio"] is not None]
    slope, slope_error = (
        energy_slope([s["energy"] for s in steps], [s["energy_error"] for s in steps]) if len(steps) >= 2 else (None, None)
    )
    return {
        "steps": [step["step"] for step in steps],
        "signal_to_noise_mean": sum(snr) / len(snr) if snr else None,
        "signal_to_noise_last": snr[-1] if snr else None,
        "energy_slope": slope,
        "energy_slope_error": slope_error,
        "energy_last": steps[-1]["energy"],
        "energy_last_error": steps[-1]["energy_error"],
    }


def error_of_error(error: float, num_blocks: int) -> float:
    """Statistical uncertainty of an error bar estimated from ``num_blocks`` blocks: ``sigma / sqrt(2 (b - 1))``.

    For independent, normally distributed block averages the relative uncertainty of the sample
    standard error is about ``1 / sqrt(2 (b - 1))``.
    """
    if num_blocks < 2:
        raise ValueError("At least two blocks are needed for an error bar.")
    return float(error) / math.sqrt(2.0 * (num_blocks - 1))


def sampling_error_uncertainty(sigma, output, job_type, parameters, mpi_processes, command=None, options=None):
    """Uncertainty of an energy standard error, including the unweighted polynomial intercept.

    The tool records the number of independent binned samples. Older outputs can use the
    explicit binning settings and walker layout of their producing calculation.
    """
    import numpy as np

    if not isinstance(sigma, (float, int)) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Missing or invalid statistical error")
    options = options or {}
    bins = output.get("num_binned_samples")
    if command == "lrdmc extrapolate-energy":
        counts = {item["num_binned_samples"] for item in output.get("checkpoints", [])}
        if len(counts) > 1:
            raise ValueError("Extrapolated checkpoints have different block counts and no per-spacing assignment")
        bins = next(iter(counts), None)
    if bins is None:
        key = "num_mcmc_bin_blocks" if job_type == "mcmc" else "num_gfmc_bin_blocks"
        bins = options.get("-b", options.get("--" + key)) if command else parameters.get(f"[{job_type}] {key}")
        if bins is None:
            raise ValueError("Missing independent block count for the accepted energy")
        if job_type == "mcmc":
            bins = int(bins) * parameters["[control] number_of_walkers"] * mpi_processes
    delta = error_of_error(sigma, int(bins))
    if command != "lrdmc extrapolate-energy" or sigma == 0:
        return delta
    points = [p for p in output.get("per_alat_results", []) if p.get("quantity", "E") == "E"]
    order = output.get("polynomial_order")
    if not isinstance(order, int) or order < 0 or len({p["alat"] for p in points}) < order + 1:
        raise ValueError("Missing distinct lattice spacings or fit order for the accepted extrapolation")
    design = np.vander([p["alat"] ** 2 for p in points], N=order + 1, increasing=True)
    terms = np.linalg.pinv(design)[0] * [p["energy_error"] for p in points]
    if not math.isclose(np.linalg.norm(terms), sigma, rel_tol=1e-6):
        raise ValueError("Reconstructed error disagrees with the accepted extrapolation")
    # Satterthwaite degrees of freedom for independent per-spacing variance estimates.
    return float(delta * np.sqrt(np.sum((terms / sigma) ** 4)))


def crossing(values: list[float], observed: list[float], target: float) -> float | None:
    """Where the piecewise-linear interpolation of ``observed(values)`` reaches ``target``.

    The points are sorted by value. Returns the value of the first crossing between two neighbouring
    points (an exact hit returns that point's value), or None when ``target`` is not bracketed.
    """
    points = sorted(zip(values, observed, strict=True))
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        if y0 == target:
            return float(x0)
        if (y0 - target) * (y1 - target) < 0:
            return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))
    if points and points[-1][1] == target:
        return float(points[-1][0])
    return None


def extrapolation_error_factor(lattice_spacings: list[float], polynomial_order: int) -> float:
    """Error bar of the ``a -> 0`` extrapolated value relative to the (equal) error bar of each point.

    The fit is ``E(a) = E_0 + E_2 a^2 + ... + E_{2p} a^{2p}`` (``p = polynomial_order``) by least squares
    with equal weights; the factor is ``sqrt([(X^T X)^{-1}]_{00})`` for the design matrix ``X``.
    """
    import numpy as np

    x = np.asarray(lattice_spacings, dtype=float) ** 2
    if x.size < polynomial_order + 1:
        raise ValueError(f"{polynomial_order + 1} lattice spacings are needed for order {polynomial_order}.")
    design = np.vstack([x**k for k in range(polynomial_order + 1)]).T
    return float(np.sqrt(np.linalg.inv(design.T @ design)[0, 0]))
