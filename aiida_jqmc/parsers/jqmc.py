"""Parser for :class:`aiida_jqmc.calculations.jqmc.JqmcCalculation`.

jqmc writes its results as JSON Lines (``jqmc_output.jsonl``, or the file of MPI rank 0 with a per-rank
verbosity); :func:`aiida_jqmc.statistics.read_job_results` reads the file of the job. This module maps the
results onto AiiDA outputs and exit codes; it parses no text. It reports what jqmc wrote and does not judge
whether the values are physically sensible.

``output_parameters`` (a Dict, stored in the database) holds what workflows, queries
and later calculations use: the results, counters, settings, warnings and the run's
environment, and nothing that grows with the number of optimization steps. The results file
is retrieved and stored, so every value it holds can be read again: the records of every
optimization step are returned by :func:`aiida_jqmc.statistics.vmc_steps`.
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

import math
import pathlib

from aiida import orm
from aiida.engine import ExitCode
from aiida.parsers import Parser

from aiida_jqmc.calculations.jqmc import (
    JOB_TYPES,
    JobType,
    JqmcCalculation,
    is_twist_run,
    log_filename,
    results_filename,
)
from aiida_jqmc.statistics import MalformedOutputError, NoRunRecordError, retrieved_job_results

__all__ = (
    "JqmcParser",
    "add_plugin_fields",
    "finite_or_none",
    "is_empty",
    "output_parameters",
    "without_step_series",
)

# The final results whose NaN or infinite value makes the run ERROR_NON_FINITE_RESULT.
_FINAL_RESULTS = ("energy", "energy_error", "variance", "variance_error")


def finite_or_none(value, path: str, replaced: list[str]):
    """``value`` with every NaN or infinite float replaced by None (AiiDA cannot store them); ``replaced`` collects
    the paths, e.g. ``energy`` or ``last_step.energy``."""
    if isinstance(value, float) and not math.isfinite(value):
        replaced.append(path)
        return None
    if isinstance(value, dict):
        return {key: finite_or_none(item, f"{path}.{key}" if path else str(key), replaced) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_none(item, f"{path}.{i}", replaced) for i, item in enumerate(value)]
    return value


def without_step_series(results: dict) -> dict:
    """The results of a job type with a step series (VMC) without what grows with the number of steps: ``steps``
    (one record per optimization step) is replaced by ``num_steps`` and ``last_step`` (the last record, or None), and
    ``environment.memory`` keeps the entries printed before the first optimization step: every later ``[memory]``
    line is also in the record of its step (the last step also takes those printed after the loop)."""
    steps = results.pop("steps")
    results["num_steps"] = len(steps)
    results["last_step"] = steps[-1] if steps else None
    memory = results["environment"]["memory"]
    results["environment"]["memory"] = memory[: len(memory) - sum(len(step["memory"]) for step in steps)]
    return results


def add_plugin_fields(results: dict) -> dict:
    """What the plugin adds to results to store them as ``output_parameters``: ``non_finite_values``, the NaN or
    infinite values replaced by None so that AiiDA can store the dict."""
    replaced: list[str] = []
    results = finite_or_none(results, "", replaced)
    results["non_finite_values"] = replaced
    return results


def output_parameters(results: dict) -> dict:
    """The ``output_parameters`` stored for the results of a job read by
    :func:`aiida_jqmc.statistics.read_job_results`: without what grows with the run (:func:`without_step_series`,
    for results with a step series: ``steps``, VMC) and with the plugin's fields (:func:`add_plugin_fields`).

    A run that stopped before jqmc accepted its input (``job_type`` None) has no step series, whatever the job type
    of its input."""
    if "steps" in results:
        results = without_step_series(results)
    return add_plugin_fields(results)


def is_empty(parser: Parser, name: str) -> bool:
    """Whether the retrieved file ``name`` is missing or empty."""
    repository = parser.retrieved.base.repository
    if name not in repository.list_object_names():
        return True
    with repository.open(name, "rb") as handle:
        return not handle.read(1)


class JqmcParser(Parser):
    """Turn the results file of jqmc into ``output_parameters`` (and for VMC ``output_hamiltonian`` and
    ``output_hamiltonians``).

    For VMC, ``output_parameters`` has ``num_steps`` and ``last_step`` instead of the records of every
    optimization step; :func:`aiida_jqmc.statistics.vmc_steps` reads those from the retrieved results file.
    Both are stored whatever the exit status, and so is every Hamiltonian dump retrieved: the caller can roll a
    failed optimization back to an earlier step.
    """

    def parse(self, retrieved_temporary_folder: str | None = None, **kwargs) -> ExitCode | None:
        """Parse the retrieved files."""
        stdout = self.node.get_option("output_filename")
        if stdout not in self.retrieved.base.repository.list_object_names():
            return self.exit_codes.ERROR_OUTPUT_STDOUT_MISSING
        parameters = self.node.inputs.parameters
        try:
            results = retrieved_job_results(self.retrieved, results_filename(parameters))
        except NoRunRecordError:
            return self._failure(None, None)
        except MalformedOutputError as error:
            return self.exit_codes.ERROR_OUTPUT_MALFORMED.format(message=str(error))

        # The job type of the input: a run that fails before jqmc accepted it has none in its record.
        job_type = JOB_TYPES[parameters["control"]["job_type"]]
        # The Hamiltonian each VMC step dumped, by the step jqmc recorded it in (a step record is written once the
        # step is over, so also a killed run lists the dumps of its completed steps).
        dumps = {step["step"]: step["dumped_hamiltonian"] for step in results.get("steps", []) if step["dumped_hamiltonian"]}
        results = output_parameters(results)
        self.out("output_parameters", orm.Dict(results))
        stored = self._attach_hamiltonians(dumps, retrieved_temporary_folder)

        if not results["program_ended"]:
            return self._failure(results, job_type)

        if is_twist_run(self.node.inputs):
            # A twist-averaged run writes one checkpoint per twist and does not log it.
            # A twist stopped on another rank is listed in incomplete_twists only.
            if results["stopped_by_max_time"] or results["incomplete_twists"]:
                return self.exit_codes.ERROR_TWIST_STOPPED_EARLY
            if job_type.twist_average_result and results["twist_average"] is None:
                return self.exit_codes.ERROR_TWIST_RESULT_MISSING
        elif results["restart_checkpoint"] != JqmcCalculation._CHECKPOINT_FILE:
            return self.exit_codes.ERROR_NO_CHECKPOINT

        if job_type.writes_hamiltonians:
            # The last dump is retrieved, every one with `all_hamiltonians`.
            required = set(dumps) if self.node.get_option("all_hamiltonians") else {max(dumps, default=None)}
            if not dumps or not required <= set(stored):
                return self.exit_codes.ERROR_OUTPUT_HAMILTONIAN_MISSING

        if set(_FINAL_RESULTS) & set(results["non_finite_values"]):
            return self.exit_codes.ERROR_NON_FINITE_RESULT

        # jqmc ended and wrote its checkpoint: that is a success even when the scheduler reported a failure
        # afterwards (e.g. the wall time or an out-of-memory event during MPI/JAX teardown).
        return ExitCode(0)

    def _failure(self, results: dict | None, job_type: JobType | None) -> ExitCode | None:
        """The exit code of a run of ``job_type`` that did not end: ``results`` are its stored ``output_parameters``,
        None when the results file holds no run record (then ``job_type`` is not needed).

        A run that reported an exception (its ``error`` record) fails with it: ``ERROR_INVALID_INPUT`` when the
        exception stopped it before it sampled, i.e. before jqmc accepted its input (``job_type`` None: jqmc
        writes a run of no job type for an error before the run starts) or before it counted a step (its counter is
        None: jqmc validates its input before it samples), whatever the type of the exception; otherwise
        ``ERROR_JQMC_EXCEPTION``. A run without one keeps the verdict the scheduler set on the node before the
        parser ran (None, e.g. ``ERROR_SCHEDULER_OUT_OF_WALLTIME``); otherwise it is ``ERROR_NOT_STARTED`` when the
        results file holds no run and the text log of MPI rank 0 (:func:`~aiida_jqmc.calculations.jqmc.log_filename`)
        is missing or empty (jqmc printed nothing), ``ERROR_NO_RUN_RECORD`` when the results file holds no run but
        jqmc printed its log, and ``ERROR_RUN_INCOMPLETE`` when the run has neither an end nor an error record.
        """
        exception = None if results is None else results["exception"]
        if exception is not None:
            if results["job_type"] is None or results[job_type.counter_key] is None:
                return self.exit_codes.ERROR_INVALID_INPUT.format(message=exception)
            return self.exit_codes.ERROR_JQMC_EXCEPTION.format(message=exception)
        if self.node.exit_status:
            return None
        if results is None:
            log = log_filename(self.node.inputs.parameters, self.node.get_option("output_filename"))
            return self.exit_codes.ERROR_NOT_STARTED if is_empty(self, log) else self.exit_codes.ERROR_NO_RUN_RECORD
        return self.exit_codes.ERROR_RUN_INCOMPLETE

    def _attach_hamiltonians(self, dumps: dict[int, str], folder: str | None) -> list[int]:
        """Store every Hamiltonian of ``dumps`` (step -> file name) retrieved into ``folder`` as
        ``output_hamiltonians.step_<N>``, and the last dump, when it was retrieved, also as ``output_hamiltonian``
        under its own name, whatever the exit status; return the steps stored.

        By default only the last dump jqmc reported in its text log is retrieved (the job script links it into a
        directory of its own), every dump with ``all_hamiltonians``. Which dump is good is not judged here.
        """
        paths = {step: pathlib.Path(folder, name) for step, name in dumps.items()}
        stored = {step: path for step, path in paths.items() if path.is_file()}
        for step, path in stored.items():
            self.out(f"output_hamiltonians.step_{step}", orm.SinglefileData(path))
        last = max(dumps, default=None)
        if last in stored:
            # A node has one creator link, so the last dump is stored again.
            self.out("output_hamiltonian", orm.SinglefileData(stored[last]))
        return list(stored)
