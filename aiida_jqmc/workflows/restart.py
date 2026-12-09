"""Run one jqmc calculation to completion, across as many jobs as needed."""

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

import copy

from aiida import orm
from aiida.common import AttributeDict
from aiida.engine import BaseRestartWorkChain, ProcessHandlerReport, process_handler, while_
from jqmc.jqmc_miscs import cli_parameters

from aiida_jqmc.calculations.jqmc import JOB_TYPES, JqmcCalculation, is_twist_run, max_time_margin
from aiida_jqmc.statistics import run_jobs

__all__ = ("JqmcRestartWorkChain", "without_frozen_keys")


def without_frozen_keys(parameters: dict, job_type: str) -> dict:
    """``parameters`` without the keys that jqmc restores from the checkpoint on restart.

    jqmc rejects a frozen key whose value differs from the checkpoint, and some of
    them change during a run (e.g. ``E_scf`` of lrdmc-bra). They were applied by
    the first job of the chain, so the continuation jobs leave them out.
    """
    for section in ("control", job_type):
        policy = cli_parameters[f"{section}_restart_policy"]
        for key in [key for key in parameters[section] if policy.get(key) == "frozen"]:
            del parameters[section][key]
    return parameters


def _counter(node: orm.CalcJobNode) -> int | None:
    """Cumulative step counter of a JqmcCalculation that finished successfully (None when jqmc printed none)."""
    job_type = node.inputs.parameters["control"]["job_type"]
    return node.outputs.output_parameters[JOB_TYPES[job_type].counter_key]


class JqmcRestartWorkChain(BaseRestartWorkChain):
    """Run a JqmcCalculation until the requested number of steps is done.

    The ``jqmc.parameters`` input describes the *whole* calculation, exactly as for
    a single uninterrupted jqmc run: ``num_mcmc_steps`` (mcmc, lrdmc) or
    ``num_opt_steps`` (vmc) is the number of steps to perform in this work chain,
    counted on top of the parent checkpoint when ``jqmc.parent_folder`` is given.

    The work chain makes execution decisions only. Every physical or statistical
    parameter is passed to each job unchanged. It

    * continues from the latest checkpoint when a job stops on ``max_time``,
    * resubmits from the last good checkpoint when a job was cut off before
      jqmc ended (wall time, node failure), and then doubles ``max_time_margin``,
    * resubmits once, unchanged, a job whose results file holds no run record although jqmc printed its log
      (``ERROR_NO_RUN_RECORD``, e.g. killed before jqmc wrote it); a second one in a row ends the work chain with
      that exit code,
    * and stops on anything else (invalid input, exceptions in jqmc, NaN, a results file that is not the records of
      one run, ...),
      leaving the decision to the caller.

    The outputs are those of the last job (:meth:`get_outputs`), also when the work chain stops on a failure (then
    those of the failed job): an MCMC or LRDMC continuation restores the whole history of
    measurements from the checkpoint, so its energy and counter cover the whole run. A VMC job reports its
    own optimization steps: a VMC run split into several jobs returns the ``output_hamiltonians`` of every
    job of the run (:func:`aiida_jqmc.statistics.run_jobs`) and the ``output_parameters`` of the last one, whose
    ``opt_step_counter``, ``last_step`` and final values are those of the run, while ``num_steps``,
    ``total_opt_time_sec``, ``opt_timing_breakdown``, ``dumped_hamiltonians`` and ``warnings`` are the last job's
    (those of each job are on the jobs the work chain called). :func:`aiida_jqmc.statistics.vmc_steps` returns the
    steps of the whole run, read again from the results files of its jobs. So a caller that sees only the work chain
    can roll an optimization that failed (e.g. diverged) back to the step it chooses from the energies.
    """

    _process_class = JqmcCalculation

    @classmethod
    def define(cls, spec):
        """Define inputs, outputs and the outline."""
        super().define(spec)
        spec.expose_inputs(JqmcCalculation, namespace="jqmc")
        spec.expose_outputs(JqmcCalculation)

        spec.outline(
            cls.setup,
            while_(cls.should_run_process)(
                cls.run_process,
                cls.inspect_process,
            ),
            cls.results,
        )

        spec.exit_code(
            410,
            "ERROR_PARENT_COUNTER_UNKNOWN",
            message="The step counter of the parent checkpoint is unknown: the JqmcCalculation that wrote "
            "`jqmc.parent_folder` did not finish successfully.",
        )
        spec.exit_code(411, "ERROR_NO_PROGRESS", message="A job ended without advancing the step counter.")
        spec.exit_code(
            412,
            "ERROR_TOO_MANY_INTERRUPTED_JOBS",
            message="Jobs were cut off before jqmc ended too many times in a row.",
        )
        spec.exit_code(
            413,
            "ERROR_REPEATED_CRASH",
            message="Jobs ended twice in a row without an error message and without a scheduler verdict "
            "(e.g. a segmentation fault or an MPI abort): resubmitting the same checkpoint would crash again.",
        )

    # Consecutive jobs cut off before jqmc ended (wall time, node failure), before giving up.
    _MAX_CONSECUTIVE_INTERRUPTIONS = 2
    # Consecutive jobs that ended with neither an exception nor a scheduler verdict (exit 302) before giving up: such
    # a crash is usually deterministic (the checkpoint and the random state are the same), so it is retried once.
    _MAX_CONSECUTIVE_UNEXPLAINED = 1
    # Consecutive jobs whose results file holds no run record although jqmc printed its log (exit 306), before giving
    # up: jqmc records every failure from the moment it reads its input file (a run record and its error record), so
    # such a job was stopped from outside (e.g. killed) or failed before jqmc read its input; it is retried once.
    _MAX_CONSECUTIVE_NO_RUN_RECORD = 1

    def setup(self):
        """Work out the target counter from the parent checkpoint and the requested steps."""
        super().setup()
        self.ctx.inputs = AttributeDict(self.exposed_inputs(JqmcCalculation, "jqmc"))

        parameters = self.ctx.inputs.parameters.get_dict()
        job_type = parameters["control"]["job_type"]
        self.ctx.step_key = JOB_TYPES[job_type].steps_key
        self.ctx.job_type = job_type

        # A twist-averaged run samples every twist to num_mcmc_steps (one job per twist group); there is
        # no counter to accumulate across jobs: it is done when the run ends with its BZ-averaged result.
        self.ctx.twist = is_twist_run(self.ctx.inputs)

        start = 0
        if "parent_folder" in self.ctx.inputs:
            parent = self.ctx.inputs.parent_folder.creator
            if not self.ctx.twist:
                start = _counter(parent) if parent.is_finished_ok else None
                if start is None:
                    return self.exit_codes.ERROR_PARENT_COUNTER_UNKNOWN
            # jqmc restores these keys from the checkpoint; leave them out from the first job on, as for the others.
            stripped = without_frozen_keys(copy.deepcopy(parameters), job_type)
            if stripped != parameters:
                self.ctx.inputs.parameters = orm.Dict(stripped)

        self.ctx.counter = start
        self.ctx.target = start + parameters[job_type][self.ctx.step_key]
        self.ctx.restart_folder = self.ctx.inputs.get("parent_folder")
        self.ctx.num_interruptions = 0
        self.ctx.num_unexplained = 0
        self.ctx.num_no_run_record = 0
        self.report(f"{job_type}: counter {start} -> target {self.ctx.target}.")
        return None

    def _restart_from(self, folder: orm.RemoteData | None, counter: int) -> None:
        """Prepare the inputs of the next job: continue from ``folder`` up to the target."""
        parameters = copy.deepcopy(self.ctx.inputs.parameters.get_dict())
        if not self.ctx.twist:
            # A twist-averaged restart skips the completed twists and reruns the others in full.
            parameters[self.ctx.job_type][self.ctx.step_key] = self.ctx.target - counter
        if folder is not None:
            parameters = without_frozen_keys(parameters, self.ctx.job_type)
            if folder.uuid != getattr(self.ctx.inputs.get("parent_folder"), "uuid", None):
                self.ctx.inputs.pop("checkpoint_archive", None)
            self.ctx.inputs.parent_folder = folder
            self.ctx.inputs.pop("hamiltonian", None)
        self.ctx.inputs.parameters = orm.Dict(parameters)

    @process_handler(priority=600)
    def handle_unfinished(self, node):
        """A job ended normally (e.g. stopped on ``max_time``) before the target was reached."""
        if not node.is_finished_ok:
            return None

        self.ctx.num_interruptions = 0
        self.ctx.num_unexplained = 0
        self.ctx.num_no_run_record = 0
        if self.ctx.twist:
            return None
        counter = _counter(node)
        if counter is None or counter <= self.ctx.counter:
            return ProcessHandlerReport(True, self.exit_codes.ERROR_NO_PROGRESS)
        if counter >= self.ctx.target:
            return None

        self.report(f"{node.process_label}<{node.pk}> stopped at {counter}/{self.ctx.target}: continuing.")
        self.ctx.counter = counter
        self.ctx.restart_folder = node.outputs.remote_folder
        self._restart_from(self.ctx.restart_folder, counter)
        return ProcessHandlerReport(True)

    @process_handler(
        priority=500,
        exit_codes=[
            JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE,
            JqmcCalculation.exit_codes.ERROR_SCHEDULER_OUT_OF_WALLTIME,
            JqmcCalculation.exit_codes.ERROR_SCHEDULER_NODE_FAILURE,
        ],
    )
    def handle_interrupted(self, node):
        """A job was cut off before jqmc ended: resubmit from the last good checkpoint."""
        self.ctx.num_no_run_record = 0
        self.ctx.num_interruptions += 1
        if self.ctx.num_interruptions > self._MAX_CONSECUTIVE_INTERRUPTIONS:
            return ProcessHandlerReport(True, self.exit_codes.ERROR_TOO_MANY_INTERRUPTED_JOBS)
        if node.exit_status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status:
            # Neither an exception nor a scheduler verdict: a crash (segfault, MPI abort) rather than a wall time.
            self.ctx.num_unexplained += 1
            if self.ctx.num_unexplained > self._MAX_CONSECUTIVE_UNEXPLAINED:
                return ProcessHandlerReport(True, self.exit_codes.ERROR_REPEATED_CRASH)
        else:
            self.ctx.num_unexplained = 0

        # More headroom between jqmc's max_time and the scheduler wall time: never shrink the margin, and keep at
        # least half of the wall time for jqmc.
        options = self.ctx.inputs.metadata.options
        wall = options["max_wallclock_seconds"]
        margin = max_time_margin(wall, options.get("max_time_margin"))
        options["max_time_margin"] = max(margin, min(2 * margin, wall // 2))

        self.report(
            f"{node.process_label}<{node.pk}> was cut off ({node.exit_message}): "
            f"resubmitting from {'the start' if self.ctx.restart_folder is None else 'the last checkpoint'}."
        )
        self._restart_from(self.ctx.restart_folder, self.ctx.counter)
        return ProcessHandlerReport(True)

    @process_handler(priority=400, exit_codes=[JqmcCalculation.exit_codes.ERROR_NO_RUN_RECORD])
    def handle_no_run_record(self, node):
        """jqmc printed its log but wrote no run record: resubmit the same job once, then stop with that exit code."""
        self.ctx.num_no_run_record += 1
        if self.ctx.num_no_run_record > self._MAX_CONSECUTIVE_NO_RUN_RECORD:
            return ProcessHandlerReport(True, JqmcCalculation.exit_codes.ERROR_NO_RUN_RECORD)
        self.report(f"{node.process_label}<{node.pk}> wrote no run record: resubmitting it unchanged.")
        return ProcessHandlerReport(True)

    def inspect_process(self):
        """Inspect the last job as :class:`~aiida.engine.BaseRestartWorkChain` does; when that stops the work chain on
        a failure (a handler's exit code or an unhandled failure), attach the outputs (:meth:`get_outputs`) first, as
        :meth:`results` does at the end of a successful run."""
        exit_code = super().inspect_process()
        if exit_code is not None and exit_code.status != 0:
            for name, output in self.get_outputs(self.ctx.children[-1]).items():
                self.out(name, output)
        return exit_code

    def get_outputs(self, node) -> dict:
        """The outputs of the last job ``node``, with the ``output_hamiltonians`` of every job of the run
        (:func:`aiida_jqmc.statistics.run_jobs`; oldest first: a step written again by a later job keeps the later
        file)."""
        outputs = self.exposed_outputs(node, JqmcCalculation)
        hamiltonians = {}
        for job in run_jobs(self.node):
            hamiltonians.update(self.exposed_outputs(job, JqmcCalculation).get("output_hamiltonians", {}))
        outputs["output_hamiltonians"] = hamiltonians
        return outputs
