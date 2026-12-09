"""CalcJob for one run of the ``jqmc`` command-line program."""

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
from dataclasses import dataclass

import toml
from aiida import orm
from aiida.common import datastructures
from aiida.engine import CalcJob
from aiida.engine.processes.calcjobs.calcjob import validate_calc_job
from jqmc import is_twist_average_input
from jqmc.jqmc_miscs import cli_parameters
from jqmc.output_json import (
    OUTPUT_FILENAME,
    PER_RANK_LOG_PATTERN,
    PER_RANK_OUTPUT_PATTERN,
    PER_RANK_VERBOSITIES,
    output_filename,
    rank_log_filename,
)

from aiida_jqmc.checkpoints import archive_error, stage_checkpoint

__all__ = (
    "JOB_TYPES",
    "JobType",
    "JqmcCalculation",
    "chain_root",
    "checkpoint_name",
    "initial_hamiltonian",
    "is_twist_run",
    "last_hamiltonian_text",
    "log_filename",
    "results_filename",
    "verbosity",
)


@dataclass(frozen=True)
class JobType:
    """What the plugin does differently for one jqmc job type (``control.job_type``)."""

    #: Key of the job-type section holding the number of steps of a run, e.g. ``num_mcmc_steps``.
    steps_key: str
    #: Key of ``output_parameters`` holding the cumulative step counter of the checkpoint.
    counter_key: str
    #: Key of the job-type section holding the warmup steps that the counter counts but no estimate uses;
    #: None for VMC, whose counter counts optimization steps.
    warmup_key: str | None
    #: The run writes ``hamiltonian_data_opt_step_*.h5`` (``output_hamiltonian``, ``output_hamiltonians``).
    writes_hamiltonians: bool
    #: The log prints one record per step, kept out of ``output_parameters`` (``aiida_jqmc.statistics.vmc_steps``).
    has_step_series: bool
    #: A twist-averaged run ends with its BZ-averaged result, ``output_parameters["twist_average"]``.
    twist_average_result: bool


_MEASUREMENT = {"writes_hamiltonians": False, "has_step_series": False, "twist_average_result": True}
_LRDMC = JobType("num_mcmc_steps", "gfmc_counter", "num_gfmc_warmup_steps", **_MEASUREMENT)

#: The jqmc job types and what the plugin does differently for each.
JOB_TYPES = {
    "mcmc": JobType("num_mcmc_steps", "mcmc_counter", "num_mcmc_warmup_steps", **_MEASUREMENT),
    "vmc": JobType(
        "num_opt_steps", "opt_step_counter", None, writes_hamiltonians=True, has_step_series=True, twist_average_result=False
    ),
    "lrdmc-bra": _LRDMC,
    "lrdmc-tau": _LRDMC,
}

# ``control`` keys that wire files and wall time together. They are set by the
# plugin and must not appear in the ``parameters`` input.
RESERVED_CONTROL_KEYS = ("restart", "restart_chk", "hamiltonian_h5", "max_time")


def is_twist_average(hamiltonian: orm.SinglefileData) -> bool:
    """Whether ``hamiltonian`` is a combined twist-averaged input (jqmc then runs one job per twist).

    jqmc's own predicate decides: a file with the combined ``shared``/``twists`` layout; an
    incomplete combined layout is an error rather than a single-twist input.
    """
    with hamiltonian.as_path() as path:
        return is_twist_average_input(str(path))


def chain_root(calc: orm.CalcJobNode) -> orm.CalcJobNode:
    """The JqmcCalculation that started the restart chain of the JqmcCalculation ``calc``: the one given a
    ``hamiltonian``. Every ``parent_folder`` is the ``remote_folder`` of a JqmcCalculation (the input validator
    requires it)."""
    while "parent_folder" in calc.inputs:
        calc = calc.inputs.parent_folder.creator
    return calc


def initial_hamiltonian(inputs) -> orm.SinglefileData:
    """The Hamiltonian a run starts from: its ``hamiltonian``, or that of the chain its ``parent_folder`` continues.

    Args:
        inputs: The inputs of a JqmcCalculation: ``node.inputs``, or the inputs given to launch one.
    """
    if "hamiltonian" in inputs:
        return inputs["hamiltonian"]
    return chain_root(inputs["parent_folder"].creator).inputs.hamiltonian


def is_twist_run(inputs) -> bool:
    """Whether a JqmcCalculation with ``inputs`` is twist-averaged: whether its :func:`initial_hamiltonian` is."""
    return is_twist_average(initial_hamiltonian(inputs))


def checkpoint_name(calc: orm.CalcJobNode) -> str:
    """Checkpoint written by the JqmcCalculation ``calc``: a file, or a directory with one file per twist."""
    return JqmcCalculation._TWIST_CHECKPOINT_DIR if is_twist_run(calc.inputs) else JqmcCalculation._CHECKPOINT_FILE


def validate_parameters(value: orm.Dict, _) -> str | None:
    """Check the structure of the jqmc input, not the physics."""
    params = value.get_dict()
    control = params.get("control")
    if not isinstance(control, dict):
        return "`parameters` must contain a `control` section."
    job_type = control.get("job_type")
    if job_type not in JOB_TYPES:
        return f"`control.job_type` must be one of {tuple(JOB_TYPES)}, got {job_type!r}."
    if not isinstance(params.get(job_type), dict):
        return f"`parameters` must contain a `{job_type}` section for job_type = {job_type!r}."
    reserved = sorted(set(control) & set(RESERVED_CONTROL_KEYS))
    if reserved:
        return f"`control` keys {reserved} are set by the plugin and must not be given."
    return None


def verbosity(parameters) -> str:
    """The ``control.verbosity`` jqmc runs with for the ``parameters`` of a JqmcCalculation: the given one, else
    jqmc's default."""
    return parameters["control"].get("verbosity", cli_parameters["control"]["verbosity"])


def results_filename(parameters) -> str:
    """The file in which jqmc writes the results of a JqmcCalculation with ``parameters`` (an ``orm.Dict`` or a dict):
    ``jqmc_output.jsonl``, or with a per-rank verbosity the file of MPI rank 0 (jqmc's ``output_filename``)."""
    return output_filename(verbosity(parameters))


def log_filename(parameters, stdout: str) -> str:
    """The text log of MPI rank 0 of a JqmcCalculation with ``parameters`` whose stdout is ``stdout``: the stdout, or
    with a per-rank verbosity that of jqmc's ``rank_log_filename(0)`` (the stdout stays empty)."""
    if verbosity(parameters) in PER_RANK_VERBOSITIES:
        return rank_log_filename(0)
    return stdout


def max_time_margin(wall: int, margin: int | None) -> int:
    """Seconds between jqmc's ``max_time`` and the wall time ``wall``: the ``max_time_margin`` option ``margin``, or
    when it is not given 10% of the wall time, clamped to [60, 1800] seconds."""
    return min(max(int(0.1 * wall), 60), 1800) if margin is None else margin


def jqmc_folder_error(folder: orm.RemoteData, port: str) -> str | None:
    """Why ``folder``, given as ``port``, is not the ``remote_folder`` of a JqmcCalculation (None when it is)."""
    creator = folder.creator
    if creator is None or creator.process_class is not JqmcCalculation:
        return (
            f"`{port}` must be the `remote_folder` of a JqmcCalculation: the plugin reads the job type, the "
            "checkpoint layout and the step counter from the calculation that wrote it."
        )
    return None


def validate_inputs(value: dict, ctx) -> str | None:
    """Check how the run is started and wired, before anything is uploaded."""
    error = validate_calc_job(value, ctx)
    if error is not None:
        return error
    if ("hamiltonian" in value) == ("parent_folder" in value):
        return "Exactly one of `hamiltonian` (new run) or `parent_folder` (restart) must be given."

    options = value["metadata"]["options"]
    wall = options.get("max_wallclock_seconds")
    if wall is None:
        return (
            "`metadata.options.max_wallclock_seconds` is required: jqmc's `max_time` is set from it, so that jqmc "
            "writes its checkpoint before the scheduler ends the job."
        )
    margin = max_time_margin(wall, options.get("max_time_margin"))
    if wall <= margin:
        return f"max_wallclock_seconds ({wall}) must be larger than max_time_margin ({margin})."

    if "checkpoint_archive" in value and (error := archive_error(value["checkpoint_archive"], value.get("parent_folder"))):
        return error
    if "parent_folder" in value:
        return _validate_restart(value)
    return None


def _validate_restart(value: dict) -> str | None:
    """The parent folder is the remote folder of a JqmcCalculation of the same job type on the computer of ``code``
    (its checkpoint is linked or copied there)."""
    parent_folder = value["parent_folder"]
    error = jqmc_folder_error(parent_folder, "parent_folder")
    if error is not None:
        return error
    if parent_folder.computer.uuid != value["code"].computer.uuid:
        return "`parent_folder` must be on the same computer as `code`."
    job_type = value["parameters"]["control"]["job_type"]
    parent_job_type = parent_folder.creator.inputs.parameters["control"]["job_type"]
    if parent_job_type != job_type:
        return f"Cannot restart job_type = {job_type!r} from a {parent_job_type!r} checkpoint."
    return None


class JqmcCalculation(CalcJob):
    """Run ``jqmc <input.toml>`` for one of the job types mcmc, vmc, lrdmc-bra or lrdmc-tau.

    The plugin only wires files and wall time. Every physical or statistical
    parameter is taken verbatim from the ``parameters`` input.

    * New run: give ``hamiltonian`` (``hamiltonian_data.h5``).
    * Restart: give ``parent_folder``, the ``remote_folder`` of a previous
      JqmcCalculation (nothing else). The checkpoint is symlinked, ``control.restart`` is set,
      and the step counters stored in the checkpoint keep accumulating, i.e.
      ``num_mcmc_steps`` / ``num_opt_steps`` are *additional* steps. The job type
      must not change; jqmc checks the rest (the number of MPI processes, the
      keys it restores from the checkpoint, "frozen on restart", which may be omitted).
    * ``control.max_time`` is set to ``max_wallclock_seconds - max_time_margin``
      so that jqmc stops gracefully and writes its checkpoint before the
      scheduler kills the job; ``max_wallclock_seconds`` is therefore required.
    * ``control.verbosity`` is passed as given (jqmc's default, ``"low"``, when it is
      not); give ``"high"`` for the diagnostics jqmc prints only then (optimizer
      diagnostics, top coordinates, block statistics). With a per-rank ``"mpi-*"``
      level every MPI rank writes its own log and results file, and the stdout stays empty.
    * The results are read from the JSON Lines file jqmc writes (:func:`results_filename`), never from the
      text log. The job retrieves its stdout, ``jqmc_output.jsonl`` and the per-rank files
      ``jqmc_output_mpirank_*.jsonl`` and ``log_jqmc_mpirank_*.log`` (those that were written).
    """

    _INPUT_FILE = "aiida.toml"
    _OUTPUT_FILE = "aiida.out"
    _HAMILTONIAN_FILE = "hamiltonian_data.h5"
    _CHECKPOINT_FILE = "restart.h5"
    _TWIST_CHECKPOINT_DIR = "restart_twists"
    _OPT_HAMILTONIAN_GLOB = "hamiltonian_data_opt_step_*.h5"
    _LAST_HAMILTONIAN_DIR = "hamiltonian_data_opt_last"
    # The results files and the per-rank logs jqmc may write.
    _RESULT_FILES = (OUTPUT_FILENAME, PER_RANK_OUTPUT_PATTERN, PER_RANK_LOG_PATTERN)

    @classmethod
    def define(cls, spec):
        """Define inputs, outputs and exit codes."""
        super().define(spec)

        spec.input("parameters", valid_type=orm.Dict, validator=validate_parameters, help="The jqmc TOML input as a dict.")
        spec.input(
            "hamiltonian",
            valid_type=orm.SinglefileData,
            required=False,
            help="`hamiltonian_data.h5` to start a new run from.",
        )
        spec.input(
            "parent_folder",
            valid_type=orm.RemoteData,
            required=False,
            help="The `remote_folder` of a previous JqmcCalculation whose checkpoint is continued.",
        )
        spec.input("checkpoint_archive", valid_type=orm.SinglefileData, required=False)
        spec.input(
            "metadata.options.max_time_margin",
            valid_type=int,
            required=False,
            help="Seconds reserved between jqmc's `max_time` and the scheduler wall time "
            "(default: 10% of the wall time, clamped to [60, 1800]).",
        )
        spec.input(
            "metadata.options.all_hamiltonians",
            valid_type=bool,
            default=False,
            help="VMC: retrieve and store every `hamiltonian_data_opt_step_*.h5` written (`output_hamiltonians`), "
            "so that an earlier step can be chosen; by default only the last one is retrieved and stored. "
            "Each file is fetched separately.",
        )
        spec.input(
            "metadata.options.retrieve_checkpoint",
            valid_type=bool,
            default=False,
            help="Also retrieve the checkpoint into the repository. It stays in the remote folder anyway.",
        )
        spec.inputs.validator = validate_inputs
        spec.inputs["code"].required = True

        spec.inputs["metadata"]["options"]["withmpi"].default = True
        spec.inputs["metadata"]["options"]["input_filename"].default = cls._INPUT_FILE
        spec.inputs["metadata"]["options"]["output_filename"].default = cls._OUTPUT_FILE
        spec.inputs["metadata"]["options"]["parser_name"].default = "jqmc.jqmc"

        spec.output("output_parameters", valid_type=orm.Dict, help="Results and diagnostics jqmc wrote to its results file.")
        spec.output(
            "output_hamiltonian",
            valid_type=orm.SinglefileData,
            required=False,
            help="VMC only: the last `hamiltonian_data_opt_step_*.h5` written.",
        )
        spec.output_namespace(
            "output_hamiltonians",
            valid_type=orm.SinglefileData,
            dynamic=True,
            required=False,
            help="VMC: every Hamiltonian dump retrieved (all of them with `all_hamiltonians`, else the last one), as "
            "`step_<N>` of the step jqmc recorded it in; stored whatever the exit status, so that a failed run can be "
            "rolled back to an earlier step.",
        )
        spec.default_output_node = "output_parameters"

        spec.exit_code(301, "ERROR_OUTPUT_STDOUT_MISSING", message="The jqmc stdout file was not retrieved.")
        spec.exit_code(
            302,
            "ERROR_RUN_INCOMPLETE",
            message="jqmc did not finish its run: its results file has no end record, so the run failed (it was "
            "killed, or an MPI rank other than 0 stopped it); the cause is only in the job's stderr, which the plugin "
            "does not parse: read the retrieved stdout and stderr.",
        )
        spec.exit_code(
            305,
            "ERROR_NOT_STARTED",
            message="jqmc printed nothing: it did not start (e.g. the MPI launch failed); read the retrieved stdout "
            "and stderr.",
        )
        spec.exit_code(
            306,
            "ERROR_NO_RUN_RECORD",
            message="jqmc printed its log but its results file holds no run record (e.g. the job was killed before "
            "jqmc wrote it); read the retrieved stdout and stderr.",
        )
        spec.exit_code(
            307,
            "ERROR_OUTPUT_MALFORMED",
            message="The results file is not the records of one jqmc run (e.g. two jobs ran in the job directory): {message}",
        )
        spec.exit_code(303, "ERROR_INVALID_INPUT", message="jqmc rejected the input: {message}")
        spec.exit_code(304, "ERROR_JQMC_EXCEPTION", message="jqmc raised an exception: {message}")
        spec.exit_code(310, "ERROR_NO_CHECKPOINT", message="jqmc ended but did not report writing its checkpoint.")
        spec.exit_code(311, "ERROR_OUTPUT_HAMILTONIAN_MISSING", message="The VMC output Hamiltonian was not retrieved.")
        spec.exit_code(
            312,
            "ERROR_TWIST_STOPPED_EARLY",
            message="A twist-averaged run stopped on max_time before every twist was complete: restart it from "
            "its remote_folder (the incomplete twists are rerun in full) or rerun with a longer wall time.",
        )
        spec.exit_code(313, "ERROR_TWIST_RESULT_MISSING", message="A twist-averaged run ended without its BZ-averaged result.")
        spec.exit_code(320, "ERROR_NON_FINITE_RESULT", message="The final energy or variance is NaN or infinite.")

    def _max_time(self) -> int:
        wall = self.node.get_option("max_wallclock_seconds")
        return wall - max_time_margin(wall, self.node.get_option("max_time_margin"))

    def prepare_for_submission(self, folder):
        """Write the TOML input and link the Hamiltonian or the parent checkpoint."""
        parameters = copy.deepcopy(self.inputs.parameters.get_dict())
        control = parameters["control"]
        restart = "parent_folder" in self.inputs

        # A twist-averaged run keeps one checkpoint file per twist in a directory.
        checkpoint = checkpoint_name(self.node)
        twist = checkpoint == self._TWIST_CHECKPOINT_DIR

        control["restart"] = restart
        control["restart_chk"] = checkpoint
        control["hamiltonian_h5"] = self._HAMILTONIAN_FILE
        control["max_time"] = self._max_time()

        local_copy_list = []
        remote_symlink_list = []
        remote_copy_list = []
        if restart:
            parent = self.inputs.parent_folder
            source = (parent.computer.uuid, f"{parent.get_remote_path()}/{checkpoint}", checkpoint)
            if "checkpoint_archive" in self.inputs:
                stage_checkpoint(parent, self.inputs.checkpoint_archive, folder, checkpoint)
            elif twist:
                # jqmc writes into the checkpoint directory: copy it, so the parent's stays as it was.
                remote_copy_list.append(source)
                # jqmc selects the twist-averaged route from the Hamiltonian file, also on restart. Copy the one that
                # started the chain: a link to the parent's (itself a link) would chain every job to every earlier
                # folder, so cleaning one of them would break all later jobs.
                initial = initial_hamiltonian(self.inputs)
                local_copy_list.append((initial.uuid, initial.filename, self._HAMILTONIAN_FILE))
            else:
                # jqmc removes and rewrites `restart.h5`, which replaces the symlink and
                # leaves the parent's checkpoint untouched.
                remote_symlink_list.append(source)
        else:
            hamiltonian = self.inputs.hamiltonian
            local_copy_list.append((hamiltonian.uuid, hamiltonian.filename, self._HAMILTONIAN_FILE))

        with folder.open(self._INPUT_FILE, "w") as handle:
            toml.dump(parameters, handle)

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.cmdline_params = [self._INPUT_FILE]
        codeinfo.stdout_name = self._OUTPUT_FILE
        codeinfo.withmpi = self.node.get_option("withmpi")

        # Every file jqmc may write its results and logs to; a name or a pattern that matches nothing is skipped.
        retrieve_list = [self._OUTPUT_FILE, *self._RESULT_FILES]
        if self.node.get_option("retrieve_checkpoint"):
            retrieve_list.append(checkpoint)

        calcinfo = datastructures.CalcInfo()
        calcinfo.codes_info = [codeinfo]
        if "checkpoint_archive" in self.inputs:
            calcinfo.provenance_exclude_list = [checkpoint]
        calcinfo.local_copy_list = local_copy_list
        calcinfo.remote_symlink_list = remote_symlink_list
        calcinfo.remote_copy_list = remote_copy_list
        calcinfo.retrieve_list = retrieve_list
        if JOB_TYPES[control["job_type"]].writes_hamiltonians:
            # The step of the last dump is not known before the run (jqmc may stop on max_time or fail), so the job
            # script links it into a directory of its own, from which it is retrieved under its own name. Every step
            # file is fetched only with `all_hamiltonians`.
            calcinfo.append_text = last_hamiltonian_text(log_filename(parameters, self._OUTPUT_FILE))
            every = self.node.get_option("all_hamiltonians")
            last = f"{self._LAST_HAMILTONIAN_DIR}/{self._OPT_HAMILTONIAN_GLOB}"
            calcinfo.retrieve_temporary_list = [self._OPT_HAMILTONIAN_GLOB if every else last]
        return calcinfo


def last_hamiltonian_text(log: str) -> str:
    """Job-script lines run after jqmc, also when it failed: link the last Hamiltonian jqmc reported in its text log
    ``log`` (of MPI rank 0) under its own name into the directory ``hamiltonian_data_opt_last``, so that the default
    retrieval fetches only that file. They link nothing when jqmc reported none."""
    directory = JqmcCalculation._LAST_HAMILTONIAN_DIR
    return (
        "# Link the last Hamiltonian jqmc dumped into a directory of its own: by default only that file is retrieved.\n"
        f"jqmc_last_hamiltonian=$(grep -o 'is dumped as an HDF5 file: [^ ]*\\.h5' {log} "
        "| tail -n 1 | sed 's/^is dumped as an HDF5 file: //')\n"
        'if [ -n "$jqmc_last_hamiltonian" ]; then '
        f'mkdir -p {directory} && ln -sfn "../$jqmc_last_hamiltonian" "{directory}/$jqmc_last_hamiltonian"; fi'
    )
