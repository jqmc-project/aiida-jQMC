"""CalcJob for one run of the ``jqmc-tool`` command-line program."""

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

import pathlib
import shlex
from dataclasses import dataclass

from aiida import orm
from aiida.common import datastructures
from aiida.engine import CalcJob
from aiida.engine.processes.calcjobs.calcjob import validate_calc_job
from jqmc.output_json import TOOL_OUTPUT_FILENAME

from aiida_jqmc.calculations.jqmc import checkpoint_name, jqmc_folder_error, results_filename
from aiida_jqmc.checkpoints import archive_error, stage_checkpoint

__all__ = ("CONVERSION_COMMANDS", "INPUTS", "OUTPUT_FILES", "SUBCOMMANDS", "Input", "JqmcToolCalculation")

# Subcommand -> what it reads (a key of INPUTS) and what it produces: "hamiltonian" / "structure" (an output
# file, OUTPUT_FILES), "analysis" (a table and a graph), or the kind of result jqmc-tool writes to its record.
SUBCOMMANDS = {
    "trexio convert-to": {"input": "file", "result": "hamiltonian"},
    "trexio show-info": {"input": "file", "result": "info"},
    "qe": {"input": "directory", "result": "hamiltonian"},
    "hamiltonian conv-wf": {"input": "file", "result": "hamiltonian"},
    "hamiltonian show-info": {"input": "file", "result": "info"},
    "hamiltonian to-xyz": {"input": "file", "result": "structure"},
    "vmc analyze-output": {"input": "results", "result": "analysis"},
    "vmc average-wf": {"input": "files", "result": "hamiltonian"},
    "mcmc compute-energy": {"input": "checkpoint", "result": "energy"},
    "mcmc compute-force": {"input": "checkpoint", "result": "force"},
    "lrdmc compute-energy": {"input": "checkpoint", "result": "energy"},
    "lrdmc compute-force": {"input": "checkpoint", "result": "force"},
    "lrdmc extrapolate-energy": {"input": "checkpoints", "result": "extrapolation"},
}


@dataclass(frozen=True)
class Input:
    """The input ports a kind of subcommand input is given through."""

    #: The ports of which exactly one is given.
    sources: tuple[str, ...]
    #: The other ports it may be given.
    optional: tuple[str, ...] = ()
    #: ``parent_folders`` holds exactly one folder.
    one_folder: bool = False
    #: Every ``parent_folders`` entry is the ``remote_folder`` of a JqmcCalculation.
    jqmc_folders: bool = False


#: Input kind -> the ports it is given through:
#:   "file" (one `input_file`), "files" (`input_files`), "directory" (one `parent_folders` entry, linked
#:   whole, or an `input_folder`, copied), "checkpoint" / "checkpoints" (the checkpoint of one / several
#:   JqmcCalculations) or "results" (the results file of MPI rank 0 of one or more JqmcCalculations).
INPUTS = {
    "file": Input(("input_file",)),
    "files": Input(("input_files",)),
    "directory": Input(("parent_folders", "input_folder"), optional=("save_path",), one_folder=True),
    "checkpoint": Input(("parent_folders",), one_folder=True, jqmc_folders=True),
    "checkpoints": Input(("parent_folders",), jqmc_folders=True),
    "results": Input(("parent_folders",), jqmc_folders=True),
}
_SOURCE_PORTS = ("input_file", "input_files", "parent_folders", "input_folder", "save_path")

#: Result -> (the file jqmc-tool writes, given as ``-o``, the output port that stores it).
OUTPUT_FILES = {
    "hamiltonian": ("hamiltonian_data.h5", "output_hamiltonian"),
    "structure": ("structure.xyz", "output_structure"),
}

# Options the plugin sets itself.
RESERVED_OPTIONS = ("-o", "--output")
# Options that open a window, per subcommand.
INTERACTIVE_OPTIONS = {
    "lrdmc extrapolate-energy": ("-g", "--plot-graph"),
    "vmc analyze-output": ("-p", "--plot_graph"),
}
# Options that save a graph: the plugin names the file and stores it as `output_graph`.
GRAPH_OPTIONS = ("-s", "--save-graph")

# Conversion selectors: given only through their AiiDA ports (tiling,
# supertwist, twist_average, orbital_selection), never through ``options``.
CONVERSION_COMMANDS = ("qe", "trexio convert-to")
_SELECTORS = {
    "tiling": "--tiling",
    "supertwist": "--supertwist",
    "twist_average": "--twist-average",
    "orbital_selection": "--orbital-selection",
}


def validate_options(value: orm.Dict, _) -> str | None:
    """Option names are given verbatim, e.g. ``{"-j2": 1.0, "--num_mcmc_warmup_steps": 100}``.

    A list repeats the option, e.g. ``{"-u": ["H=H.upf", "O=O.upf"]}``.
    """
    for key, option in value.get_dict().items():
        if not key.startswith("-"):
            return f"Option {key!r} must be written as on the command line, e.g. '-j2' or '--output'."
        if key in RESERVED_OPTIONS:
            return f"Option {key!r} is set by the plugin and must not be given."
        values = option if isinstance(option, list) else [option]
        if not values or any(item is None or isinstance(item, (dict, list)) for item in values):
            return f"Option {key!r}: give a number, a string, true for a flag, or a list to repeat it."
        if key in GRAPH_OPTIONS and not pathlib.PurePosixPath(str(option)).suffix:
            return f"Option {key!r}: give a file name with the format as its suffix, e.g. 'graph.png'."
    return None


def _reads(command: str) -> str:
    kind = INPUTS[SUBCOMMANDS[command]["input"]]
    sources = " or ".join(f"`{port}`" for port in kind.sources)
    optional = "".join(f" and optionally `{port}`" for port in kind.optional)
    return f"{command!r} reads {sources}{optional}"


def validate_inputs(value: dict, ctx) -> str | None:
    """The inputs must match what the subcommand reads."""
    error = validate_calc_job(value, ctx)
    if error is not None:
        return error
    command = value["command"].value
    if command not in SUBCOMMANDS:
        return f"`command` must be one of {sorted(SUBCOMMANDS)}, got {command!r}."
    kind = INPUTS[SUBCOMMANDS[command]["input"]]
    options = value["options"].get_dict() if "options" in value else {}

    if command not in CONVERSION_COMMANDS and (given := [port for port in _SELECTORS if port in value]):
        return f"{given} are only valid for {CONVERSION_COMMANDS}."
    if given := [option for option in _SELECTORS.values() if option in options]:
        return f"Give {given} through the {', '.join(f'`{port}`' for port in _SELECTORS)} inputs, not `options`."
    for key in INTERACTIVE_OPTIONS.get(command, ()):
        if key in options:
            return f"Option {key!r} opens a window; use -s/--save-graph to store the graph instead."

    given = [port for port in _SOURCE_PORTS if port in value]
    if extra := sorted(set(given) - {*kind.sources, *kind.optional}):
        return f"{_reads(command)}, not {extra}."
    if len(set(given) & set(kind.sources)) != 1:
        return f"{_reads(command)}."
    folders = value.get("parent_folders", {})
    if kind.one_folder and "parent_folders" in value and len(folders) != 1:
        return f"{command!r} reads exactly one of `parent_folders`, got {len(folders)}."
    for key, archive in value.get("checkpoint_archives", {}).items():
        if SUBCOMMANDS[command]["input"] not in ("checkpoint", "checkpoints"):
            return "checkpoint_archives requires a checkpoint-reading command"
        if error := archive_error(archive, folders.get(key)):
            return error
    for key, folder in folders.items():
        if kind.jqmc_folders and (error := jqmc_folder_error(folder, f"parent_folders.{key}")):
            return error
        if folder.computer.uuid != value["code"].computer.uuid:
            return "`parent_folders` must be on the same computer as `code`."
    return None


def _command_line_options(options: dict) -> list[str]:
    arguments = []
    for key, option in options.items():
        for item in option if isinstance(option, list) else [option]:
            if item is True:
                arguments.append(key)
            elif isinstance(item, float) and item.is_integer():
                # jqmc-tool's integer options reject '10.0'; its float options read '10'.
                arguments.extend([key, str(int(item))])
            elif item is not False:
                arguments.extend([key, str(item)])
    return arguments


class JqmcToolCalculation(CalcJob):
    """Run one ``jqmc-tool`` subcommand: a conversion or the post-processing of checkpoints.

    ``command`` selects the subcommand (see ``SUBCOMMANDS``) and ``options``
    holds its options verbatim. The plugin only wires the files:

    * conversions (``trexio convert-to``, ``hamiltonian conv-wf``) read
      ``input_file`` and produce ``output_hamiltonian``;
    * ``qe`` reads a Quantum ESPRESSO output directory: the one entry of
      ``parent_folders`` (e.g. the ``remote_folder`` of a PwCalculation) is
      linked whole (or ``input_folder``, a FolderData, is copied), and
      ``save_path`` points inside it at ``prefix.save`` or
      its parent (``out`` for aiida-quantumespresso); it produces
      ``output_hamiltonian``;
    * post-processing (``compute-energy``, ``compute-force``,
      ``extrapolate-energy``) reads the checkpoint ``restart.h5`` of each
      ``parent_folders`` entry (a JqmcCalculation ``remote_folder``) and reports
      the result jqmc-tool writes to ``jqmc_tool_output.jsonl`` in ``output_parameters``.
    """

    _OUTPUT_FILE = "aiida.out"
    _GRAPH_STEM = "graph"

    @classmethod
    def define(cls, spec):
        """Define inputs, outputs and exit codes."""
        super().define(spec)

        spec.input("command", valid_type=orm.Str, help=f"The jqmc-tool subcommand, one of {sorted(SUBCOMMANDS)}.")
        spec.input(
            "options",
            valid_type=orm.Dict,
            required=False,
            validator=validate_options,
            help="Options as on the command line, e.g. {'-j2': 1.0, '-j3': 'mo'}; true for a flag.",
        )
        spec.input("input_file", valid_type=orm.SinglefileData, required=False, help="File read by a conversion.")
        spec.input_namespace(
            "input_files",
            valid_type=orm.SinglefileData,
            dynamic=True,
            required=False,
            help="``vmc average-wf``: the Hamiltonian files of the optimization steps, passed in key order.",
        )
        spec.input_namespace("checkpoint_archives", valid_type=orm.SinglefileData, dynamic=True, required=False)
        spec.input_namespace(
            "parent_folders",
            valid_type=orm.RemoteData,
            dynamic=True,
            required=False,
            help="Remote folders: the `remote_folder` of each JqmcCalculation whose checkpoint or results file is "
            "post-processed, or (``qe``) the folder of the Quantum ESPRESSO run.",
        )
        spec.input(
            "input_folder",
            valid_type=orm.FolderData,
            required=False,
            help="``qe`` only, instead of `parent_folders`: a Quantum ESPRESSO output directory stored in AiiDA.",
        )
        spec.input(
            "save_path",
            valid_type=orm.Str,
            required=False,
            help="``qe`` only: path of `prefix.save`, or of its parent, inside the parent folder (default: the folder).",
        )
        spec.input(
            "tiling",
            valid_type=orm.List,
            required=False,
            help="Conversion only: three diagonal integers or nine row-major integers for the non-singular tiling matrix.",
        )
        spec.input(
            "supertwist",
            valid_type=orm.List,
            required=False,
            help="Tiled conversion only: three finite fractional coordinates selecting one physical-supercell sector.",
        )
        spec.input(
            "twist_average",
            valid_type=orm.Bool,
            required=False,
            help="Conversion only: retain every complete sector and its converter-defined weight.",
        )
        spec.input(
            "orbital_selection",
            valid_type=orm.Str,
            required=False,
            help="Conversion only: how jQMC selects the occupied orbitals, 'integer' (refuses fractional "
            "occupations) or 'occupation' (accepts them, with warnings); without it jQMC uses 'integer'.",
        )
        spec.inputs.validator = validate_inputs
        spec.inputs["code"].required = True

        spec.inputs["metadata"]["options"]["withmpi"].default = False
        spec.inputs["metadata"]["options"]["output_filename"].default = cls._OUTPUT_FILE
        spec.inputs["metadata"]["options"]["parser_name"].default = "jqmc.tool"
        spec.inputs["metadata"]["options"]["resources"].default = {"num_machines": 1, "num_mpiprocs_per_machine": 1}

        spec.output("output_parameters", valid_type=orm.Dict, required=False, help="The result jqmc-tool wrote to its record.")
        spec.output(
            "output_hamiltonian", valid_type=orm.SinglefileData, required=False, help="Conversions: the Hamiltonian written."
        )
        spec.output(
            "conversion_metadata",
            valid_type=orm.Dict,
            required=False,
            help="Tiled conversions: matrix, actual sectors and weights, physical counts and converter build information.",
        )
        spec.output(
            "physical_structure",
            valid_type=orm.StructureData,
            required=False,
            help="Tiled conversions: the physical supercell structure deserialized from the converted Hamiltonian.",
        )
        spec.output("output_structure", valid_type=orm.SinglefileData, required=False, help="`to-xyz`: the xyz file.")
        spec.output("output_graph", valid_type=orm.SinglefileData, required=False, help="The graph saved with -s/--save-graph.")

        spec.exit_code(301, "ERROR_OUTPUT_STDOUT_MISSING", message="The jqmc-tool stdout file was not retrieved.")
        spec.exit_code(303, "ERROR_TOOL_FAILED", message="jqmc-tool failed: {message}")
        spec.exit_code(
            305, "ERROR_NOT_STARTED", message="jqmc-tool printed nothing on its stdout; read the retrieved stdout and stderr."
        )
        spec.exit_code(
            307,
            "ERROR_OUTPUT_MALFORMED",
            message="The record file of jqmc-tool is not the record of one command (e.g. two jobs ran in the job "
            "directory): {message}",
        )
        spec.exit_code(312, "ERROR_OUTPUT_MISSING", message="jqmc-tool ended without its result: {message}")
        spec.exit_code(313, "ERROR_TILING_CONVERSION_FAILED", message="jQMC rejected the tiled conversion: {message}")
        spec.exit_code(
            314,
            "ERROR_TILING_OUTPUT_INVALID",
            message="The tiled Hamiltonian could not be validated by jQMC: {message}",
        )

    def prepare_for_submission(self, folder):
        """Link the input file or the checkpoints and build the command line."""
        command = self.inputs.command.value
        options = self.inputs.options.get_dict() if "options" in self.inputs else {}

        local_copy_list = []
        remote_symlink_list = []
        positional = []
        # The record of the command; a command that did not end wrote none, and retrieval skips the file.
        retrieve_list = [self._OUTPUT_FILE, TOOL_OUTPUT_FILENAME]
        kind = SUBCOMMANDS[command]["input"]
        if kind == "file":
            node = self.inputs.input_file
            local_copy_list.append((node.uuid, node.filename, node.filename))
            positional.append(node.filename)
        elif kind == "files":
            # One subdirectory per key keeps the original file names (jqmc-tool records them as the sources).
            for key in sorted(self.inputs.input_files):
                node = self.inputs.input_files[key]
                folder.get_subfolder(key, create=True)
                local_copy_list.append((node.uuid, node.filename, f"{key}/{node.filename}"))
                positional.append(f"{key}/{node.filename}")
        elif kind == "directory":
            if "input_folder" in self.inputs:
                key = "input_folder"
                local_copy_list.append((self.inputs.input_folder.uuid, "", key))
            else:
                (key,) = self.inputs.parent_folders
                parent = self.inputs.parent_folders[key]
                remote_symlink_list.append((parent.computer.uuid, parent.get_remote_path(), key))
            save_path = self.inputs.save_path.value.strip("/") if "save_path" in self.inputs else ""
            positional.append(str(pathlib.PurePosixPath(key, save_path)))
        elif kind == "results":
            # The results file of MPI rank 0 of each parent, in key order (e.g. a VMC run and its continuations).
            for key in sorted(self.inputs.parent_folders):
                parent = self.inputs.parent_folders[key]
                name = results_filename(parent.creator.inputs.parameters)
                folder.get_subfolder(key, create=True)
                remote_symlink_list.append((parent.computer.uuid, f"{parent.get_remote_path()}/{name}", f"{key}/{name}"))
                positional.append(f"{key}/{name}")
        else:
            # One subdirectory per parent, named by its key, holding the parent's checkpoint.
            for key in sorted(self.inputs.parent_folders):
                parent = self.inputs.parent_folders[key]
                # A twist-averaged run leaves a directory of per-twist checkpoints instead.
                name = checkpoint_name(parent.creator)
                path = f"{key}/{name}"
                folder.get_subfolder(key, create=True)
                archive = self.inputs.get("checkpoint_archives", {}).get(key)
                if archive is not None:
                    stage_checkpoint(parent, archive, folder, path)
                else:
                    remote_symlink_list.append((parent.computer.uuid, f"{parent.get_remote_path()}/{name}", path))
                positional.append(path)
        if SUBCOMMANDS[command]["result"] in OUTPUT_FILES:
            name, _ = OUTPUT_FILES[SUBCOMMANDS[command]["result"]]
            options = {**options, "-o": name}
            retrieve_list.append(name)
        for key in GRAPH_OPTIONS:
            if key in options:
                # Keep the requested format (the suffix), with a name the parser knows.
                options[key] = f"{self._GRAPH_STEM}{pathlib.PurePosixPath(str(options.pop(key))).suffix}"
                retrieve_list.append(options[key])

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        # A matrix or a vector is one argument; twist_average is a flag.
        selection = {
            option: " ".join(str(item) for item in node.get_list()) if isinstance(node, orm.List) else node.value
            for port, option in _SELECTORS.items()
            if (node := self.inputs.get(port)) is not None
        }
        codeinfo.cmdline_params = [
            *shlex.split(command),
            *positional,
            *_command_line_options(selection),
            *_command_line_options(options),
        ]
        codeinfo.stdout_name = self._OUTPUT_FILE
        codeinfo.withmpi = self.node.get_option("withmpi")

        calcinfo = datastructures.CalcInfo()
        calcinfo.codes_info = [codeinfo]
        calcinfo.local_copy_list = local_copy_list
        calcinfo.provenance_exclude_list = [f"{key}/restart.h5" for key in self.inputs.get("checkpoint_archives", {})]
        calcinfo.remote_symlink_list = remote_symlink_list
        calcinfo.retrieve_list = retrieve_list
        return calcinfo
