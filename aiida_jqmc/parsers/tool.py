"""Parser for :class:`aiida_jqmc.calculations.tool.JqmcToolCalculation`.

Every command the plugin runs appends one record to ``jqmc_tool_output.jsonl`` when it ends (``result`` or
``error``); the parser requires that record and parses no text, except the orbital-selection warnings of a
conversion, which jqmc-tool only logs. As for jqmc itself, the parser reports what jqmc-tool wrote and does
not judge the values.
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

from aiida import orm
from aiida.engine import ExitCode
from aiida.parsers import Parser
from jqmc.output_json import TOOL_OUTPUT_FILENAME, read_tool_records

from aiida_jqmc.calculations.tool import OUTPUT_FILES, SUBCOMMANDS, JqmcToolCalculation
from aiida_jqmc.parsers.jqmc import add_plugin_fields, is_empty
from aiida_jqmc.statistics import MalformedOutputError
from aiida_jqmc.tiling import inspect_tiled_hamiltonian

__all__ = ("JqmcToolParser", "add_tool_fields", "parse_orbital_selection", "record_fields")


# Keys of a record that describe the invocation rather than its result.
_INVOCATION_KEYS = ("record", "command", "arguments", "environment", "exception", "type", "message")


def add_tool_fields(results: dict, record: dict) -> dict:
    """``results`` with what the plugin adds from the ``record`` of the invocation: ``exception`` (of an ``error``
    record, else None), ``environment`` (the version and git commit of the jqmc-tool that ran) and the fields of
    :func:`~aiida_jqmc.parsers.jqmc.add_plugin_fields`."""
    results["exception"] = record["exception"] if record["record"] == "error" else None
    results["environment"] = {key: record["environment"][key] for key in ("jqmc_version", "git_commit")}
    return add_plugin_fields(results)


def record_fields(record: dict) -> dict:
    """The result fields of a record."""
    return {key: value for key, value in record.items() if key not in _INVOCATION_KEYS}


# result -> the field that must be filled for the command to count as done
_REQUIRED = {"energy": "energy", "force": "atomic_forces", "extrapolation": "extrapolated_energy", "info": "atoms"}


# The warnings jQMC's converter logs for orbital_selection='occupation': output field -> text in the line.
_SELECTION_WARNING_PREFIX = "orbital_selection='occupation': "
_SELECTION_WARNINGS = {
    "selected_not_fully_occupied": ": selected source bands with occupation below ",
    "fully_occupied_not_selected": " are not selected: ",
    "equal_occupations_split": ": the selection boundary separates source bands with the same clipped occupation ",
}


def parse_orbital_selection(value: str, log: str) -> dict:
    """The ``orbital_selection`` field of a conversion: *value* and, per warning, whether jQMC logged it and its lines."""
    lines = [line.strip() for line in log.splitlines() if line.strip().startswith(_SELECTION_WARNING_PREFIX)]
    result: dict = {"value": value}
    for name, text in _SELECTION_WARNINGS.items():
        messages = [line for line in lines if text in line]
        result[name] = {"emitted": bool(messages), "messages": messages}
    return result


def _option_value(options: dict, names: tuple[str, ...]):
    """The value jqmc-tool reads for the option spelled ``names``: the last one on the command line, or None."""
    values = [value for key, value in options.items() if key in names]
    return values[-1] if values else None


def _source_provenance(node) -> dict:
    """The command, the code and the inputs of a conversion (one of input_file, input_folder or parent_folders)."""
    source = {"command": node.inputs.command.value, "code_uuid": node.inputs.code.uuid}
    if "input_file" in node.inputs:
        source["input_uuid"] = node.inputs.input_file.uuid
    elif "input_folder" in node.inputs:
        source["input_uuid"] = node.inputs.input_folder.uuid
    else:
        source["input_uuids"] = {key: value.uuid for key, value in node.inputs.parent_folders.items()}
    return source


def _requested_selection(node) -> dict:
    """The tiling inputs of a conversion as given (None for an input not given)."""
    options = node.inputs.options.get_dict() if "options" in node.inputs else {}
    return {
        "tiling": node.inputs.tiling.get_list(),
        "supertwist": node.inputs.supertwist.get_list() if "supertwist" in node.inputs else None,
        "twist_average": "twist_average" in node.inputs and node.inputs.twist_average.value,
        "representation": _option_value(options, ("-k", "--kind")),
        "orbital_selection": node.inputs.orbital_selection.value if "orbital_selection" in node.inputs else None,
    }


class JqmcToolParser(Parser):
    """Turn the record of a jqmc-tool command into ``output_parameters``, or store the file it wrote."""

    def parse(self, **kwargs) -> ExitCode | None:
        """Parse the retrieved files."""
        stdout = self.node.get_option("output_filename")
        repository = self.retrieved.base.repository
        if stdout not in repository.list_object_names():
            return self.exit_codes.ERROR_OUTPUT_STDOUT_MISSING

        command = self.node.inputs.command.value
        result = SUBCOMMANDS[command]["result"]
        retrieved = repository.list_object_names()

        graphs = [name for name in retrieved if name.startswith(f"{JqmcToolCalculation._GRAPH_STEM}.")]
        if graphs:
            with repository.open(graphs[0], "rb") as handle:
                self.out("output_graph", orm.SinglefileData(handle, filename=graphs[0]))

        try:
            record = self._record()
        except MalformedOutputError as error:
            return self.exit_codes.ERROR_OUTPUT_MALFORMED.format(message=str(error))
        if record is None:
            return self._missing(f"jqmc-tool wrote no record to {TOOL_OUTPUT_FILENAME}")
        if record["record"] == "error":
            # An exception, or a refusal (the "Error: ..." line jqmc-tool printed, recorded as type `Exit`). Only a
            # command whose result is values has output_parameters.
            if result in _REQUIRED:
                self.out("output_parameters", orm.Dict(add_tool_fields(record_fields(record), record)))
            # A file written in place before the error may be partial or unvalidated: it is not an output.
            if "tiling" in self.node.inputs:
                return self.exit_codes.ERROR_TILING_CONVERSION_FAILED.format(message=record["exception"])
            return self.exit_codes.ERROR_TOOL_FAILED.format(message=record["exception"])

        if result in OUTPUT_FILES:
            name, port = OUTPUT_FILES[result]
            if name not in retrieved:
                return self._missing(f"{name} was not written")
            with repository.open(name, "rb") as handle:
                output = orm.SinglefileData(handle, filename=name)
            if "tiling" in self.node.inputs:
                try:
                    with output.as_path() as path:
                        metadata, structure = inspect_tiled_hamiltonian(
                            path,
                            build={
                                "version": record["environment"]["jqmc_version"],
                                "git_commit": record["environment"]["git_commit"],
                            },
                            source=_source_provenance(self.node),
                            requested=_requested_selection(self.node),
                        )
                except (ValueError, OSError) as error:
                    # As after an error: a Hamiltonian that failed the check (or that HDF5 cannot read) is not an output.
                    return self.exit_codes.ERROR_TILING_OUTPUT_INVALID.format(message=str(error))
                self.out("conversion_metadata", orm.Dict(metadata))
                self.out("physical_structure", structure)
            if "orbital_selection" in self.node.inputs:
                # Only the warning lines are read: a byte that is not UTF-8 elsewhere in the logs is replaced.
                log = "\n".join(
                    repository.get_object_content(name, mode="rb").decode(errors="replace")
                    for name in (stdout, self._stderr())
                    if name in retrieved
                )
                selection = parse_orbital_selection(self.node.inputs.orbital_selection.value, log)
                self.out("output_parameters", orm.Dict(add_tool_fields({"orbital_selection": selection}, record)))
            self.out(port, output)
            return None
        if result == "analysis":
            # The table repeats the steps of the VMC calculations' results files; the graph is the result.
            return None

        results = add_tool_fields(record_fields(record), record)
        self.out("output_parameters", orm.Dict(results))
        required = _REQUIRED[result]
        if results[required] in (None, []):
            if any(path == required or path.startswith(f"{required}.") for path in results["non_finite_values"]):
                return self._missing(f"{required} is NaN or infinite")
            return self._missing(f"no {required} in the result")
        return None

    def _stderr(self) -> str:
        return self.node.get_option("scheduler_stderr")

    def _record(self) -> dict | None:
        """The record of this invocation in the retrieved ``jqmc_tool_output.jsonl``; None when jqmc-tool wrote none
        (it did not start, or was killed). A job runs one command, so the file holds at most one record.

        Raises:
            MalformedOutputError: A line of the file is not JSON, or the file holds more than one record.
        """
        repository = self.retrieved.base.repository
        if TOOL_OUTPUT_FILENAME not in repository.list_object_names():
            return None
        with repository.as_path(TOOL_OUTPUT_FILENAME) as path:
            try:
                records = read_tool_records(path)
            except ValueError as error:
                raise MalformedOutputError(f"{TOOL_OUTPUT_FILENAME} has a line that is not JSON ({error}).") from error
        if len(records) > 1:
            raise MalformedOutputError(f"{TOOL_OUTPUT_FILENAME} holds {len(records)} records, but a job runs one command.")
        return records[0] if records else None

    def _missing(self, missing: str) -> ExitCode | None:
        """The exit code of a run without its result and without an error record: the verdict the scheduler set on
        the node before the parser ran (None, e.g. the wall time), ``ERROR_NOT_STARTED`` when jqmc-tool printed
        nothing on its stdout, otherwise ``ERROR_OUTPUT_MISSING``."""
        if self.node.exit_status:
            return None
        if is_empty(self, self.node.get_option("output_filename")):
            return self.exit_codes.ERROR_NOT_STARTED
        return self.exit_codes.ERROR_OUTPUT_MISSING.format(message=missing)
