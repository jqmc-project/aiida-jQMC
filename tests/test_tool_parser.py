"""Tests for JqmcToolParser, on jqmc-tool outputs recorded on a cluster.

The inputs of the recorded runs: 120 MPI ranks; MCMC with 8 walkers per rank,
post-processed with ``-b 10``; LRDMC post-processed with ``-b 10``. Printed
values change between versions, so only their presence and the quantities
fixed by those inputs are checked.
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

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.plugins import ParserFactory

from .conftest import DATA_DIR, read_records, recorded, write_records

JqmcToolParser = ParserFactory("jqmc.tool")

_HDF5 = b"\x89HDF\r\n\x1a\n"


def _recorded(name: str) -> dict[str, bytes]:
    """The retrieved files of the recorded jqmc-tool run ``name`` (stdout, stderr and its record)."""
    return recorded(f"tool/{name}")


@pytest.fixture
def generate_node(aiida_localhost):
    """A stored CalcJobNode of `command` with a `retrieved` folder holding the given files."""

    def factory(command: str, files: dict[str, bytes], **inputs) -> orm.CalcJobNode:
        node = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:jqmc.tool")
        node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
        node.set_option("output_filename", "aiida.out")
        node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
        for label, value in {"command": orm.Str(command), **inputs}.items():
            node.base.links.add_incoming(value.store(), link_type=LinkType.INPUT_CALC, link_label=label)
        node.store()
        retrieved = orm.FolderData()
        for name, content in files.items():
            retrieved.base.repository.put_object_from_bytes(content, name)
        retrieved.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
        retrieved.store()
        return node

    return factory


def _parse(node):
    results, calcfunction = JqmcToolParser.parse_from_node(node, store_provenance=False)
    return results, calcfunction.exit_status, calcfunction.exit_message


@pytest.mark.parametrize(
    ("command", "name", "num_binned_samples"),
    [("mcmc compute-energy", "mcmc_energy", 10 * 2 * 4), ("lrdmc compute-energy", "lrdmc_energy", 10)],
)
def test_energy(generate_node, command, name, num_binned_samples):
    results, status, _ = _parse(generate_node(command, _recorded(name)))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert math.isfinite(out["energy"]) and out["energy_error"] > 0
    # Neither run had an MPC estimate or twists.
    for name in ("dE_mpc", "dE_mpc_error", "energy_mpc", "energy_mpc_error", "num_twists"):
        assert out[name] is None
    assert out["num_mpi_ranks"] == 2
    assert out["num_binned_samples"] == num_binned_samples
    assert out["exception"] is None


def test_energy_of_twists(generate_node):
    """compute-energy on the per-twist checkpoints of a twist-averaged MCMC run with MPC."""
    results, status, _ = _parse(generate_node("mcmc compute-energy", _recorded("twist_energy")))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert out["num_twists"] == 8
    assert math.isfinite(out["energy"]) and out["energy_mpc"] is not None


@pytest.mark.parametrize(("command", "name"), [("mcmc compute-force", "mcmc_force"), ("lrdmc compute-force", "lrdmc_force")])
def test_force(generate_node, command, name):
    results, status, _ = _parse(generate_node(command, _recorded(name)))
    assert status == 0
    forces = results["output_parameters"]["atomic_forces"]
    assert [row["label"] for row in forces] == ["H", "H"]
    assert all(math.isfinite(row["Fz"]) and row["Fz_err"] >= 0 for row in forces)


def test_extrapolation(generate_node):
    results, status, _ = _parse(generate_node("lrdmc extrapolate-energy", _recorded("extrapolate")))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert math.isfinite(out["extrapolated_energy"]) and out["polynomial_order"] == 1
    assert [row["alat"] for row in out["per_alat_results"]] == [0.2, 0.3]


@pytest.mark.parametrize(
    ("command", "name"), [("trexio show-info", "trexio_info"), ("hamiltonian show-info", "hamiltonian_info")]
)
def test_show_info(generate_node, command, name):
    results, status, _ = _parse(generate_node(command, _recorded(name)))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert [atom["element"] for atom in out["atoms"]] == ["H", "H"]


@pytest.mark.parametrize(("command", "name"), [("trexio convert-to", "convert"), ("qe", "qe"), ("qe", "qe_bspline_dtn")])
def test_conversion(generate_node, command, name):
    files = {**_recorded(name), "hamiltonian_data.h5": _HDF5}
    results, status, _ = _parse(generate_node(command, files))
    assert status == 0
    assert results["output_hamiltonian"].filename == "hamiltonian_data.h5"
    assert "output_parameters" not in results


# The commands whose result is a file or a table: (command, recorded run, the file it wrote, its output port).
_WITHOUT_VALUES = [
    ("hamiltonian conv-wf", "conv_wf", "hamiltonian_data.h5", "output_hamiltonian"),
    ("hamiltonian to-xyz", "to_xyz", "structure.xyz", "output_structure"),
    ("vmc average-wf", "average_wf", "hamiltonian_data.h5", "output_hamiltonian"),
    ("vmc analyze-output", "analyze_output", None, None),
]


def _written(name: str, filename: str | None) -> dict[str, bytes]:
    """The retrieved files of the recorded run ``name`` and the file it wrote (an HDF5 header for a Hamiltonian)."""
    files = _recorded(name)
    if filename == "hamiltonian_data.h5":
        files[filename] = _HDF5
    return files


@pytest.mark.parametrize(("command", "name", "filename", "port"), _WITHOUT_VALUES)
def test_command_without_values(generate_node, command, name, filename, port):
    """The result record of a command whose result is a file (or a table) holds no values: the file is stored."""
    (record,) = read_records(_recorded(name)["jqmc_tool_output.jsonl"])
    assert (record["record"], record["command"]) == ("result", command)
    results, status, _ = _parse(generate_node(command, _written(name, filename)))
    assert status == 0
    assert set(results) == ({port} if port else set())
    if port:
        assert results[port].filename == filename


@pytest.mark.parametrize(
    ("command", "name", "filename", "status"),
    [
        ("hamiltonian conv-wf", "conv_wf", "hamiltonian_data.h5", 312),
        ("hamiltonian to-xyz", "to_xyz", "structure.xyz", 305),  # it prints nothing on its stdout
        ("vmc average-wf", "average_wf", "hamiltonian_data.h5", 312),
        ("vmc analyze-output", "analyze_output", None, 312),
    ],
)
def test_command_without_values_requires_its_record(generate_node, command, name, filename, status):
    """Every command writes a record: its file without the record is not a result."""
    files = _written(name, filename)
    del files["jqmc_tool_output.jsonl"]
    results, exit_status, _ = _parse(generate_node(command, files))
    assert exit_status == status
    assert not results


def test_refused_input(generate_node):
    """A refusal of jqmc-tool (its "Error: ..." line, an error record of type `Exit`) is ERROR_TOOL_FAILED with the
    printed message; `analyze-output` given a text log instead of a results file."""
    files = _recorded("analyze_output_log")
    (record,) = read_records(files["jqmc_tool_output.jsonl"])
    assert record["type"] == "Exit"
    assert f"Error: {record['message']}" in files["_scheduler-stderr.txt"].decode()
    results, status, message = _parse(generate_node("vmc analyze-output", files))
    assert status == 303
    assert message == f"jqmc-tool failed: Exit: {record['message']}"
    assert "is not a JSON Lines file of jqmc records" in message
    assert not results


def test_tiled_conversion_without_tiled_orbitals_is_invalid(generate_node, aiida_code_installed, aiida_localhost):
    """A conversion that asked for `tiling` but wrote untiled orbitals is not passed on as a tiled Hamiltonian."""
    files = {**_recorded("convert"), "hamiltonian_data.h5": (DATA_DIR / "H2_ecp_ccpvdz_jsd.h5").read_bytes()}
    code = aiida_code_installed(filepath_executable="/bin/true", computer=aiida_localhost)
    source = orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_cart.h5")
    node = generate_node("trexio convert-to", files, tiling=orm.List(list=[2, 1, 1]), code=code, input_file=source)
    results, status, message = _parse(node)
    assert status == 314
    assert "untiled determinant" in message
    assert not {"output_hamiltonian", "conversion_metadata", "physical_structure"} & set(results)


def test_tiled_conversion_that_hdf5_cannot_read_is_invalid(generate_node, aiida_code_installed, aiida_localhost):
    """A tiled conversion whose Hamiltonian HDF5 cannot open (e.g. cut off) is ERROR_TILING_OUTPUT_INVALID."""
    files = {**_recorded("convert"), "hamiltonian_data.h5": (DATA_DIR / "H2_ecp_ccpvdz_jsd.h5").read_bytes()[:3000]}
    code = aiida_code_installed(filepath_executable="/bin/true", computer=aiida_localhost)
    source = orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_cart.h5")
    node = generate_node("trexio convert-to", files, tiling=orm.List(list=[2, 1, 1]), code=code, input_file=source)
    results, status, _ = _parse(node)
    assert status == 314
    assert not {"output_hamiltonian", "conversion_metadata", "physical_structure"} & set(results)


def test_scheduler_verdict_is_kept(generate_node):
    """A post-processing run cut off by the scheduler (no record) keeps that verdict (e.g. the wall time)."""
    files = _recorded("mcmc_energy")
    del files["jqmc_tool_output.jsonl"]
    node = generate_node("mcmc compute-energy", files)
    node.set_exit_status(120)
    _, status, _ = _parse(node)
    assert status == 0  # the parser returns nothing, so the node keeps 120 (as JqmcParser)


def test_failed_conversion_is_not_kept(generate_node):
    """A conversion that jqmc-tool reports as failed (its error record): the file it wrote is not an output."""
    files = {**_recorded("convert_error"), "hamiltonian_data.h5": _HDF5}
    results, status, message = _parse(generate_node("trexio convert-to", files))
    assert status == 303
    assert message.startswith("jqmc-tool failed: ")
    assert "output_hamiltonian" not in results


def test_environment_from_the_record(generate_node):
    """The version and git commit of the jqmc-tool that ran are kept in output_parameters."""
    files = _recorded("mcmc_energy")
    (record,) = read_records(files["jqmc_tool_output.jsonl"])
    results, status, _ = _parse(generate_node("mcmc compute-energy", files))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert out["environment"] == {key: record["environment"][key] for key in ("jqmc_version", "git_commit")}
    assert out["non_finite_values"] == []


def test_conversion_without_output(generate_node):
    results, status, message = _parse(generate_node("trexio convert-to", _recorded("convert")))
    assert status == 312
    assert "hamiltonian_data.h5 was not written" in message
    assert "output_hamiltonian" not in results


@pytest.mark.parametrize(
    ("command", "name", "message"),
    [
        ("mcmc compute-force", "mcmc_force_disabled", "atomic_force was not enabled"),
        ("lrdmc extrapolate-energy", "extrapolate_one", "distinct lattice spacings"),
    ],
)
def test_reported_error(generate_node, command, name, message):
    """jqmc-tool's own error message is the exit message, and is kept in output_parameters."""
    results, status, exit_message = _parse(generate_node(command, _recorded(name)))
    assert status == 303
    assert message in exit_message
    assert message in results["output_parameters"]["exception"]


def test_no_record(generate_node):
    """A command that writes a record but left none (killed before it ended) did not give its result."""
    files = _recorded("mcmc_energy")
    del files["jqmc_tool_output.jsonl"]
    results, status, _ = _parse(generate_node("mcmc compute-energy", files))
    assert status == 312
    assert "output_parameters" not in results


def test_several_records_are_an_error(generate_node):
    """A job runs one command: a file with two records (e.g. a repeated submission ran two jobs in the job directory)
    is not reduced to the last one, and is an exit code, not an exception."""
    files = _recorded("mcmc_energy")
    files["jqmc_tool_output.jsonl"] = write_records(read_records(files["jqmc_tool_output.jsonl"]) * 2)
    results, status, _ = _parse(generate_node("mcmc compute-energy", files))
    assert status == 307
    assert "output_parameters" not in results


def test_line_that_is_not_json_is_an_error(generate_node):
    """A complete line that is not JSON (e.g. two jobs appending to one file at once) is an exit code."""
    files = _recorded("mcmc_energy")
    files["jqmc_tool_output.jsonl"] = b'{"record":"result","ener{"record":"result"}\n'
    _, status, _ = _parse(generate_node("mcmc compute-energy", files))
    assert status == 307


def test_not_started(generate_node):
    _, status, _ = _parse(generate_node("mcmc compute-energy", {"aiida.out": b""}))
    assert status == 305


def test_stdout_missing(generate_node):
    _, status, _ = _parse(generate_node("mcmc compute-energy", {}))
    assert status == 301


def test_orbital_selection_warnings(generate_node):
    """A QE conversion with fractional occupations at two twists: each warning jQMC logged is recorded."""
    files = {**_recorded("qe_occupation"), "hamiltonian_data.h5": _HDF5}
    results, status, _ = _parse(generate_node("qe", files, orbital_selection=orm.Str("occupation")))
    assert status == 0
    assert results["output_hamiltonian"].filename == "hamiltonian_data.h5"
    selection = results["output_parameters"]["orbital_selection"]
    assert selection["value"] == "occupation"
    expected = {
        "selected_not_fully_occupied": ["twist 0, spin up", "twist 0, spin down"],
        "fully_occupied_not_selected": ["twist 1, spin up", "twist 1, spin down"],
        "equal_occupations_split": ["twist 1, spin up", "twist 1, spin down"],
    }
    for name, where in expected.items():
        assert selection[name]["emitted"], name
        assert [next(w for w in where if w in message) for message in selection[name]["messages"]] == where, name


def test_orbital_selection_with_a_log_that_is_not_utf8(generate_node):
    """A byte that is not UTF-8 in the stdout or stderr does not stop the parser."""
    files = {**_recorded("qe_occupation"), "hamiltonian_data.h5": _HDF5}
    files["aiida.out"] = b"\xff\xfe\n" + files["aiida.out"]
    files["_scheduler-stderr.txt"] = files.get("_scheduler-stderr.txt", b"") + b"\x80\n"
    results, status, _ = _parse(generate_node("qe", files, orbital_selection=orm.Str("occupation")))
    assert status == 0
    assert results["output_hamiltonian"].filename == "hamiltonian_data.h5"


def test_orbital_selection_without_warnings(generate_node):
    """Integer occupations: the selection is recorded and no warning is."""
    files = {**_recorded("qe"), "hamiltonian_data.h5": _HDF5}
    results, status, _ = _parse(generate_node("qe", files, orbital_selection=orm.Str("occupation")))
    assert status == 0
    selection = results["output_parameters"]["orbital_selection"]
    assert selection["value"] == "occupation"
    for name in ("selected_not_fully_occupied", "fully_occupied_not_selected", "equal_occupations_split"):
        assert selection[name] == {"emitted": False, "messages": []}
