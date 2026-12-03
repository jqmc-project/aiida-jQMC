"""Tests for JqmcParser: mapping of the results files of real jqmc runs onto outputs and exit codes."""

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
import shutil

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.plugins import CalculationFactory, ParserFactory

from .conftest import DATA_DIR, read_records, recorded, write_records

JqmcCalculation = CalculationFactory("jqmc.jqmc")
JqmcParser = ParserFactory("jqmc.jqmc")


@pytest.fixture
def generate_node(aiida_localhost):
    """Create a stored CalcJobNode with a `retrieved` folder holding the given files."""

    def factory(job_type: str, files: dict[str, bytes], hamiltonian=None, verbosity=None, **options) -> orm.CalcJobNode:
        node = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:jqmc.jqmc")
        node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 2})
        for name, value in options.items():
            node.set_option(name, value)
        node.set_option("output_filename", "aiida.out")
        node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
        control = {"job_type": job_type, **({"verbosity": verbosity} if verbosity else {})}
        parameters = orm.Dict({"control": control, job_type: {}}).store()
        node.base.links.add_incoming(parameters, link_type=LinkType.INPUT_CALC, link_label="parameters")
        hamiltonian = hamiltonian or orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5")
        node.base.links.add_incoming(hamiltonian.store(), link_type=LinkType.INPUT_CALC, link_label="hamiltonian")
        node.store()

        retrieved = orm.FolderData()
        for name, content in files.items():
            retrieved.base.repository.put_object_from_bytes(content, name)
        retrieved.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
        retrieved.store()
        return node

    return factory


def _run(name: str) -> dict[str, bytes]:
    """The retrieved files of the recorded jqmc run ``name``."""
    return recorded(f"jqmc/{name}")


def _edited(name: str, edit) -> dict[str, bytes]:
    """The retrieved files of the recorded run ``name`` with ``edit(records)`` applied to its jqmc_output.jsonl.

    Used for the cases no real run produces on demand; the edit is the case under test.
    """
    files = _run(name)
    records = read_records(files["jqmc_output.jsonl"])
    edit(records)
    files["jqmc_output.jsonl"] = write_records(records)
    return files


def _parse(node, retrieved_temporary_folder=None):
    results, calcfunction = JqmcParser.parse_from_node(
        node, store_provenance=False, retrieved_temporary_folder=retrieved_temporary_folder
    )
    return results, calcfunction.exit_status, calcfunction.exit_message


def test_mcmc_finished(generate_node):
    """A completed MCMC run gives exit 0 and the final energy.

    The files in ``tests/data/jqmc`` come from real jqmc runs. Their values change between jqmc versions, so only
    their presence and the counters fixed by the input are checked.
    """
    results, status, _ = _parse(generate_node("mcmc", _run("mcmc")))
    assert status == 0
    out = results["output_parameters"].get_dict()
    for name in ("energy", "energy_error", "variance", "variance_error"):
        assert out[name] is not None and math.isfinite(out[name]), name
    assert out["mcmc_counter"] == out["mcmc_counter_target"] == 60
    assert out["stopped_by_max_time"] is False
    assert out["exception"] is None


def test_mcmc_stopped_by_max_time_is_success(generate_node):
    """Stopping on max_time is a normal end: jqmc wrote its checkpoint."""
    results, status, _ = _parse(generate_node("mcmc", _run("mcmc_max_time")))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert out["stopped_by_max_time"] is True
    # Restart of the 60-step run with num_mcmc_steps = 10**6 and max_time = 1.
    assert out["mcmc_counter_target"] == 60 + 10**6
    assert 60 < out["mcmc_counter"] < out["mcmc_counter_target"]


def test_per_rank_verbosity_reads_the_file_of_rank_0(generate_node):
    """With verbosity = "mpi-low" the stdout is empty and every rank writes its own files; rank 0 has the results."""
    files = _run("mcmc_per_rank")
    assert files["aiida.out"] == b"" and "jqmc_output.jsonl" not in files
    results, status, _ = _parse(generate_node("mcmc", files, verbosity="mpi-low"))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert out["mcmc_counter"] == 60 and math.isfinite(out["energy"])


def test_stdout_missing(generate_node):
    """No stdout in the retrieved folder."""
    _, status, _ = _parse(generate_node("mcmc", {}))
    assert status == JqmcCalculation.exit_codes.ERROR_OUTPUT_STDOUT_MISSING.status


def test_run_killed(generate_node):
    """A run killed (SIGKILL) during its sampling: the run record but neither an end nor an error record."""
    files = _run("mcmc_killed")
    assert [record["record"] for record in read_records(files["jqmc_output.jsonl"])] == ["run"]
    results, status, message = _parse(generate_node("mcmc", files))
    assert status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status
    assert "stdout and stderr" in message
    assert results["output_parameters"]["program_ended"] is False


def test_run_killed_while_writing_a_record(generate_node):
    """A run killed while it wrote a record leaves a last line without its newline: jqmc's reader ignores it, so the
    run has no end record (the killed run, with the start of an end record appended)."""
    files = _run("mcmc_killed")
    files["jqmc_output.jsonl"] += b'{"record":"end","program_ended":tr'
    results, status, _ = _parse(generate_node("mcmc", files))
    assert status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status
    assert results["output_parameters"]["program_ended"] is False


def test_run_killed_keeps_scheduler_verdict(generate_node):
    """When the scheduler already reported e.g. the wall time, the parser does not replace it."""
    node = generate_node("mcmc", _run("mcmc_killed"))
    node.set_exit_status(JqmcCalculation.exit_codes.ERROR_SCHEDULER_OUT_OF_WALLTIME.status)
    results, status, _ = _parse(node)
    assert status == 0  # the parser returns nothing, so the node keeps 120
    assert results["output_parameters"]["program_ended"] is False


@pytest.mark.parametrize("verbosity", [None, "mpi-low"])
def test_not_started(generate_node, verbosity):
    """jqmc printed nothing and wrote no results (e.g. mpirun refused to launch): not an interruption to retry."""
    stderr = b"Your job has requested more processes than the ppr for\nthis topology can support:\n"
    node = generate_node("mcmc", {"aiida.out": b"", "_scheduler-stderr.txt": stderr}, verbosity=verbosity)
    results, status, _ = _parse(node)
    assert status == JqmcCalculation.exit_codes.ERROR_NOT_STARTED.status
    assert "output_parameters" not in results


@pytest.mark.parametrize(("name", "verbosity"), [("lrdmc_tau_invalid", None), ("lrdmc_tau_invalid_per_rank", "mpi-low")])
def test_input_error_before_the_run_starts(generate_node, name, verbosity):
    """jqmc rejected `tau` before it accepted its input: a run of no job type with its error record (a ValueError) is
    an invalid input, and its output_parameters hold what jqmc wrote; with a per-rank verbosity the results are those
    of rank 0."""
    results, status, message = _parse(generate_node("lrdmc-tau", _run(name), verbosity=verbosity))
    assert status == JqmcCalculation.exit_codes.ERROR_INVALID_INPUT.status
    assert "ValueError: tau must be finite and > 0" in message
    out = results["output_parameters"].get_dict()
    assert out["job_type"] is None
    assert out["program_ended"] is False
    assert out["input_parameters"]["explicit"]["lrdmc-tau"]["tau"] == -0.1


@pytest.mark.parametrize(("name", "verbosity"), [("mcmc_killed", None), ("mcmc_per_rank", "mpi-low")])
def test_no_run_record(generate_node, name, verbosity):
    """jqmc printed its log but its results file holds no run (the results file of a recorded run is left out, as of a
    job killed before jqmc wrote its run record): there is no output_parameters; with a per-rank verbosity the stdout
    is empty and the log is that of rank 0."""
    files = {file: content for file, content in _run(name).items() if not file.endswith(".jsonl")}
    results, status, message = _parse(generate_node("mcmc", files, verbosity=verbosity))
    assert status == JqmcCalculation.exit_codes.ERROR_NO_RUN_RECORD.status
    assert "stdout and stderr" in message
    assert "output_parameters" not in results


def test_invalid_input(generate_node):
    """jqmc rejects its input with a ValueError before it samples: the exception of its error record is reported."""
    results, status, message = _parse(generate_node("mcmc", _run("mcmc_invalid")))
    assert status == JqmcCalculation.exit_codes.ERROR_INVALID_INPUT.status
    assert "num_mcmc_steps should be larger than num_mcmc_warmup_steps" in message
    assert results["output_parameters"]["exception"].startswith("ValueError")


def test_restart_on_another_number_of_ranks_is_invalid_input(generate_node):
    """jqmc rejects a restart on another number of MPI processes before it samples."""
    _, status, message = _parse(generate_node("mcmc", _run("mcmc_restart_ranks")))
    assert status == JqmcCalculation.exit_codes.ERROR_INVALID_INPUT.status
    assert "Restart MPI size mismatch" in message


def test_missing_required_key(generate_node):
    """jqmc logs a missing required key and exits (SystemExit) before it samples: an invalid input, whose message is
    the logged text."""
    results, status, message = _parse(generate_node("lrdmc-bra", _run("lrdmc_bra_invalid")))
    assert status == JqmcCalculation.exit_codes.ERROR_INVALID_INPUT.status
    assert "SystemExit: num_mcmc_per_measurement should be specified." in message
    assert b"num_mcmc_per_measurement should be specified." in _run("lrdmc_bra_invalid")["aiida.out"]
    assert results["output_parameters"]["job_type"] == "lrdmc-bra"
    assert results["output_parameters"]["exception"] == "SystemExit: num_mcmc_per_measurement should be specified."


def test_exception_during_run(generate_node):
    """An exception after sampling started is not an input error (the killed run, given an error record)."""

    def fail(records):
        records.append({"record": "error", "exception": "FloatingPointError: overflow", "type": "FloatingPointError"})
        records[-1]["message"] = "overflow"
        records[-1]["mcmc_counter"] = 1000

    _, status, message = _parse(generate_node("mcmc", _edited("mcmc_killed", fail)))
    assert status == JqmcCalculation.exit_codes.ERROR_JQMC_EXCEPTION.status
    assert "FloatingPointError: overflow" in message


def _end(records) -> dict:
    (end,) = [record for record in records if record["record"] == "end"]
    return end


def test_no_checkpoint(generate_node):
    """The program ended but did not report writing the checkpoint."""
    files = _edited("mcmc", lambda records: _end(records).update(restart_checkpoint=None))
    _, status, _ = _parse(generate_node("mcmc", files))
    assert status == JqmcCalculation.exit_codes.ERROR_NO_CHECKPOINT.status


def test_non_finite_energy(generate_node):
    """A NaN energy is a broken result: exit 320, and output_parameters can still be stored (NaN as null)."""
    files = _edited("mcmc", lambda records: _end(records).update(energy=float("nan"), energy_error=float("inf")))
    results, status, _ = _parse(generate_node("mcmc", files))
    assert status == JqmcCalculation.exit_codes.ERROR_NON_FINITE_RESULT.status
    out = results["output_parameters"]
    out.store()  # AiiDA refuses to store NaN or infinity
    assert out["energy"] is None and out["energy_error"] is None
    assert {"energy", "energy_error"} <= set(out["non_finite_values"])


def test_program_ended_overrides_scheduler_verdict(generate_node):
    """jqmc ended and wrote its checkpoint: success, even when the scheduler then reported e.g. the wall time."""
    node = generate_node("mcmc", _run("mcmc"))
    node.set_exit_status(JqmcCalculation.exit_codes.ERROR_SCHEDULER_OUT_OF_WALLTIME.status)
    exit_code = JqmcParser(node).parse()
    assert exit_code is not None and exit_code.status == 0  # explicit, so CalcJob.parse uses it over the scheduler's


def test_several_runs_in_one_file_are_an_error(generate_node):
    """A job directory holds one run: a results file with two (e.g. a repeated submission ran two jobs in it) is not
    reduced to the last one, and is an exit code, not an exception."""
    files = _run("mcmc")
    files["jqmc_output.jsonl"] += _run("mcmc_max_time")["jqmc_output.jsonl"]
    results, status, _ = _parse(generate_node("mcmc", files))
    assert status == JqmcCalculation.exit_codes.ERROR_OUTPUT_MALFORMED.status == 307
    assert "output_parameters" not in results


@pytest.mark.parametrize("line", [b'{"record":"step","st{"record":"end"}\n', b"[1]\n", b"{}\n"])
def test_line_that_is_not_a_record_is_an_error(generate_node, line):
    """A complete line that is not a record (e.g. two jobs appending to one file at once) is an exit code."""
    files = _run("mcmc")
    first, rest = files["jqmc_output.jsonl"].split(b"\n", 1)
    files["jqmc_output.jsonl"] = first + b"\n" + line + rest
    _, status, _ = _parse(generate_node("mcmc", files))
    assert status == JqmcCalculation.exit_codes.ERROR_OUTPUT_MALFORMED.status


def _retrieve_dumps(folder, steps) -> None:
    """Put the dumps of ``steps`` into the retrieved temporary ``folder``, as the retrieval of the job would."""
    for step in steps:
        shutil.copy(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5", folder / f"hamiltonian_data_opt_step_{step}.h5")


@pytest.mark.parametrize(("name", "verbosity", "steps"), [("vmc", None, 3), ("vmc_per_rank", "mpi-low", 2)])
def test_vmc_output_hamiltonian(generate_node, tmp_path, name, verbosity, steps):
    """VMC attaches the last dumped Hamiltonian (the one file retrieved by default) under its own name, also as
    `output_hamiltonians` under the step jqmc recorded it in."""
    _retrieve_dumps(tmp_path, [steps])
    results, status, _ = _parse(generate_node("vmc", _run(name), verbosity=verbosity), str(tmp_path))
    assert status == 0
    out = results["output_parameters"].get_dict()
    assert out["num_steps"] == steps
    assert results["output_hamiltonian"].filename == f"hamiltonian_data_opt_step_{steps}.h5"
    assert list(results["output_hamiltonians"]) == [f"step_{steps}"]
    assert results["output_hamiltonians"][f"step_{steps}"].filename == results["output_hamiltonian"].filename
    assert "steps" not in out and out["last_step"]["step"] == steps


def test_vmc_all_hamiltonians(generate_node, tmp_path):
    """With `all_hamiltonians`, every dump is stored under its step; the last one is also `output_hamiltonian`."""
    dumps = [f"hamiltonian_data_opt_step_{step}.h5" for step in (1, 2, 3)]
    _retrieve_dumps(tmp_path, [1, 2, 3])
    node = generate_node("vmc", _run("vmc"), all_hamiltonians=True)
    results, status, _ = _parse(node, str(tmp_path))
    assert status == 0
    assert results["output_parameters"]["dumped_hamiltonians"] == dumps
    stored = results["output_hamiltonians"]
    assert sorted(stored) == ["step_1", "step_2", "step_3"]
    assert stored["step_3"].get_content("rb") == results["output_hamiltonian"].get_content("rb")
    assert [stored[f"step_{step}"].filename for step in (1, 2, 3)] == dumps


def test_vmc_all_hamiltonians_with_a_dump_not_retrieved(generate_node, tmp_path):
    """With `all_hamiltonians`, every dump jqmc reported must have been retrieved; those retrieved are stored."""
    _retrieve_dumps(tmp_path, [1, 3])
    node = generate_node("vmc", _run("vmc"), all_hamiltonians=True)
    results, status, _ = _parse(node, str(tmp_path))
    assert status == JqmcCalculation.exit_codes.ERROR_OUTPUT_HAMILTONIAN_MISSING.status
    assert sorted(results["output_hamiltonians"]) == ["step_1", "step_3"]


def test_vmc_output_hamiltonian_missing(generate_node, tmp_path):
    """The last dump was not retrieved, even though an earlier one was (which is stored)."""
    _retrieve_dumps(tmp_path, [2])
    results, status, _ = _parse(generate_node("vmc", _run("vmc")), str(tmp_path))
    assert status == JqmcCalculation.exit_codes.ERROR_OUTPUT_HAMILTONIAN_MISSING.status
    assert "output_hamiltonian" not in results
    assert list(results["output_hamiltonians"]) == ["step_2"]


def _dumps(name: str) -> dict[int, str]:
    """The Hamiltonians the recorded VMC run ``name`` dumped, by the step whose record names them."""
    records = read_records(_run(name)["jqmc_output.jsonl"])
    return {r["step"]: r["dumped_hamiltonian"] for r in records if r["record"] == "step" and r["dumped_hamiltonian"]}


@pytest.mark.parametrize("all_hamiltonians", [False, True])
def test_vmc_exception_keeps_the_dumps(generate_node, tmp_path, all_hamiltonians):
    """A VMC run whose optimization diverged until jqmc rejected a negative `jastrow_2b_param` (304) stores, as a
    run that ended does, its output_parameters and every dump retrieved under the step jqmc recorded it in (by
    default the last one, with `all_hamiltonians` every one); the last one is also `output_hamiltonian`. Its step
    records are in the stored results file."""
    from aiida_jqmc.statistics import retrieved_job_results

    dumps = _dumps("vmc_pbc_restart_diverged")
    assert len(dumps) >= 2
    _retrieve_dumps(tmp_path, dumps if all_hamiltonians else [max(dumps)])
    node = generate_node("vmc", _run("vmc_pbc_restart_diverged"), all_hamiltonians=all_hamiltonians)
    results, status, message = _parse(node, str(tmp_path))
    assert status == JqmcCalculation.exit_codes.ERROR_JQMC_EXCEPTION.status
    assert "ValueError: jastrow_2b_param" in message and "must be non-negative" in message
    expected = dumps if all_hamiltonians else [max(dumps)]
    stored = {key: hamiltonian.filename for key, hamiltonian in results["output_hamiltonians"].items()}
    assert stored == {f"step_{step}": dumps[step] for step in expected}
    assert results["output_hamiltonian"].filename == dumps[max(dumps)]
    out = results["output_parameters"].get_dict()
    steps = retrieved_job_results(node.outputs.retrieved, "jqmc_output.jsonl")["steps"]
    assert out["num_steps"] == len(steps) and out["last_step"]["step"] == steps[-1]["step"]
    assert steps[-1]["step"] >= max(dumps)  # it failed after its last dump


def test_vmc_killed_keeps_the_dumps_of_its_completed_steps(generate_node, tmp_path):
    """A VMC run killed (SIGKILL) during its optimization (302) lists its dumps in the records of its completed steps
    only (the run-level list is written with the end or error record): those are stored."""
    dumps = _dumps("vmc_pbc_restart_killed")
    assert dumps
    _retrieve_dumps(tmp_path, dumps)
    results, status, _ = _parse(generate_node("vmc", _run("vmc_pbc_restart_killed"), all_hamiltonians=True), str(tmp_path))
    assert status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status
    assert results["output_parameters"]["dumped_hamiltonians"] == []
    assert set(results["output_hamiltonians"]) == {f"step_{step}" for step in dumps}
    assert results["output_hamiltonian"].filename == dumps[max(dumps)]


def test_twist_average_finished(generate_node, twist_hamiltonian):
    """A twist run logs no checkpoint line; its BZ-averaged result marks it complete (8 twists)."""
    results, status, _ = _parse(generate_node("mcmc", _run("mcmc_twist_stress_mpc_high"), hamiltonian=twist_hamiltonian))
    assert status == 0
    assert len(results["output_parameters"]["twist_average"]["per_twist"]) == 8


def test_twist_average_vmc_finished(generate_node, twist_hamiltonian, tmp_path):
    """A twist VMC has no BZ-averaged energy to report: it is complete without one, and its combined dump is
    the output Hamiltonian."""
    with twist_hamiltonian.as_path() as path:
        shutil.copy(path, tmp_path / "hamiltonian_data_opt_step_1.h5")
    node = generate_node("vmc", _run("vmc_twist_low"), hamiltonian=twist_hamiltonian)
    results, status, _ = _parse(node, str(tmp_path))
    assert status == 0
    assert results["output_parameters"]["twist_average"] is None
    assert results["output_hamiltonian"].filename == "hamiltonian_data_opt_step_1.h5"


def test_twist_average_stopped_by_max_time(generate_node, twist_hamiltonian):
    """jqmc ends a run whose twists max_time stopped; such a run is not complete."""
    _, status, _ = _parse(generate_node("mcmc", _run("mcmc_twist_stopped"), hamiltonian=twist_hamiltonian))
    assert status == JqmcCalculation.exit_codes.ERROR_TWIST_STOPPED_EARLY.status


def test_twist_average_stopped_on_another_rank_without_result(generate_node, twist_hamiltonian):
    """A twist stopped on another rank before enough samples: listed in incomplete_twists only, no average."""

    def stop(records):
        _end(records).update(
            twist_average=None, incomplete_twists=[{"twist": 1, "stopped_by": "max_time", "steps": 5, "requested_steps": 40}]
        )

    files = _edited("mcmc_twist_stress_mpc_high", stop)
    _, status, _ = _parse(generate_node("mcmc", files, hamiltonian=twist_hamiltonian))
    assert status == JqmcCalculation.exit_codes.ERROR_TWIST_STOPPED_EARLY.status


def test_twist_average_without_result(generate_node, twist_hamiltonian):
    files = _edited("mcmc_twist_stress_mpc_high", lambda records: _end(records).update(twist_average=None))
    _, status, _ = _parse(generate_node("mcmc", files, hamiltonian=twist_hamiltonian))
    assert status == JqmcCalculation.exit_codes.ERROR_TWIST_RESULT_MISSING.status
