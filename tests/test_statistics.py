"""Tests for the run-length estimate."""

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

import pytest

from aiida_jqmc.statistics import additional_steps_for_target_error

from .conftest import read_records, recorded, write_records


def test_halving_the_error_needs_four_times_the_measurements():
    # 1000 steps, 100 of them warmup: 900 used; error / 2 -> 3600 used -> 2700 more.
    assert additional_steps_for_target_error(1000, 100, 2.0e-4, 1.0e-4) == 2700


def test_target_already_reached():
    assert additional_steps_for_target_error(1000, 100, 1.0e-4, 2.0e-4) == 0


@pytest.mark.parametrize(
    ("args", "message"),
    [((1000, 100, 1e-4, 0.0), "target_error"), ((1000, 100, 0.0, 1e-4), "current_error"), ((50, 100, 1e-4, 1e-5), "warmup")],
)
def test_invalid(args, message):
    with pytest.raises(ValueError, match=message):
        additional_steps_for_target_error(*args)


def test_energy_slope_of_a_straight_line():
    from aiida_jqmc.statistics import energy_slope

    slope, error = energy_slope([-1.0, -1.1, -1.2, -1.3], [0.01, 0.01, 0.01, 0.01])
    assert slope == pytest.approx(-0.1)
    assert error > 0


def _renumbered(files: dict[str, bytes], shift: int) -> dict[str, bytes]:
    """The files of a recorded VMC job with its step numbers moved by ``shift`` (as a continuation job)."""
    records = read_records(files["jqmc_output.jsonl"])
    for record in records:
        if record["record"] == "step":
            record["step"] += shift
    return {**files, "jqmc_output.jsonl": write_records(records)}


@pytest.fixture
def vmc_job(aiida_localhost):
    """A stored VMC CalcJobNode whose retrieved folder holds the given files, finished with output_parameters."""
    from aiida import orm
    from aiida.common.links import LinkType
    from aiida.engine import ProcessState

    def factory(files: dict[str, bytes], caller=None, exit_status: int = 0) -> orm.CalcJobNode:
        node = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:jqmc.jqmc")
        node.set_option("output_filename", "aiida.out")
        node.set_process_state(ProcessState.FINISHED)
        node.set_exit_status(exit_status)
        parameters = orm.Dict({"control": {"job_type": "vmc"}, "vmc": {}}).store()
        node.base.links.add_incoming(parameters, link_type=LinkType.INPUT_CALC, link_label="parameters")
        if caller is not None:
            node.base.links.add_incoming(caller, link_type=LinkType.CALL_CALC, link_label="CALL")
        node.store()
        retrieved = orm.FolderData()
        for name, content in files.items():
            retrieved.base.repository.put_object_from_bytes(content, name)
        retrieved.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
        retrieved.store()
        output = orm.Dict({"job_type": "vmc"})
        output.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="output_parameters")
        output.store()
        return node

    return factory


def test_vmc_steps_are_read_again_from_the_results_file(vmc_job):
    """One job: the step records of its results file; a restart work chain: its successful jobs in order, joined by
    step number (a step done again keeps the later record); a failed job is left out."""
    from aiida import orm

    from aiida_jqmc.statistics import vmc_steps

    files = recorded("jqmc/vmc")
    single = vmc_steps(vmc_job(files))
    assert [step["step"] for step in single] == [1, 2, 3]
    assert all(step["energy"] < 0 for step in single)

    chain = orm.WorkflowNode(process_type="aiida.workflows:jqmc.restart").store()
    vmc_job(files, caller=chain)
    vmc_job(_renumbered(files, 10), caller=chain, exit_status=300)  # failed: not part of the run
    vmc_job(_renumbered(files, 2), caller=chain)  # steps 3, 4, 5
    steps = vmc_steps(chain)
    assert [step["step"] for step in steps] == [1, 2, 3, 4, 5]
    assert steps[2] == {**single[0], "step": 3}  # step 3 of the later job (its first step)


def test_vmc_steps_of_a_restart_continue_the_counter(vmc_job):
    """A real restart (two more steps from the 3-step checkpoint) numbers its steps from 4."""
    from aiida import orm

    from aiida_jqmc.statistics import vmc_steps

    chain = orm.WorkflowNode(process_type="aiida.workflows:jqmc.restart").store()
    vmc_job(recorded("jqmc/vmc_high"), caller=chain)
    vmc_job(recorded("jqmc/vmc_restart_low"), caller=chain)
    assert [step["step"] for step in vmc_steps(chain)] == [1, 2, 3, 4, 5]


def test_vmc_indicators_join_runs(vmc_job):
    from aiida_jqmc.statistics import vmc_indicators, vmc_steps

    files = recorded("jqmc/vmc")
    last = vmc_steps(vmc_job(files))[-1]
    out = vmc_indicators([vmc_job(files), vmc_job(_renumbered(files, 3))], window=3)
    assert out["steps"] == [4, 5, 6]
    assert out["signal_to_noise_last"] == last["signal_to_noise_ratio"]
    assert out["energy_last"] == last["energy"]


@pytest.fixture
def finished(aiida_localhost):
    """A stored calculation with the given input parameters and output_parameters."""
    from aiida import orm
    from aiida.common.links import LinkType

    def factory(parameters: dict, results: dict):
        node = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:jqmc.jqmc")
        node.base.links.add_incoming(orm.Dict(parameters).store(), link_type=LinkType.INPUT_CALC, link_label="parameters")
        node.store()
        output = orm.Dict(results)
        output.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="output_parameters")
        output.store()
        return node

    return factory


def test_steps_to_target_error_reads_the_calculation(finished):
    from aiida_jqmc.statistics import steps_to_target_error

    node = finished(
        {"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_warmup_steps": 100}},
        {"job_type": "mcmc", "mcmc_counter": 1000, "energy_error": 2.0e-4},
    )
    assert steps_to_target_error(node, 1.0e-4) == 2700
    lrdmc = finished(
        {"control": {"job_type": "lrdmc-tau"}, "lrdmc-tau": {"num_gfmc_warmup_steps": 50}},
        {"job_type": "lrdmc-tau", "gfmc_counter": 250, "energy_error": 3.0e-4},
    )
    assert steps_to_target_error(lrdmc, 1.0e-4) == 1600  # 200 used -> 1800


def test_vmc_sampling_steps_for_target_error_reads_the_last_step(finished):
    from aiida_jqmc.statistics import vmc_sampling_steps_for_target_error

    node = finished(
        {"control": {"job_type": "vmc"}, "vmc": {}},
        {"job_type": "vmc", "last_step": {"step": 1, "energy_error": 4e-3, "num_mcmc_steps": 130, "num_mcmc_warmup_steps": 30}},
    )
    # 100 used samples at 4e-3 -> 1600 for 1e-3, plus the warmup
    assert vmc_sampling_steps_for_target_error(node, 1e-3) == 1630


def test_steps_to_target_error_rejects_vmc(finished):
    from aiida_jqmc.statistics import steps_to_target_error

    node = finished({"control": {"job_type": "vmc"}, "vmc": {}}, {"job_type": "vmc", "energy_error": None})
    with pytest.raises(ValueError, match="Only mcmc and lrdmc"):
        steps_to_target_error(node, 1e-3)


def test_error_of_error():
    from aiida_jqmc.statistics import error_of_error

    assert error_of_error(1.0, 3) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        error_of_error(1.0, 1)


def test_crossing():
    from aiida_jqmc.statistics import crossing

    assert crossing([1.2, 1.5, 1.8], [0.71, 0.65, 0.61], 0.65) == pytest.approx(1.5)
    assert crossing([1.8, 1.2, 1.5], [0.61, 0.71, 0.65], 0.68) == pytest.approx(1.35)  # unsorted input
    assert crossing([1.2, 1.5], [0.71, 0.65], 0.5) is None  # not bracketed


def test_extrapolation_error_factor():
    from aiida_jqmc.statistics import extrapolation_error_factor

    grid = [0.10, 0.15, 0.20, 0.25, 0.30]
    assert extrapolation_error_factor(grid, 1) == pytest.approx(0.834, abs=1e-3)
    assert extrapolation_error_factor(grid, 2) == pytest.approx(1.406, abs=1e-3)
    with pytest.raises(ValueError):
        extrapolation_error_factor([0.1, 0.2], 2)


@pytest.mark.parametrize("error", [0.0, -0.01, float("nan"), float("inf")])
def test_energy_slope_rejects_an_error_that_is_not_finite_and_positive(error):
    """No error bar is substituted: a step without a usable one is the caller's to drop."""
    from aiida_jqmc.statistics import energy_slope

    with pytest.raises(ValueError, match="finite and positive"):
        energy_slope([-1.0, -1.1, -1.2], [0.01, error, 0.01])


def test_job_results_from_a_node_or_from_files(vmc_job, tmp_path):
    """The full results of a job, the same from its node and from its files."""
    from aiida_jqmc.statistics import job_results, read_job_results

    files = recorded("jqmc/vmc")
    (tmp_path / "jqmc_output.jsonl").write_bytes(files["jqmc_output.jsonl"])
    from_files = read_job_results(tmp_path, "jqmc_output.jsonl")
    assert [step["step"] for step in from_files["steps"]] == [1, 2, 3]
    assert from_files["exception"] is None
    assert job_results(vmc_job(files)) == from_files


def test_read_job_results_of_a_failed_run(tmp_path):
    """The exception of the error record is the key `exception`; a run without results raises NoRunRecordError."""
    from aiida_jqmc.statistics import NoRunRecordError, read_job_results

    (tmp_path / "jqmc_output.jsonl").write_bytes(recorded("jqmc/mcmc_invalid")["jqmc_output.jsonl"])
    results = read_job_results(tmp_path, "jqmc_output.jsonl")
    assert results["exception"] == "ValueError: num_mcmc_steps should be larger than num_mcmc_warmup_steps"
    assert results["program_ended"] is False
    with pytest.raises(NoRunRecordError, match="not written"):
        read_job_results(tmp_path, "jqmc_output_mpirank_0.jsonl")
    (tmp_path / "empty.jsonl").write_bytes(b"")
    with pytest.raises(NoRunRecordError, match="holds no record"):
        read_job_results(tmp_path, "empty.jsonl")


def test_read_job_results_of_two_runs_is_an_error(tmp_path):
    """Two runs in one file (two jobs in one directory) are not reduced to the last one."""
    from aiida_jqmc.statistics import MalformedOutputError, read_job_results

    content = recorded("jqmc/mcmc")["jqmc_output.jsonl"] + recorded("jqmc/mcmc_max_time")["jqmc_output.jsonl"]
    (tmp_path / "jqmc_output.jsonl").write_bytes(content)
    with pytest.raises(MalformedOutputError):
        read_job_results(tmp_path, "jqmc_output.jsonl")


def test_read_job_results_of_a_line_that_is_not_a_record_is_an_error(tmp_path):
    """A complete line that is not JSON is MalformedOutputError, not jqmc's reader error."""
    from aiida_jqmc.statistics import MalformedOutputError, read_job_results

    (tmp_path / "jqmc_output.jsonl").write_bytes(recorded("jqmc/mcmc")["jqmc_output.jsonl"] + b'{"record":"en\n')
    with pytest.raises(MalformedOutputError):
        read_job_results(tmp_path, "jqmc_output.jsonl")
