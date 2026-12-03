"""JqmcRestartWorkChain without a jqmc run: its helpers, and the decisions it takes before or between jobs."""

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
from aiida import orm

from aiida_jqmc.schemas import output_parameters_schema


def test_vmc_output_parameters_hold_no_step_series():
    """output_parameters of VMC (also of a JqmcRestartWorkChain, the last job's) has the number of steps and the
    last step, not the records of every step (aiida_jqmc.statistics.vmc_steps reads those from the results files)."""
    schema = output_parameters_schema("vmc")
    assert "steps" not in schema["properties"] and "num_jobs" not in schema["properties"]
    assert {"num_steps", "last_step"} <= set(schema["required"])


def test_parent_that_did_not_finish_is_rejected(jqmc_code, hamiltonian, options, tmp_path):
    """The parent JqmcCalculation did not finish successfully, so there is no counter to count the target from: 410."""
    from aiida.engine import run_get_node
    from aiida.plugins import WorkflowFactory

    from .conftest import jqmc_remote_folder

    JqmcRestartWorkChain = WorkflowFactory("jqmc.restart")
    parent = jqmc_remote_folder(jqmc_code.computer, hamiltonian, tmp_path, finished=False)
    parameters = orm.Dict({"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}})
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={"code": jqmc_code, "parameters": parameters, "parent_folder": parent, "metadata": {"options": options}},
    )
    assert node.exit_status == JqmcRestartWorkChain.exit_codes.ERROR_PARENT_COUNTER_UNKNOWN.status
    assert not node.called


def test_parent_folder_not_from_a_jqmc_calculation_is_rejected(jqmc_code, options, tmp_path):
    """The work chain validates its `jqmc` inputs as JqmcCalculation does: a hand-made remote folder is no parent."""
    import pytest
    from aiida.engine import run_get_node
    from aiida.plugins import WorkflowFactory

    JqmcRestartWorkChain = WorkflowFactory("jqmc.restart")
    parent = orm.RemoteData(computer=jqmc_code.computer, remote_path=str(tmp_path)).store()
    parameters = orm.Dict({"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}})
    with pytest.raises(ValueError, match="must be the `remote_folder` of a JqmcCalculation"):
        run_get_node(
            JqmcRestartWorkChain,
            jqmc={"code": jqmc_code, "parameters": parameters, "parent_folder": parent, "metadata": {"options": options}},
        )


def test_job_without_progress_ends_the_work_chain(aiida_code_installed, aiida_localhost, tmp_path):
    """A job that ends normally without advancing the counter stops the work chain (411) instead of looping.

    The code replays the recorded files of an MCMC restart stopped by max_time, so every job reports the same counter.
    """
    import stat

    from aiida.engine import run_get_node
    from aiida.plugins import WorkflowFactory

    from .conftest import DATA_DIR

    JqmcRestartWorkChain = WorkflowFactory("jqmc.restart")
    replay = tmp_path / "replay.sh"
    run = DATA_DIR / "jqmc" / "mcmc_max_time"
    replay.write_text(f'#!/bin/bash\ncp "{run / "jqmc_output.jsonl"}" .\ncat "{run / "aiida.out"}"\n')
    replay.chmod(replay.stat().st_mode | stat.S_IEXEC)
    code = aiida_code_installed(filepath_executable=str(replay), computer=aiida_localhost, with_mpi=False)
    options = {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}, "withmpi": False, "max_wallclock_seconds": 3600}
    parameters = orm.Dict({"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 10**7}})
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": code,
            "parameters": parameters,
            "hamiltonian": orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5"),
            "metadata": {"options": options},
        },
    )
    assert node.exit_status == JqmcRestartWorkChain.exit_codes.ERROR_NO_PROGRESS.status
    first, second = sorted(node.called, key=lambda job: job.ctime)
    assert first.is_finished_ok and second.is_finished_ok
    assert second.outputs.output_parameters["mcmc_counter"] == first.outputs.output_parameters["mcmc_counter"]


def test_work_chain_exposes_the_outputs_of_its_last_job(aiida_code_installed, aiida_localhost, tmp_path):
    """A run that reaches its target returns the outputs of its job; an MCMC run has no `output_hamiltonians`.

    The code replays the recorded files of a 60-step MCMC run.
    """
    import stat

    from aiida.engine import run_get_node
    from aiida.plugins import WorkflowFactory

    from .conftest import DATA_DIR

    JqmcRestartWorkChain = WorkflowFactory("jqmc.restart")
    replay = tmp_path / "replay.sh"
    run = DATA_DIR / "jqmc" / "mcmc"
    replay.write_text(f'#!/bin/bash\ncp "{run / "jqmc_output.jsonl"}" .\ncat "{run / "aiida.out"}"\n')
    replay.chmod(replay.stat().st_mode | stat.S_IEXEC)
    code = aiida_code_installed(filepath_executable=str(replay), computer=aiida_localhost, with_mpi=False)
    options = {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}, "withmpi": False, "max_wallclock_seconds": 3600}
    parameters = orm.Dict({"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}})
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": code,
            "parameters": parameters,
            "hamiltonian": orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5"),
            "metadata": {"options": options},
        },
    )
    assert node.is_finished_ok, (node.exit_status, node.exit_message)
    (job,) = node.called
    assert node.outputs.output_parameters.uuid == job.outputs.output_parameters.uuid
    assert node.outputs.remote_folder.uuid == job.outputs.remote_folder.uuid
    assert "output_hamiltonians" not in node.outputs


def _replaying_code(aiida_code_installed, aiida_localhost, tmp_path, script: str):
    """A serial code whose executable is the bash ``script``, run in the job directory."""
    import stat

    executable = tmp_path / "replay.sh"
    executable.write_text(f"#!/bin/bash\n{script}\n")
    executable.chmod(executable.stat().st_mode | stat.S_IEXEC)
    return aiida_code_installed(filepath_executable=str(executable), computer=aiida_localhost, with_mpi=False)


def _run_mcmc_work_chain(code):
    from aiida.engine import run_get_node
    from aiida.plugins import WorkflowFactory

    from .conftest import DATA_DIR

    options = {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}, "withmpi": False, "max_wallclock_seconds": 3600}
    _, node = run_get_node(
        WorkflowFactory("jqmc.restart"),
        jqmc={
            "code": code,
            "parameters": orm.Dict({"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}}),
            "hamiltonian": orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5"),
            "metadata": {"options": options},
        },
    )
    return node, sorted(node.called, key=lambda job: job.ctime)


def test_job_without_run_record_is_resubmitted_once(aiida_code_installed, aiida_localhost, tmp_path):
    """A job whose results file holds no run although jqmc printed its log (306) is resubmitted unchanged.

    The first call prints the log of a recorded run without its results file (as a job killed before jqmc wrote its
    run record); the second replays the recorded files of a 60-step MCMC run.
    """
    from aiida.plugins import CalculationFactory

    from .conftest import DATA_DIR

    killed, mcmc, marker = DATA_DIR / "jqmc" / "mcmc_killed", DATA_DIR / "jqmc" / "mcmc", tmp_path / "called"
    script = (
        f'if [ ! -e "{marker}" ]; then touch "{marker}"; cat "{killed / "aiida.out"}"; exit 1; fi\n'
        f'cp "{mcmc / "jqmc_output.jsonl"}" .\ncat "{mcmc / "aiida.out"}"'
    )
    node, (first, second) = _run_mcmc_work_chain(_replaying_code(aiida_code_installed, aiida_localhost, tmp_path, script))
    assert node.is_finished_ok, (node.exit_status, node.exit_message)
    assert first.exit_status == CalculationFactory("jqmc.jqmc").exit_codes.ERROR_NO_RUN_RECORD.status
    assert second.is_finished_ok
    assert second.inputs.parameters.get_dict() == first.inputs.parameters.get_dict()
    assert node.outputs.output_parameters.uuid == second.outputs.output_parameters.uuid


def test_second_job_without_run_record_stops_the_work_chain(aiida_code_installed, aiida_localhost, tmp_path):
    """A second job in a row without a run record ends the work chain with that exit code (306)."""
    from aiida.plugins import CalculationFactory

    from .conftest import DATA_DIR

    script = f'cat "{DATA_DIR / "jqmc" / "mcmc_killed" / "aiida.out"}"; exit 1'
    node, jobs = _run_mcmc_work_chain(_replaying_code(aiida_code_installed, aiida_localhost, tmp_path, script))
    no_run_record = CalculationFactory("jqmc.jqmc").exit_codes.ERROR_NO_RUN_RECORD
    assert (node.exit_status, node.exit_message) == (no_run_record.status, no_run_record.message)
    assert [job.exit_status for job in jobs] == [no_run_record.status] * 2


def test_job_with_two_runs_in_its_results_file_stops_the_work_chain(aiida_code_installed, aiida_localhost, tmp_path):
    """A job whose results file holds two runs (307, e.g. a repeated submission ran two jobs in its directory) is a
    failure the work chain does not handle: it stops at once (402) with the outputs of that job, without a
    resubmission."""
    from aiida.plugins import CalculationFactory, WorkflowFactory

    from .conftest import DATA_DIR

    results, log = DATA_DIR / "jqmc" / "mcmc" / "jqmc_output.jsonl", DATA_DIR / "jqmc" / "mcmc" / "aiida.out"
    script = f'cat "{results}" "{results}" > jqmc_output.jsonl\ncat "{log}"'
    node, jobs = _run_mcmc_work_chain(_replaying_code(aiida_code_installed, aiida_localhost, tmp_path, script))
    assert node.exit_status == WorkflowFactory("jqmc.restart").exit_codes.ERROR_UNHANDLED_FAILURE.status
    assert [job.exit_status for job in jobs] == [CalculationFactory("jqmc.jqmc").exit_codes.ERROR_OUTPUT_MALFORMED.status]
    assert "output_parameters" not in node.outputs and node.outputs.retrieved.uuid == jobs[0].outputs.retrieved.uuid


def _replaying_vmc_code(aiida_code_installed, aiida_localhost, tmp_path, runs: list[str]):
    """A serial code that replays on its i-th call the recorded jqmc run ``runs[i]``: its results file, its log, and a
    stand-in file (the H2 Hamiltonian) for every Hamiltonian its log reports dumped, which the job retrieves."""
    from .conftest import DATA_DIR

    names = " ".join(f'"{DATA_DIR / "jqmc" / run}"' for run in runs)
    calls = tmp_path / "calls"
    script = (
        f'runs=({names}); n=$(cat "{calls}" 2>/dev/null || echo 0); echo $((n + 1)) > "{calls}"; run=${{runs[$n]}}\n'
        'cp "$run/jqmc_output.jsonl" .\n'
        f'for name in $(grep -o "hamiltonian_data_opt_step_[0-9]*\\.h5" "$run/aiida.out" | sort -u); do\n'
        f'  cp "{DATA_DIR / "H2_ecp_ccpvdz_jsd.h5"}" "$name"\n'
        "done\n"
        'cat "$run/aiida.out"'
    )
    return _replaying_code(aiida_code_installed, aiida_localhost, tmp_path, script)


def _run_vmc_work_chain(code, all_hamiltonians: bool):
    from aiida.engine import run_get_node
    from aiida.plugins import WorkflowFactory

    from .conftest import DATA_DIR

    options = {
        "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
        "withmpi": False,
        "max_wallclock_seconds": 3600,
        "all_hamiltonians": all_hamiltonians,
    }
    _, node = run_get_node(
        WorkflowFactory("jqmc.restart"),
        jqmc={
            "code": code,
            "parameters": orm.Dict({"control": {"job_type": "vmc"}, "vmc": {"num_opt_steps": 40}}),
            "hamiltonian": orm.SinglefileData(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5"),
            "metadata": {"options": options},
        },
    )
    return node, sorted(node.called, key=lambda job: job.ctime)


def _uuids(hamiltonians) -> dict[str, str]:
    return {step: hamiltonian.uuid for step, hamiltonian in hamiltonians.items()}


def _steps(node) -> list[int]:
    from aiida_jqmc.statistics import vmc_steps

    return [step["step"] for step in vmc_steps(node)]


@pytest.mark.parametrize("all_hamiltonians", [False, True])
def test_vmc_work_chain_stopped_by_an_exception_keeps_the_dumps_of_every_job(
    aiida_code_installed, aiida_localhost, tmp_path, all_hamiltonians
):
    """The second job of a VMC run diverged: jqmc rejected a negative `jastrow_2b_param` (304), which the work chain
    does not handle (402). The work chain still exposes the outputs of that job, the dumps of both jobs (by default
    the last one of each, with `all_hamiltonians` every one), and `vmc_steps` gives the steps of both.

    The code replays the recorded Li runs `vmc_pbc` (6 steps: it ends before the target, as a job stopped on
    max_time does) and `vmc_pbc_restart_diverged` (its restart).
    """
    from aiida.plugins import CalculationFactory, WorkflowFactory

    from aiida_jqmc.statistics import job_results

    runs = ["vmc_pbc", "vmc_pbc_restart_diverged"]
    node, (first, second) = _run_vmc_work_chain(
        _replaying_vmc_code(aiida_code_installed, aiida_localhost, tmp_path, runs), all_hamiltonians
    )
    assert node.exit_status == WorkflowFactory("jqmc.restart").exit_codes.ERROR_UNHANDLED_FAILURE.status
    assert first.is_finished_ok
    assert second.exit_status == CalculationFactory("jqmc.jqmc").exit_codes.ERROR_JQMC_EXCEPTION.status
    assert "jastrow_2b_param" in second.exit_message
    assert node.outputs.output_parameters.uuid == second.outputs.output_parameters.uuid
    assert node.outputs.retrieved.uuid == second.outputs.retrieved.uuid
    dumps = {**_uuids(first.outputs.output_hamiltonians), **_uuids(second.outputs.output_hamiltonians)}
    assert _uuids(node.outputs.output_hamiltonians) == dumps
    dumped = [step for step in job_results(second)["steps"] if step["dumped_hamiltonian"]]
    assert len(dumped) >= 2  # the run dumped several Hamiltonians before it failed
    assert len(second.outputs.output_hamiltonians) == (len(dumped) if all_hamiltonians else 1)
    assert _steps(node) == _steps(first) + _steps(second)


def test_vmc_work_chain_stopped_by_repeated_crashes_keeps_the_dumps_of_its_run(aiida_code_installed, aiida_localhost, tmp_path):
    """Two restarts of a VMC run in a row were killed (302): the work chain resubmits the first one and stops on the
    second one (413). It exposes the outputs of the last job, and the dumps and steps of its run: the job that
    finished and the last one, not the killed job that was resubmitted.

    The code replays the recorded Li runs `vmc_pbc` and twice `vmc_pbc_restart_killed` (its restart, killed).
    """
    from aiida.plugins import CalculationFactory, WorkflowFactory

    runs = ["vmc_pbc", "vmc_pbc_restart_killed", "vmc_pbc_restart_killed"]
    node, (first, second, third) = _run_vmc_work_chain(
        _replaying_vmc_code(aiida_code_installed, aiida_localhost, tmp_path, runs), all_hamiltonians=True
    )
    assert node.exit_status == WorkflowFactory("jqmc.restart").exit_codes.ERROR_REPEATED_CRASH.status
    incomplete = CalculationFactory("jqmc.jqmc").exit_codes.ERROR_RUN_INCOMPLETE.status
    assert first.is_finished_ok and second.exit_status == third.exit_status == incomplete
    assert node.outputs.output_parameters.uuid == third.outputs.output_parameters.uuid
    assert second.outputs.output_hamiltonians
    dumps = {**_uuids(first.outputs.output_hamiltonians), **_uuids(third.outputs.output_hamiltonians)}
    assert _uuids(node.outputs.output_hamiltonians) == dumps
    assert _steps(node) == _steps(first) + _steps(third)
