"""End-to-end tests of JqmcRestartWorkChain on localhost (2 MPI processes)."""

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

import stat

import pytest
from aiida import orm
from aiida.engine import run_get_node
from aiida.plugins import CalculationFactory, WorkflowFactory

from aiida_jqmc.statistics import vmc_steps

from .conftest import keep_logs_of_failed_jobs, which_or_skip

JqmcCalculation = CalculationFactory("jqmc.jqmc")
JqmcRestartWorkChain = WorkflowFactory("jqmc.restart")

pytestmark = pytest.mark.slow


def _mcmc(num_mcmc_steps: int) -> orm.Dict:
    return orm.Dict(
        {
            "control": {"job_type": "mcmc", "number_of_walkers": 4, "mcmc_seed": 1},
            "mcmc": {"num_mcmc_steps": num_mcmc_steps, "num_mcmc_warmup_steps": 30, "num_mcmc_bin_blocks": 10},
        }
    )


def _jobs(node) -> list:
    """The jqmc jobs a restart work chain ran."""
    return sorted((n for n in node.called if n.process_label == "JqmcCalculation"), key=lambda n: n.ctime)


def test_mcmc_split_by_max_time(jqmc_code, hamiltonian, options):
    """max_time = 5 s per job: the run is split into several jobs and ends exactly on the target."""
    # The native route runs about 1.5-10 x 10^3 steps/s for this H2 input,
    # depending on the machine: the target needs several 5 s jobs on any of them.
    # max_iterations only guards against a run that never ends; it must not
    # depend on the machine's speed (20 jobs at the slow end).
    target = 150_000
    inputs = {
        "jqmc": {
            "code": jqmc_code,
            "parameters": _mcmc(target),
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "max_wallclock_seconds": 65, "max_time_margin": 60}},
        },
        "max_iterations": orm.Int(200),
    }
    _, node = run_get_node(JqmcRestartWorkChain, **inputs)
    keep_logs_of_failed_jobs(node)
    assert node.is_finished_ok, node.exit_message
    jobs = _jobs(node)
    assert len(jobs) > 1
    assert all(job.is_finished_ok for job in jobs)
    assert [job.outputs.output_parameters["stopped_by_max_time"] for job in jobs[:-1]] == [True] * (len(jobs) - 1)
    assert node.outputs.output_parameters["mcmc_counter"] == target
    # Only the step count changes between jobs.
    requested = [job.inputs.parameters["mcmc"]["num_mcmc_steps"] for job in jobs]
    counters = [0] + [job.outputs.output_parameters["mcmc_counter"] for job in jobs[:-1]]
    assert requested == [target - c for c in counters]

    # Extend the finished calculation by 20 steps.
    _, extended = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": jqmc_code,
            "parameters": _mcmc(20),
            "parent_folder": node.outputs.remote_folder,
            "metadata": {"options": options},
        },
    )
    assert extended.is_finished_ok
    assert extended.outputs.output_parameters["mcmc_counter"] == target + 20


def _vmc(num_opt_steps: int) -> orm.Dict:
    return orm.Dict(
        {
            "control": {"job_type": "vmc", "number_of_walkers": 4},
            "vmc": {
                "num_mcmc_steps": 40,
                "num_mcmc_warmup_steps": 30,
                "num_mcmc_bin_blocks": 10,
                "num_opt_steps": num_opt_steps,
            },
        }
    )


def test_vmc_split_by_max_time(jqmc_code, hamiltonian, options):
    """max_time = 1 s: the run is split into jobs and ends exactly on the target.

    jqmc checks max_time between optimization steps, from the start of the
    optimization, so how many steps a job does depends on the machine's speed.
    """
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": jqmc_code,
            "parameters": _vmc(3),
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "max_wallclock_seconds": 61, "max_time_margin": 60, "all_hamiltonians": True}},
        },
    )
    keep_logs_of_failed_jobs(node)
    assert node.is_finished_ok, node.exit_message
    jobs = [job for job in _jobs(node) if job.is_finished_ok]
    counters = [job.outputs.output_parameters["opt_step_counter"] for job in jobs]
    # the run returns the Hamiltonians of every job and the output_parameters of the last one; its steps are
    # those of every job, parsed again from their logs
    assert len(jobs) > 1
    assert [step["step"] for step in vmc_steps(node)] == [1, 2, 3]
    out = node.outputs.output_parameters
    assert out.uuid == jobs[-1].outputs.output_parameters.uuid
    assert out["last_step"]["step"] == 3 and out["num_steps"] == 3 - counters[-2]
    assert sorted(node.outputs.output_hamiltonians) == ["step_1", "step_2", "step_3"]
    assert counters[-1] == 3
    assert all(a < b for a, b in zip([0, *counters], counters, strict=False))
    assert all(job.outputs.output_parameters["stopped_by_max_time"] for job in jobs[:-1])
    # Each job is asked for what is left.
    assert [job.inputs.parameters["vmc"]["num_opt_steps"] for job in jobs] == [3 - c for c in [0, *counters[:-1]]]
    assert node.outputs.output_hamiltonian.filename == "hamiltonian_data_opt_step_3.h5"


def test_lrdmc_split_by_max_time_keeps_frozen_keys_out_of_continuations(jqmc_code, hamiltonian, options):
    """lrdmc-bra with an explicit E_scf, split by max_time = 5 s.

    jqmc updates E_scf during the run and rejects a restart TOML whose E_scf
    differs from the checkpoint, so the continuation jobs must leave it (and the
    other frozen keys) out.
    """
    # ~10^3 branching steps/s for this input: several 5 s jobs.
    target = 15_000
    parameters = orm.Dict(
        {
            "control": {"job_type": "lrdmc-bra", "number_of_walkers": 4, "mcmc_seed": 1},
            "lrdmc-bra": {
                "num_mcmc_steps": target,
                "alat": 0.3,
                "num_mcmc_per_measurement": 40,
                "E_scf": -1.0,
                "num_gfmc_warmup_steps": 25,
                "num_gfmc_bin_blocks": 10,
                "num_gfmc_collect_steps": 5,
            },
        }
    )
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": jqmc_code,
            "parameters": parameters,
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "max_wallclock_seconds": 65, "max_time_margin": 60}},
        },
        max_iterations=orm.Int(200),  # a runaway guard only, not tied to the machine speed
    )
    keep_logs_of_failed_jobs(node)
    assert node.is_finished_ok, node.exit_message
    jobs = _jobs(node)
    assert len(jobs) > 1
    assert node.outputs.output_parameters["gfmc_counter"] == target
    assert jobs[0].inputs.parameters["lrdmc-bra"]["E_scf"] == -1.0
    for job in jobs[1:]:
        assert "E_scf" not in job.inputs.parameters["lrdmc-bra"]
        assert "alat" not in job.inputs.parameters["lrdmc-bra"]
        assert "num_mcmc_per_measurement" not in job.inputs.parameters["lrdmc-bra"]
        assert "number_of_walkers" not in job.inputs.parameters["control"]


def test_lrdmc_tau_split_by_max_time(jqmc_code, hamiltonian, options):
    """lrdmc-tau split by max_time = 5 s: ends on the target, alat and tau left out of the continuations."""
    target = 15_000
    parameters = orm.Dict(
        {
            "control": {"job_type": "lrdmc-tau", "number_of_walkers": 4, "mcmc_seed": 1},
            "lrdmc-tau": {
                "num_mcmc_steps": target,
                "alat": 0.3,
                "tau": 0.1,
                "num_gfmc_warmup_steps": 25,
                "num_gfmc_bin_blocks": 10,
                "num_gfmc_collect_steps": 5,
            },
        }
    )
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": jqmc_code,
            "parameters": parameters,
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "max_wallclock_seconds": 65, "max_time_margin": 60}},
        },
        max_iterations=orm.Int(200),  # a runaway guard only, not tied to the machine speed
    )
    keep_logs_of_failed_jobs(node)
    assert node.is_finished_ok, node.exit_message
    jobs = _jobs(node)
    assert len(jobs) > 1
    assert node.outputs.output_parameters["gfmc_counter"] == target
    for job in jobs[1:]:
        assert not {"alat", "tau"} & set(job.inputs.parameters["lrdmc-tau"])


# Shell: wait until jqmc has written its run record (it samples then), and 3 s more.
_UNTIL_SAMPLING = "for i in $(seq 600); do [ -s jqmc_output.jsonl ] && break; sleep 0.5; done; sleep 3"


@pytest.fixture
def flaky_jqmc_code(aiida_code_installed, aiida_localhost, tmp_path):
    """`jqmc` that is killed (SIGKILL) 3 s into its sampling on its first call only, as if the job hit the wall
    time."""
    jqmc = which_or_skip("jqmc")
    marker = tmp_path / "already_failed"
    wrapper = tmp_path / "flaky_jqmc.sh"
    wrapper.write_text(
        "#!/bin/bash\n"
        f'if [ ! -e "{marker}" ]; then\n'
        f'  "{jqmc}" "$@" & pid=$!; {_UNTIL_SAMPLING}; kill -9 $pid; wait $pid; touch "{marker}"; exit 1\n'
        "fi\n"
        f'exec "{jqmc}" "$@"\n'
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return aiida_code_installed(filepath_executable=str(wrapper), computer=aiida_localhost, with_mpi=True)


def test_interrupted_job_is_resubmitted(flaky_jqmc_code, hamiltonian, options):
    """A job cut off before jqmc ended is resubmitted with the same physics and a larger margin."""
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": flaky_jqmc_code,
            # Long enough (~80 s) to be killed 3 s into its sampling.
            "parameters": _mcmc(200_000),
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "max_wallclock_seconds": 600, "max_time_margin": 100}},
        },
    )
    assert node.is_finished_ok, node.exit_message
    first, second = _jobs(node)
    assert first.exit_status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status
    assert second.is_finished_ok
    assert second.inputs.parameters.get_dict() == first.inputs.parameters.get_dict()
    assert "hamiltonian" in second.inputs  # nothing to restart from: start again
    assert second.get_option("max_time_margin") == 200
    assert node.outputs.output_parameters["mcmc_counter"] == 200_000


@pytest.fixture
def crashing_jqmc_code(aiida_code_installed, aiida_localhost, tmp_path):
    """`jqmc` killed (SIGKILL) 3 s into its sampling on every call, leaving neither an exception nor a scheduler
    verdict."""
    jqmc = which_or_skip("jqmc")
    wrapper = tmp_path / "crashing_jqmc.sh"
    wrapper.write_text(f'#!/bin/bash\n"{jqmc}" "$@" & pid=$!; {_UNTIL_SAMPLING}; kill -9 $pid; wait $pid; exit 1\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return aiida_code_installed(filepath_executable=str(wrapper), computer=aiida_localhost, with_mpi=True)


def test_repeated_crash_is_retried_once(crashing_jqmc_code, hamiltonian, options):
    """A crash without an error message (exit 302) is retried once, then the work chain stops with 413."""
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": crashing_jqmc_code,
            "parameters": _mcmc(200_000),
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "max_wallclock_seconds": 600, "max_time_margin": 100}},
        },
    )
    assert node.exit_status == JqmcRestartWorkChain.exit_codes.ERROR_REPEATED_CRASH.status
    jobs = _jobs(node)
    assert len(jobs) == 2
    assert all(job.exit_status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status for job in jobs)


@pytest.fixture
def killed_vmc_code(aiida_code_installed, aiida_localhost, tmp_path):
    """`jqmc` killed (SIGKILL) on every call once its results file holds three step records, as if the job hit the wall
    time during its optimization."""
    jqmc = which_or_skip("jqmc")
    wrapper = tmp_path / "killed_jqmc.sh"
    wrapper.write_text(
        "#!/bin/bash\n"
        f'"{jqmc}" "$@" & pid=$!\n'
        # (cat: a count of 0 also before jqmc writes the file)
        'while kill -0 $pid 2>/dev/null && [ "$(cat jqmc_output.jsonl 2>/dev/null | grep -c \'"record":"step"\')" -lt 3 ]; do\n'
        "  sleep 0.2\n"
        "done\n"
        "kill -9 $pid; wait $pid; exit 1\n"
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return aiida_code_installed(filepath_executable=str(wrapper), computer=aiida_localhost, with_mpi=True)


def test_vmc_stopped_by_repeated_crashes_keeps_the_dumps_of_its_last_job(killed_vmc_code, hamiltonian, options):
    """A VMC job killed during its optimization (302) is resubmitted once; the second one stops the work chain (413),
    which still exposes the outputs of that job: every dump of its completed steps (the job script and the retrieval
    of a job that failed), and `vmc_steps` gives their energies. The first job, resubmitted, is not part of the run."""
    vmc = {
        "control": {"job_type": "vmc", "number_of_walkers": 4},
        "vmc": {"num_mcmc_steps": 40, "num_mcmc_warmup_steps": 10, "num_mcmc_bin_blocks": 5, "num_opt_steps": 20},
    }
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": killed_vmc_code,
            "parameters": orm.Dict(vmc),
            "hamiltonian": hamiltonian,
            "metadata": {"options": {**options, "all_hamiltonians": True}},
        },
    )
    jobs = _jobs(node)
    assert node.exit_status == JqmcRestartWorkChain.exit_codes.ERROR_REPEATED_CRASH.status, [
        (job.exit_status, job.exit_message) for job in jobs
    ]
    first, second = jobs
    assert first.exit_status == second.exit_status == JqmcCalculation.exit_codes.ERROR_RUN_INCOMPLETE.status
    steps = vmc_steps(node)
    assert len(steps) >= 3 and steps == vmc_steps(second)
    dumped = {f"step_{step['step']}": step["dumped_hamiltonian"] for step in steps}  # wf_dump_freq = 1
    assert {key: hamiltonian.filename for key, hamiltonian in node.outputs.output_hamiltonians.items()} == dumped
    assert {key: h.uuid for key, h in node.outputs.output_hamiltonians.items()} == {
        key: h.uuid for key, h in second.outputs.output_hamiltonians.items()
    }
    assert node.outputs.output_parameters.uuid == second.outputs.output_parameters.uuid


@pytest.mark.parametrize(
    ("job_type", "section", "exit_code"),
    [
        # jqmc rejects it after its run started, before it samples (an error record)
        ("mcmc", {"num_mcmc_steps": 20, "num_mcmc_warmup_steps": 30}, "ERROR_INVALID_INPUT"),
        # jqmc rejects it before it accepts its input (a run of no job type and its error record)
        ("lrdmc-tau", {"num_mcmc_steps": 60, "tau": -0.1, "alat": 0.3}, "ERROR_INVALID_INPUT"),
    ],
)
def test_invalid_input_is_not_retried(jqmc_code, hamiltonian, options, job_type, section, exit_code):
    """Errors that need a decision are not handled: the work chain stops after one job."""
    parameters = {"control": {"job_type": job_type}, job_type: section}
    _, node = run_get_node(
        JqmcRestartWorkChain,
        jqmc={
            "code": jqmc_code,
            "parameters": orm.Dict(parameters),
            "hamiltonian": hamiltonian,
            "metadata": {"options": options},
        },
    )
    assert node.exit_status == JqmcRestartWorkChain.exit_codes.ERROR_UNHANDLED_FAILURE.status
    (job,) = _jobs(node)
    assert job.exit_status == JqmcCalculation.exit_codes[exit_code].status
