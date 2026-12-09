"""Tests for JqmcCalculation: input validation and the generated input files."""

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

import os
import pathlib

import pytest
import toml
from aiida import orm
from aiida.engine import run_get_node
from aiida.plugins import CalculationFactory
from jqmc.output_json import OUTPUT_FILENAME, PER_RANK_LOG_PATTERN, PER_RANK_OUTPUT_PATTERN, output_filename, rank_log_filename

from aiida_jqmc.calculations.jqmc import last_hamiltonian_text, log_filename, results_filename

from .conftest import DATA_DIR, jqmc_remote_folder

JqmcCalculation = CalculationFactory("jqmc.jqmc")

MCMC = {
    "control": {"job_type": "mcmc", "number_of_walkers": 4},
    "mcmc": {"num_mcmc_steps": 60, "num_mcmc_warmup_steps": 30, "num_mcmc_bin_blocks": 10},
}


def _dry_run(code, options, **inputs):
    """Run prepare_for_submission only and return the submit folder."""
    _, node = run_get_node(
        JqmcCalculation,
        code=code,
        metadata={"options": options, "dry_run": True, "store_provenance": False},
        **inputs,
    )
    return node, node.dry_run_info["folder"]


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"mcmc": {}}, "must contain a `control` section"),
        ({"control": {"job_type": "dmc"}}, "`control.job_type` must be one of"),
        ({"control": {"job_type": "vmc"}}, "must contain a `vmc` section"),
        ({"control": {"job_type": "mcmc", "restart": True}, "mcmc": {}}, "are set by the plugin"),
    ],
)
def test_validate_parameters(jqmc_code, hamiltonian, options, parameters, message):
    """Structural problems in `parameters` are rejected before submission."""
    with pytest.raises(ValueError, match=message):
        run_get_node(
            JqmcCalculation,
            code=jqmc_code,
            parameters=orm.Dict(parameters),
            hamiltonian=hamiltonian,
            metadata={"options": options},
        )


def test_requires_exactly_one_start(jqmc_code, hamiltonian, options):
    """Neither or both of `hamiltonian` and `parent_folder` is an error."""
    with pytest.raises(ValueError, match="Exactly one of"):
        run_get_node(JqmcCalculation, code=jqmc_code, parameters=orm.Dict(MCMC), metadata={"options": options})


def test_max_time_margin_must_fit(jqmc_code, hamiltonian, options):
    """The default margin (>= 60 s) does not fit into a 30 s wall time."""
    with pytest.raises(ValueError, match="must be larger than max_time_margin"):
        run_get_node(
            JqmcCalculation,
            code=jqmc_code,
            parameters=orm.Dict(MCMC),
            hamiltonian=hamiltonian,
            metadata={"options": {**options, "max_wallclock_seconds": 30}},
        )


def test_max_wallclock_seconds_is_required(jqmc_code, hamiltonian, options):
    """Without a wall time jqmc gets no max_time and would be killed before writing its checkpoint."""
    options = {key: value for key, value in options.items() if key != "max_wallclock_seconds"}
    with pytest.raises(ValueError, match="max_wallclock_seconds` is required"):
        run_get_node(
            JqmcCalculation,
            code=jqmc_code,
            parameters=orm.Dict(MCMC),
            hamiltonian=hamiltonian,
            metadata={"options": options},
        )


@pytest.mark.parametrize(
    ("wall", "margin", "max_time"),
    [(None, None, 3240), (3600, None, 3240), (300, None, 240), (86400, None, 84600), (100, 30, 70)],
)
def test_input_file_new_run(jqmc_code, hamiltonian, options, wall, margin, max_time):
    """A new run copies the Hamiltonian and sets the reserved control keys."""
    if wall is not None:
        options = {**options, "max_wallclock_seconds": wall}
    if margin is not None:
        options = {**options, "max_time_margin": margin}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(MCMC), hamiltonian=hamiltonian)

    written = toml.load(f"{folder}/aiida.toml")
    assert written["mcmc"] == MCMC["mcmc"]
    assert written["control"]["restart"] is False
    assert written["control"]["restart_chk"] == "restart.h5"
    assert written["control"]["hamiltonian_h5"] == "hamiltonian_data.h5"
    assert written["control"].get("max_time") == max_time
    assert "verbosity" not in written["control"]  # jqmc's default applies


@pytest.mark.parametrize(
    ("all_hamiltonians", "retrieved"),
    [(False, "hamiltonian_data_opt_last/hamiltonian_data_opt_step_*.h5"), (True, "hamiltonian_data_opt_step_*.h5")],
)
def test_vmc_retrieves_the_last_dump_by_default(jqmc_code, hamiltonian, options, all_hamiltonians, retrieved):
    """The last dump is retrieved through the link the job script makes (under its own name: AiiDA keeps the base
    name of a file matched by a pattern); every step file with `all_hamiltonians`."""
    import json

    vmc = {"control": {"job_type": "vmc"}, "vmc": {"num_opt_steps": 1}}
    options = {**options, "all_hamiltonians": all_hamiltonians}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(vmc), hamiltonian=hamiltonian)
    calcinfo = json.loads(pathlib.Path(folder, ".aiida", "calcinfo.json").read_text())
    assert calcinfo["retrieve_temporary_list"] == [retrieved]
    assert last_hamiltonian_text("aiida.out") in pathlib.Path(folder, "_aiidasubmit.sh").read_text()


@pytest.mark.parametrize(("verbosity", "log"), [(None, "aiida.out"), ("high", "aiida.out"), ("mpi-low", rank_log_filename(0))])
def test_retrieve_list_does_not_depend_on_the_verbosity(jqmc_code, hamiltonian, options, verbosity, log):
    """Every verbosity retrieves the stdout, the results file and the per-rank files (those written); the job script
    links the last dump from the log of MPI rank 0."""
    import json

    vmc = {"control": {"job_type": "vmc", **({"verbosity": verbosity} if verbosity else {})}, "vmc": {"num_opt_steps": 1}}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(vmc), hamiltonian=hamiltonian)
    calcinfo = json.loads(pathlib.Path(folder, ".aiida", "calcinfo.json").read_text())
    # (AiiDA appends the scheduler stdout and stderr.)
    assert calcinfo["retrieve_list"][:4] == ["aiida.out", OUTPUT_FILENAME, PER_RANK_OUTPUT_PATTERN, PER_RANK_LOG_PATTERN]
    assert last_hamiltonian_text(log) in pathlib.Path(folder, "_aiidasubmit.sh").read_text()


@pytest.mark.parametrize(
    ("verbosity", "results", "log"),
    [(None, OUTPUT_FILENAME, "aiida.out"), ("mpi-high", output_filename("mpi-high", 0), rank_log_filename(0))],
)
def test_results_and_log_of_rank_0(verbosity, results, log):
    """The results file and the text log of MPI rank 0 follow the effective verbosity (jqmc's default if not given)."""
    parameters = {"control": {"job_type": "mcmc", **({"verbosity": verbosity} if verbosity else {})}}
    assert results_filename(parameters) == results
    assert log_filename(parameters, "aiida.out") == log


@pytest.mark.parametrize(
    ("log", "linked"),
    [
        (
            "Hamiltonian data is dumped as an HDF5 file: hamiltonian_data_opt_step_9.h5.\n"
            "Hamiltonian data is dumped as an HDF5 file: hamiltonian_data_opt_step_10.h5.\n"
            "run_twist_average_optimize: dump_dir not given, so NO hamiltonian_data_opt_step_*.h5 files\n",
            "hamiltonian_data_opt_step_10.h5",
        ),
        (
            "Twist-averaged Hamiltonian data (8 twists) is dumped as an HDF5 file: hamiltonian_data_opt_step_4.h5.\n",
            "hamiltonian_data_opt_step_4.h5",
        ),
        ("Program ends.\n", None),
    ],
)
def test_job_script_links_the_last_dump_jqmc_reported(tmp_path, log, linked):
    """The job-script lines link the last dump line of the log under its own name into `hamiltonian_data_opt_last`."""
    import subprocess

    (tmp_path / "aiida.out").write_text(log)
    subprocess.run(["bash", "-c", last_hamiltonian_text("aiida.out")], cwd=tmp_path, check=True)
    directory = tmp_path / "hamiltonian_data_opt_last"
    links = [(link.name, os.readlink(link)) for link in directory.iterdir()] if directory.exists() else []
    assert links == ([(linked, f"../{linked}")] if linked else [])


@pytest.mark.parametrize(
    ("run", "verbosity"),
    [
        ("vmc", None),
        ("vmc_twist_low", None),
        ("vmc_per_rank", "mpi-low"),
        ("vmc_pbc_restart_diverged", None),
        ("vmc_pbc_restart_killed", None),
    ],
)
def test_job_script_links_the_file_the_parser_stores(tmp_path, run, verbosity):
    """In the log of a real run (of MPI rank 0; also of a run that failed), the linked file is the last dump of the
    step records of the results file."""
    import shutil
    import subprocess

    from aiida_jqmc.statistics import read_job_results

    parameters = {"control": {"job_type": "vmc", **({"verbosity": verbosity} if verbosity else {})}}
    for path in (DATA_DIR / "jqmc" / run).iterdir():
        shutil.copy(path, tmp_path)
    subprocess.run(["bash", "-c", last_hamiltonian_text(log_filename(parameters, "aiida.out"))], cwd=tmp_path, check=True)
    steps = read_job_results(tmp_path, results_filename(parameters))["steps"]
    dumped = [step["dumped_hamiltonian"] for step in steps if step["dumped_hamiltonian"]][-1]
    assert [link.name for link in (tmp_path / "hamiltonian_data_opt_last").iterdir()] == [dumped]
    assert os.readlink(tmp_path / "hamiltonian_data_opt_last" / dumped) == f"../{dumped}"


def test_input_file_keeps_given_verbosity(jqmc_code, hamiltonian, options):
    """An explicit `control.verbosity` is written as given."""
    parameters = {**MCMC, "control": {**MCMC["control"], "verbosity": "low"}}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(parameters), hamiltonian=hamiltonian)
    assert toml.load(f"{folder}/aiida.toml")["control"]["verbosity"] == "low"


def test_without_frozen_keys_keeps_mutable_keys():
    """Only the keys jqmc restores from the checkpoint are dropped."""
    from aiida_jqmc.workflows.restart import without_frozen_keys

    parameters = {
        "control": {"job_type": "mcmc", "number_of_walkers": 4, "mcmc_seed": 1, "verbosity": "low"},
        "mcmc": {"num_mcmc_steps": 10, "Dt": 2.0, "num_mcmc_bin_blocks": 5},
    }
    assert without_frozen_keys(parameters, "mcmc") == {
        "control": {"job_type": "mcmc", "verbosity": "low"},
        "mcmc": {"num_mcmc_steps": 10, "num_mcmc_bin_blocks": 5},
    }


def test_twist_average_input_uses_a_checkpoint_directory(jqmc_code, options, twist_hamiltonian):
    """A twist-averaged Hamiltonian gets the per-twist checkpoint directory `restart_twists`."""
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(MCMC), hamiltonian=twist_hamiltonian)
    control = toml.load(f"{folder}/aiida.toml")["control"]
    assert control["restart_chk"] == "restart_twists"


def test_twist_average_restart_copies_the_checkpoint_directory(jqmc_code, options, twist_hamiltonian, tmp_path):
    """jqmc writes into the per-twist directory: a restart copies it, and copies the chain's Hamiltonian (route
    selection), so that no job depends on an earlier folder for it."""
    import json

    parent = jqmc_remote_folder(jqmc_code.computer, twist_hamiltonian, tmp_path)
    restart = {"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(restart), parent_folder=parent)
    assert toml.load(f"{folder}/aiida.toml")["control"]["restart_chk"] == "restart_twists"
    calcinfo = json.loads(pathlib.Path(folder, ".aiida", "calcinfo.json").read_text())
    source = f"{parent.get_remote_path()}/restart_twists"
    assert [entry[1:] for entry in calcinfo["remote_copy_list"]] == [[source, "restart_twists"]]
    assert calcinfo["remote_symlink_list"] == []
    initial = parent.creator.inputs.hamiltonian
    assert [entry for entry in calcinfo["local_copy_list"] if entry[2] == "hamiltonian_data.h5"] == [
        [initial.uuid, initial.filename, "hamiltonian_data.h5"]
    ]


def test_single_twist_restart_links_the_checkpoint(jqmc_code, hamiltonian, options, tmp_path):
    import json

    parent = jqmc_remote_folder(jqmc_code.computer, hamiltonian, tmp_path)
    restart = {"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(restart), parent_folder=parent)
    calcinfo = json.loads(pathlib.Path(folder, ".aiida", "calcinfo.json").read_text())
    assert calcinfo["remote_copy_list"] == []
    assert [entry[1:] for entry in calcinfo["remote_symlink_list"]] == [
        [f"{parent.get_remote_path()}/restart.h5", "restart.h5"]
    ]


@pytest.mark.parametrize(
    ("restart", "message"),
    [
        ({"control": {"job_type": "vmc"}, "vmc": {"num_opt_steps": 1}}, "Cannot restart job_type = 'vmc'"),
        ({"control": {"job_type": "mcmc"}, "mcmc": {}}, "must be on the same computer"),
    ],
)
def test_restart_keeps_the_job_type_and_the_computer(
    jqmc_code, hamiltonian, options, tmp_path, aiida_computer_local, restart, message
):
    """A restart that changes the job type, or runs on another computer, is rejected; jqmc checks the rest of the
    checkpoint layout (the number of MPI processes, the keys it restores)."""
    computer = aiida_computer_local() if "same computer" in message else jqmc_code.computer
    parent = jqmc_remote_folder(computer, hamiltonian, tmp_path)
    with pytest.raises(ValueError, match=message):
        _dry_run(jqmc_code, options, parameters=orm.Dict(restart), parent_folder=parent)


def test_restart_changes_nothing_jqmc_checks(jqmc_code, hamiltonian, options, tmp_path):
    """A different number of walkers or of MPI processes reaches jqmc, which rejects it against the checkpoint."""
    parent = jqmc_remote_folder(jqmc_code.computer, hamiltonian, tmp_path)
    restart = {"control": {"job_type": "mcmc", "number_of_walkers": 8}, "mcmc": {"num_mcmc_steps": 60}}
    options = {**options, "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}}
    _, folder = _dry_run(jqmc_code, options, parameters=orm.Dict(restart), parent_folder=parent)
    assert toml.load(f"{folder}/aiida.toml")["control"]["number_of_walkers"] == 8


def test_parent_folder_must_come_from_a_jqmc_calculation(jqmc_code, options, tmp_path):
    """A remote folder that no JqmcCalculation created is not a restart: the plugin reads the job type, the
    checkpoint layout and the step counter from the calculation that wrote it."""
    parent = orm.RemoteData(computer=jqmc_code.computer, remote_path=str(tmp_path)).store()
    restart = {"control": {"job_type": "mcmc"}, "mcmc": {"num_mcmc_steps": 60}}
    with pytest.raises(ValueError, match="must be the `remote_folder` of a JqmcCalculation"):
        _dry_run(jqmc_code, options, parameters=orm.Dict(restart), parent_folder=parent)


def test_code_is_required(hamiltonian, options):
    with pytest.raises(ValueError, match="code"):
        run_get_node(JqmcCalculation, parameters=orm.Dict(MCMC), hamiltonian=hamiltonian, metadata={"options": options})


def test_importing_the_plugin_does_not_initialize_mpi():
    """Importing the plugin (and jqmc through it) must not initialize MPI: the singleton environment Open MPI
    then sets is inherited by every process the AiiDA daemon starts, and a local mpirun inheriting it exits
    silently. jqmc's library modules import ``mpi4py.MPI`` only inside the drivers."""
    import subprocess
    import sys

    from .conftest import DATA_DIR

    code = (
        "import sys\n"
        "import aiida_jqmc.calculations.jqmc, aiida_jqmc.calculations.tool, aiida_jqmc.parsers.jqmc, "
        "aiida_jqmc.parsers.tool, aiida_jqmc.workflows.restart, aiida_jqmc.tiling, aiida_jqmc.statistics\n"
        "print('mpi4py.MPI' in sys.modules)\n"
        f"print(aiida_jqmc.tiling.is_tiled_hamiltonian({str(DATA_DIR / 'H2_ecp_ccpvdz_jsd.h5')!r}))\n"
        "print('mpi4py.MPI' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=600)
    assert out.stdout.strip().splitlines()[-3:] == ["False", "False", "False"]  # nor after the check


def test_is_tiled_hamiltonian_recognizes_tiled_orbitals():
    from aiida_jqmc.tiling import is_tiled_hamiltonian

    from .conftest import DATA_DIR

    assert not is_tiled_hamiltonian(DATA_DIR / "H2_ecp_ccpvdz_jsd.h5")
    assert is_tiled_hamiltonian(DATA_DIR / "tiling" / "hamiltonian" / "lithium_tiled_211_gamma.h5")
    assert is_tiled_hamiltonian(DATA_DIR / "tiling" / "hamiltonian" / "lithium_tiled_211_twist_average.h5")


def test_archived_checkpoint_errors(jqmc_code, hamiltonian, tmp_path, monkeypatch):
    from aiida.common.folders import SandboxFolder

    from aiida_jqmc import checkpoints

    from .conftest import jqmc_remote_folder

    remote = jqmc_remote_folder(jqmc_code.computer, hamiltonian, tmp_path)
    with pytest.raises(ValueError, match="missing remotely and in AiiDA"):
        checkpoints.archive_checkpoint(remote)
    path = tmp_path / "restart.h5"
    with hamiltonian.open(mode="rb") as stream:
        path.write_bytes(stream.read())
    with pytest.raises(ValueError, match="missing checkpoint metadata"):
        checkpoints.archive_checkpoint(remote)
    import h5py

    with h5py.File(path, "w") as checkpoint:
        meta = checkpoint.create_group("_meta")
        meta.attrs.update({"driver_type": "MCMC", "mpi_size": 1})
        checkpoint.create_group("hamiltonian_data")
        for name in ("driver_config", "observables", "rng_state", "walker_state"):
            checkpoint.create_group(f"rank_0/{name}")
    archive = checkpoints.archive_checkpoint(remote)
    path.write_bytes(b"damaged")
    with SandboxFolder() as folder:
        checkpoints.stage_checkpoint(remote, archive, folder, "recovered.h5")
        with folder.open("recovered.h5", "rb") as stream, archive.open(mode="rb") as expected:
            assert stream.read() == expected.read()

        for exc in (PermissionError("access denied"), TimeoutError("timeout")):

            def fail(*args, error=exc):
                raise error

            monkeypatch.setattr(checkpoints, "_download", fail)
            with pytest.raises(type(exc), match=str(exc)):
                checkpoints.stage_checkpoint(remote, archive, folder, "failed.h5")
        monkeypatch.setattr(checkpoints, "_download", lambda *_: False)
        broken = archive.clone()
        broken.base.attributes.set("checkpoint_sha256", "0" * 64)
        with pytest.raises(ValueError, match="no verified restart"):
            checkpoints.stage_checkpoint(remote, broken, folder, "failed.h5")
