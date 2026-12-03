"""The output schemas describe every field of the results files of real runs.

The files come from real jqmc and jqmc-tool runs (tests/data/jqmc, tests/data/tool). Every object of the
schemas is closed, so a field that jqmc writes but the schema does not describe fails here.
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

import json

import jsonschema
import pytest
from jqmc.output_json import read_tool_records

from aiida_jqmc.calculations.tool import CONVERSION_COMMANDS
from aiida_jqmc.parsers.jqmc import output_parameters
from aiida_jqmc.parsers.tool import add_tool_fields, parse_orbital_selection, record_fields
from aiida_jqmc.schemas import (
    output_parameters_schema,
    tool_commands_with_parameters,
    tool_output_parameters_schema,
    vmc_step_schema,
)
from aiida_jqmc.statistics import read_job_results

from .conftest import DATA_DIR

# Recorded jqmc runs that wrote a run record: (directory under tests/data/jqmc, results file).
RUNS = [
    ("mcmc", "jqmc_output.jsonl"),
    ("mcmc_max_time", "jqmc_output.jsonl"),
    ("mcmc_high", "jqmc_output.jsonl"),
    ("mcmc_killed", "jqmc_output.jsonl"),
    ("mcmc_invalid", "jqmc_output.jsonl"),
    ("mcmc_restart_ranks", "jqmc_output.jsonl"),
    ("mcmc_per_rank", "jqmc_output_mpirank_0.jsonl"),
    ("mcmc_per_rank", "jqmc_output_mpirank_1.jsonl"),
    ("mcmc_pbc_pgto_forces_stress_mpc_high", "jqmc_output.jsonl"),
    ("mcmc_mixed_mpc_high", "jqmc_output.jsonl"),
    ("mcmc_twist_stress_mpc_high", "jqmc_output.jsonl"),
    ("mcmc_twist_stopped", "jqmc_output.jsonl"),
    ("vmc", "jqmc_output.jsonl"),
    ("vmc_high", "jqmc_output.jsonl"),
    ("vmc_restart_low", "jqmc_output.jsonl"),
    ("vmc_mo_high", "jqmc_output.jsonl"),
    ("vmc_sr_high", "jqmc_output.jsonl"),
    ("vmc_lm_low", "jqmc_output.jsonl"),
    ("vmc_lm_high", "jqmc_output.jsonl"),
    ("vmc_jagp_low", "jqmc_output.jsonl"),
    ("vmc_bspline_dtn_high", "jqmc_output.jsonl"),
    ("vmc_twist_low", "jqmc_output.jsonl"),
    ("vmc_per_rank", "jqmc_output_mpirank_0.jsonl"),
    ("vmc_per_rank", "jqmc_output_mpirank_1.jsonl"),
    ("lrdmc_bra_high", "jqmc_output.jsonl"),
    ("lrdmc_bra_max_time_low", "jqmc_output.jsonl"),
    ("lrdmc_bra_invalid", "jqmc_output.jsonl"),
    ("lrdmc_tau_invalid", "jqmc_output.jsonl"),
    ("lrdmc_tau_invalid_per_rank", "jqmc_output_mpirank_0.jsonl"),
    ("lrdmc_tau_invalid_per_rank", "jqmc_output_mpirank_1.jsonl"),
    ("lrdmc_tau_high", "jqmc_output.jsonl"),
    ("lrdmc_twist", "jqmc_output.jsonl"),
]


def _results(name: str, filename: str = "jqmc_output.jsonl") -> dict:
    return read_job_results(DATA_DIR / "jqmc" / name, filename)


def _stored(result: dict) -> dict:
    """As stored in an AiiDA Dict (JSON: tuples become lists)."""
    return json.loads(json.dumps(result))


def _validate(instance: dict, schema: dict) -> None:
    jsonschema.validate(_stored(instance), schema, cls=jsonschema.Draft202012Validator)


@pytest.mark.parametrize(("name", "filename"), RUNS)
def test_jqmc_outputs_match_the_schema(name, filename):
    """The stored output_parameters, and for VMC every step record (read again from the file), match the schemas."""
    results = _results(name, filename)
    steps = results.get("steps", [])
    _validate(output_parameters(results), output_parameters_schema(results["job_type"]))
    for step in steps:
        _validate(step, vmc_step_schema())


@pytest.mark.parametrize("name", sorted({name for name, _ in RUNS if name.startswith("vmc")}))
def test_vmc_output_parameters_do_not_grow_with_the_steps(name):
    """VMC stores num_steps and last_step, and the memory stages before the first step: every later stage is in a
    step record (the last step also has those after the loop)."""
    results = _results(name, "jqmc_output_mpirank_0.jsonl" if name.endswith("per_rank") else "jqmc_output.jsonl")
    steps, memory = results["steps"], list(results["environment"]["memory"])
    result = output_parameters(results)
    assert "steps" not in result and result["num_steps"] == len(steps)
    assert _stored(result["last_step"]) == (_stored(steps[-1]) if steps else None)
    kept = result["environment"]["memory"]
    assert kept + [entry for step in steps for entry in step["memory"]] == memory


def test_twist_stress_and_forces_are_described():
    """A twist-averaged MCMC with forces, stress and MPC (8 twists) fills those fields."""
    result = _results("mcmc_twist_stress_mpc_high")
    assert [row["twist"] for row in result["twist_average"]["per_twist"]] == list(range(8))
    assert result["twist_average"]["energy_mpc"] is not None
    assert result["twist_dispatch"]["num_twists"] == 8
    assert {"sigma_xx", "sigma_yz_err"} <= set(result["stress_tensor"])
    assert {"Px", "P_hydro_err"} <= set(result["pressure"])
    assert len(result["atomic_forces"]) == 2


def test_periodic_gto_mpc_and_stopped_twist_fields_are_filled():
    """The AO image summary of periodic GTOs and the MPC fields of a single-twist run; every twist that max_time
    stopped (8 of 8)."""
    pbc = _results("mcmc_pbc_pgto_forces_stress_mpc_high")
    assert pbc["system"]["ao_images"]["num_image_cells"] >= 1
    assert pbc["incomplete_twists"] == []
    assert pbc["energy_mpc"] is not None and pbc["mpc_setup"]["cutoff"] == 10.0
    stopped = _results("mcmc_twist_stopped")
    assert [row["twist"] for row in stopped["incomplete_twists"]] == list(range(8))
    assert all(row["steps"] < row["requested_steps"] for row in stopped["incomplete_twists"])


def test_bspline_dtn_and_mixed_precision_fields_are_filled():
    """A B-spline determinant with a DTN Jastrow; an MCMC run in mixed precision."""
    system = _results("vmc_bspline_dtn_high")["system"]
    assert system["bspline"] is not None and system["jastrow_dtn"] is not None
    assert _results("mcmc_mixed_mpc_high")["environment"]["precision_zones"]


def test_high_verbosity_vmc_fills_the_optimizer_fields():
    """The step fields the schema marks "verbosity high" are filled from a real high-verbosity run."""
    result = _results("vmc_high")
    for step in result["steps"]:
        assert step["asr"] and step["diagnostics"] and step["top_coordinates"] and step["blocks"]
        assert step["optimization_batch"]["sampler_ranks"] == 2
        assert (step["num_mcmc_steps"], step["num_mcmc_warmup_steps"], step["num_mcmc_bin_blocks"]) == (1000, 100, 10)
    assert result["environment"]["process_count"] == 2
    assert result["environment"]["precision_zones"]


def test_optimizer_routes_fill_their_fields():
    """Plain SR updates without aSR and without D; LM reports its conditioning (at high verbosity also its
    decision); an MO optimization reports the orbital tangent step of its MO blocks."""

    def steps(name):
        return _results(name)["steps"]

    sr = steps("vmc_sr_high")
    assert {update["method"] for step in sr for update in step["parameter_updates"]} == {"SR"}
    assert all(source["D_shape"] is None for step in sr for source in step["derivative_sources"])
    assert all(step["derivative_sources"] and step["lm"] == {} for step in sr)
    assert all(step["lm"]["conditioning"] and "decision" not in step["lm"] for step in steps("vmc_lm_low"))
    assert all(step["lm"]["conditioning"] and step["lm"]["decision"] for step in steps("vmc_lm_high"))
    mo = steps("vmc_mo_high")
    assert any("orbital_tangent_step" in block for step in mo for block in step["blocks"])


def _tool_record(name: str) -> dict:
    (record,) = read_tool_records(DATA_DIR / "tool" / name / "jqmc_tool_output.jsonl")
    return record


@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("mcmc compute-energy", "mcmc_energy"),
        ("mcmc compute-energy", "twist_energy"),
        ("lrdmc compute-energy", "lrdmc_energy"),
        ("mcmc compute-force", "mcmc_force"),
        ("mcmc compute-force", "mcmc_force_disabled"),
        ("lrdmc compute-force", "lrdmc_force"),
        ("lrdmc extrapolate-energy", "extrapolate"),
        ("lrdmc extrapolate-energy", "extrapolate_one"),
        ("trexio show-info", "trexio_info"),
        ("hamiltonian show-info", "hamiltonian_info"),
    ],
)
def test_tool_outputs_match_the_schema(command, name):
    record = _tool_record(name)
    assert record["command"] == command
    _validate(add_tool_fields(record_fields(record), record), tool_output_parameters_schema(command))


@pytest.mark.parametrize("command", CONVERSION_COMMANDS)
def test_orbital_selection_output_matches_the_schema(command):
    """The orbital selection of a conversion with every warning, and its schema is closed."""
    folder = DATA_DIR / "tool" / "qe_occupation"
    log = "\n".join((folder / name).read_text() for name in ("aiida.out", "_scheduler-stderr.txt"))
    record = _tool_record("qe_occupation")
    result = _stored(add_tool_fields({"orbital_selection": parse_orbital_selection("occupation", log)}, record))
    schema = tool_output_parameters_schema(command)
    jsonschema.validate(result, schema, cls=jsonschema.Draft202012Validator)
    result["orbital_selection"]["equal_occupations_split"]["unknown_field"] = 1
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(result, schema, cls=jsonschema.Draft202012Validator)


@pytest.mark.parametrize("job_type", [None, "mcmc", "vmc", "lrdmc-bra", "lrdmc-tau"])
def test_every_field_is_described(job_type):
    """Every property of the schema carries a description (its meaning)."""

    def walk(schema, path):
        for key, value in schema.get("properties", {}).items():
            assert value.get("description") is not None, f"{path}.{key}"
            walk(value, f"{path}.{key}")
            if isinstance(value.get("items"), dict):
                walk(value["items"], f"{path}.{key}[]")

    walk(output_parameters_schema(job_type), str(job_type))
    for command in [*tool_commands_with_parameters(), *CONVERSION_COMMANDS]:
        walk(tool_output_parameters_schema(command), command)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda r: r.update(unknown_field=1),
        lambda r: r["last_step"].update(unknown_field=1),
        lambda r: r["last_step"]["diagnostics"]["sr_solve"].update(unknown_field=1),
        lambda r: r.update(energy="-1.0"),
        lambda r: r["last_step"]["top_coordinates"][0].pop("force_error"),
        lambda r: r.update(steps=[]),
    ],
)
def test_schema_rejects_undescribed_or_mistyped_fields(corrupt):
    """The schemas are closed and typed, so they catch fields they do not describe."""
    result = _stored(output_parameters(_results("vmc_high")))
    jsonschema.validate(result, output_parameters_schema("vmc"), cls=jsonschema.Draft202012Validator)
    corrupt(result)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(result, output_parameters_schema("vmc"), cls=jsonschema.Draft202012Validator)


def test_step_schema_rejects_undescribed_fields():
    step = _stored(_results("vmc_high")["steps"][0])
    step["blocks"][0]["unknown_field"] = 1
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(step, vmc_step_schema(), cls=jsonschema.Draft202012Validator)
