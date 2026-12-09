(calculations_tags)=

# JqmcCalculation

{class}`~aiida_jqmc.calculations.jqmc.JqmcCalculation` (entry point
`jqmc.jqmc`) runs `jqmc aiida.toml` once, for one of the job types `mcmc`,
`vmc`, `lrdmc-bra` or `lrdmc-tau`.

## Parameters

`parameters` is the jqmc TOML input as a dict, with the same sections and keys
as described in the jQMC manual. The plugin checks only its structure:

- a `control` section with a `job_type` in `mcmc`, `vmc`, `lrdmc-bra`,
  `lrdmc-tau`, and the section of that job type;
- none of the `control` keys that the plugin sets itself: `restart`,
  `restart_chk`, `hamiltonian_h5`, `max_time`.

All other values are written to the TOML file unchanged. jqmc validates them;
an input it rejects ends the calculation with `ERROR_INVALID_INPUT` (303) and
jqmc's message: an error before its run samples, including the checks jqmc makes
before its run starts (for example an invalid `tau` or `alat`, a missing
required key, or a Hamiltonian file it cannot read). jqmc records such an error
as a run with `job_type` null and its error record; its `output_parameters`
holds what jqmc wrote before it stopped (the environment and the input).

`control.verbosity` is passed as given; without it jqmc's default, `low`,
applies. `high` prints (and writes to the results file) the optimizer details of
every VMC step. With a per-rank level (`mpi-low`, `mpi-high`, `mpi-devel`) every
MPI rank prints its own log `log_jqmc_mpirank_N.log` and writes its own results
file `jqmc_output_mpirank_N.jsonl`, and the stdout stays empty; the plugin reads
the results of rank 0 (see [Results files](#results-files)).

```python
from aiida import orm
from aiida.engine import submit
from aiida.plugins import CalculationFactory

JqmcCalculation = CalculationFactory("jqmc.jqmc")

builder = JqmcCalculation.get_builder()
builder.code = orm.load_code("jqmc@localhost")
builder.hamiltonian = orm.SinglefileData("/path/to/hamiltonian_data.h5")
builder.parameters = orm.Dict(
    {
        "control": {"job_type": "mcmc", "number_of_walkers": 4, "mcmc_seed": 1},
        "mcmc": {"num_mcmc_steps": 10000, "num_mcmc_warmup_steps": 1000, "num_mcmc_bin_blocks": 10},
    }
)
builder.metadata.options = {
    "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 2},
    "max_wallclock_seconds": 600,
}
node = submit(builder)
```

## New run and restart

Exactly one of the two inputs is given:

`hamiltonian`
: A new run. The file is copied to the working directory as
  `hamiltonian_data.h5`.

`parent_folder`
: A restart: the `remote_folder` of a previous `JqmcCalculation`. Its checkpoint
  `restart.h5` is symlinked (jqmc writes a new file, so the parent's checkpoint
  is never modified) and `control.restart` is set. The step counters in the
  checkpoint keep accumulating, so `num_mcmc_steps` or `num_opt_steps` are the
  *additional* steps.

The plugin reads the job type, the checkpoint layout and the Hamiltonian that
started the chain from the calculation that wrote the parent folder. The input
validator therefore rejects, before anything is uploaded,

- a `parent_folder` that is not the `remote_folder` of a `JqmcCalculation`
  (e.g. a `RemoteData` made by hand for a run done outside AiiDA),
- a parent on a different computer,
- a different `job_type`.

jqmc checks the rest against the checkpoint when it starts: the number of MPI
processes (the checkpoint is stored per MPI rank) and the keys it restores from
the checkpoint ("frozen on restart", e.g. `number_of_walkers`). Such keys may
be left out of a restart input; if given, jqmc requires them to be unchanged.
Such a mismatch ends the calculation with `ERROR_INVALID_INPUT` (303) or
`ERROR_JQMC_EXCEPTION` (304) and jqmc's message.

## Twist-averaged runs

A Hamiltonian with the combined twist-averaged layout (`jqmc-tool qe --twist-average`:
HDF5 groups `shared` and `twists`) makes jqmc sample every twist in its own group of MPI ranks; the
number of MPI processes must be a multiple of the number of twists. The
plugin detects such an input with jqmc's own check and uses the checkpoint directory
`restart_twists` (one file per twist plus `shared_state.h5`). A restart copies
that directory instead of linking it, because jqmc writes into it, and copies
the Hamiltonian that started the chain, from which jqmc selects the twist route.

The results are in `output_parameters["twist_average"]` (E_TA, its error,
`s_twist`, MPC and the per-twist table).

jqmc applies `max_time` to each twist. A twist-averaged run in which a twist stops
on `max_time` or by the stop flag ends with `ERROR_TWIST_STOPPED_EARLY`, and the work chain does not
continue it: its BZ average is over incomplete twists, which
`output_parameters["incomplete_twists"]` lists with the steps each one did. The caller either
restarts it from its `remote_folder`, which skips the complete twists and
reruns the others in full, or reruns it with a wall time long enough for one
pass over its twists. A job killed by the scheduler is resubmitted from the
input the work chain started with (the Hamiltonian, or the given
`parent_folder`): the twists that the killed job completed are run again.

## Tiled Slater and supercell Jastrow

For a Hamiltonian made with the converter's `tiling` input, the determinant
keeps frozen primitive-cell orbital blocks while every observable belongs to
the physical supercell. jqmc rejects a true value for any of
`opt_geminal`, `opt_lambda_basis_exp` or `opt_lambda_basis_coeff`
(`ERROR_JQMC_EXCEPTION` (304), with jqmc's message); the plugin passes the
flags as given and never turns them off.

J2, DTN and J3 are ordinary phase-free correlation factors on the physical
supercell. The J3 basis is independent of the tiled Slater blocks: QE uses
UPF-derived supercell GTOs and TREXIO expands its GTO basis over the physical
cell. Therefore `opt_J3_param`, `opt_J3_basis_exp` and
`opt_J3_basis_coeff` retain their usual meaning and are not prohibited by
tiling. The existing J1/J2/J3 versus DTN exclusions still come from jQMC.

VMC writes the full optimized Hamiltonian. For an ensemble this includes all
sectors and the shared Jastrow state, so `output_hamiltonian` is the input for
a fresh MCMC or LRDMC calculation. Its combined layout continues to select
the ensemble path; AiiDA does not average the already weighted result again.
An ensemble checkpoint is always the `restart_twists` directory, including a
combined ensemble containing only one sector.

## Wall time and `max_time`

`max_wallclock_seconds` is required. The plugin sets

```text
control.max_time = max_wallclock_seconds - max_time_margin
```

so that jqmc stops gracefully, writes its checkpoint and exits before the
scheduler kills the job. The margin defaults to 10 % of the wall time, clamped
to 60–1800 s, and can be set with the `max_time_margin` option. It must cover
the start-up of jqmc (imports, JIT compilation) and the writing of the
checkpoint.

A calculation that stopped on `max_time` is **successful** (exit status 0):
`output_parameters` reports `stopped_by_max_time` and the counter reached.
Carrying on is the job of {doc}`JqmcRestartWorkChain <workflows>` or of the
caller.

## Plugin-specific options

Besides aiida-core's scheduler options (`resources`, `max_wallclock_seconds`,
`queue_name`, `account`, ...), `metadata.options` takes:

`max_time_margin`
: Seconds reserved between jqmc's `max_time` and the wall time (default: 10 %
  of the wall time, clamped to 60–1800 s; see
  [Wall time and `max_time`](#wall-time-and-max_time)).

`all_hamiltonians`
: VMC: retrieve and store every `hamiltonian_data_opt_step_*.h5` written, as
  `output_hamiltonians` (default `False`: only the last one is retrieved; the
  others stay in the `remote_folder`). Each file is fetched separately over
  the transport, so choose `wf_dump_freq` for the number of steps you keep.

`retrieve_checkpoint`
: Also retrieve the checkpoint into the repository (default `False`). It
  stays in the remote folder anyway. With atomic forces or stress, jqmc keeps
  their per-step history in the checkpoint: MCMC per walker (steps × walkers ×
  atoms, tens of GB for about 20 atoms, 64 walkers and 10^6 steps), LRDMC
  averaged over walkers (steps × atoms). Every restart, and so every job of a
  `JqmcRestartWorkChain`, writes a full new checkpoint into its own remote
  folder. Plan the remote disk space for long force runs, and retrieve such
  checkpoints only when needed.

`withmpi` defaults to `True`.

## Results files

jqmc writes the values of its results as data, besides its text log: JSON Lines
records (`run`, one `step` per VMC optimization step, and `end`, or `error` when an
exception stops the run), at full precision. The plugin reads only this file; it
parses no text. The file is chosen from the effective `control.verbosity`
({func}`~aiida_jqmc.calculations.jqmc.results_filename`, which calls jqmc's
`output_filename`): `jqmc_output.jsonl`, or with a per-rank verbosity
`jqmc_output_mpirank_0.jsonl`.

Every job retrieves, whatever its verbosity, its stdout `aiida.out`,
`jqmc_output.jsonl`, `jqmc_output_mpirank_*.jsonl` and `log_jqmc_mpirank_*.log`
(jqmc's `PER_RANK_OUTPUT_PATTERN` and `PER_RANK_LOG_PATTERN`; those that were
written). Each job runs in a new directory (a restart links or
copies only the checkpoint), so its results file holds the records of that job's
run only; a file with more than one run is an error.

{func}`aiida_jqmc.statistics.job_results` reads the full results of a
calculation again from its retrieved file (with the records of every VMC step),
and {func}`aiida_jqmc.statistics.read_job_results` those of a directory. The
files are retrieved and stored whatever the exit status: a run that failed
keeps the records it wrote before it stopped.

## Outputs

`output_parameters`
: The fields of the job's run in its results file (the run record updated with
  the end or error record): the results (energy, variance, MPC, forces,
  stress, twist averages), the counters, the sampling and timing diagnostics,
  the input as applied (explicit, defaulted and restored from the checkpoint),
  the software and precision environment and the system summary, and
  `exception`, the exception of the run's error record (`None` when it has
  none). Keys whose line was not printed are present with value `None` (or
  empty). VMC stores `num_steps` and `last_step` instead of every step; NaN and
  infinite values are stored as `None` and listed in `non_finite_values`. The
  fields, their types and units are in the {doc}`output_schema`.

  For VMC, `control.verbosity = "high"` writes the optimizer details of every
  step (aSR gammas, the SR solve, the coordinates with the largest
  signal-to-noise, per-block forces and updates); the default `"low"` gives
  the energy, the maximum force and the timings.

  A run without a run record has no `output_parameters`.

`output_hamiltonian`
: VMC only: the last `hamiltonian_data_opt_step_*.h5` written, under that
  name, when it was retrieved. It can be given directly as the `hamiltonian`
  of a following LRDMC calculation. After jqmc ends or fails, the job script
  links the last dump that the text log of MPI rank 0 reports into the
  directory `hamiltonian_data_opt_last`, under its own name; by default only
  that file is retrieved.

`output_hamiltonians`
: VMC only: every Hamiltonian dump retrieved, as `output_hamiltonians.step_<N>`,
  where `<N>` is the step whose step record (`dumped_hamiltonian`) names the
  file: every dump with `all_hamiltonians = True`, the last one otherwise.
  The last one is also `output_hamiltonian`.

The output Hamiltonians, like `output_parameters` and the retrieved results
file, are stored whatever the exit status. A VMC optimization that failed (for
example diverged until jqmc rejected a parameter, `ERROR_JQMC_EXCEPTION`, or
was killed, `ERROR_RUN_INCOMPLETE`) can therefore be rolled back: the energies
of its steps are in {func}`aiida_jqmc.statistics.vmc_steps`, and the dumps of
its steps in `output_hamiltonians`. The plugin does not judge which step is
good; the caller chooses it. A killed run lists the dumps of the steps whose
record it wrote, i.e. of its completed steps.

```python
from aiida_jqmc.statistics import vmc_steps

# node: the failed JqmcCalculation (or its JqmcRestartWorkChain)
energies = {step["step"]: (step["energy"], step["energy_error"]) for step in vmc_steps(node)}
dumps = {int(key.removeprefix("step_")): hamiltonian for key, hamiltonian in node.outputs.output_hamiltonians.items()}
# The caller picks a step from `energies`, e.g. the last dump before the energies it judges diverged, and
# gives `dumps[step]` as the `hamiltonian` of a new run.
```

`remote_folder`
: The working directory, which holds the checkpoint. It is the
  `parent_folder` of a restart. The checkpoint is retrieved into the
  repository only with `retrieve_checkpoint = True`.

## Exit codes

The parser reports breakage that is unambiguous; it never judges whether a
result is physically sensible.

| status | label | meaning | worth resubmitting? |
|---|---|---|---|
| 301 | `ERROR_OUTPUT_STDOUT_MISSING` | the stdout was not retrieved | — |
| 302 | `ERROR_RUN_INCOMPLETE` | the run has no end record, so it failed (killed, or stopped by an MPI rank other than 0); the cause is only in the job's stderr | yes |
| 303 | `ERROR_INVALID_INPUT` | jqmc stopped with an exception before sampling (its error record, of any exception type), e.g. a value it rejects or a missing required key; also before it accepted its input (`job_type` null) | no |
| 304 | `ERROR_JQMC_EXCEPTION` | jqmc raised an exception (its error record) | no |
| 305 | `ERROR_NOT_STARTED` | no run record, and the log of MPI rank 0 is missing or empty: jqmc did not start (e.g. the MPI launch failed) | no |
| 306 | `ERROR_NO_RUN_RECORD` | no run record, but jqmc printed its log: the job was stopped before jqmc wrote its run record (e.g. killed), or failed before jqmc read its input | once |
| 307 | `ERROR_OUTPUT_MALFORMED` | the results file is not the records of one run: it holds more than one run (e.g. a repeated submission ran two jobs in the job directory), or a line that is not a record | no |
| 310 | `ERROR_NO_CHECKPOINT` | jqmc ended without reporting its checkpoint | no |
| 311 | `ERROR_OUTPUT_HAMILTONIAN_MISSING` | VMC: the optimized Hamiltonian was not retrieved | no |
| 312 | `ERROR_TWIST_STOPPED_EARLY` | a twist-averaged run left twists incomplete, stopped on `max_time` or by the stop flag (see [twist-averaged runs](#twist-averaged-runs)) | no |
| 313 | `ERROR_TWIST_RESULT_MISSING` | a twist-averaged run ended without its BZ-averaged result | no |
| 320 | `ERROR_NON_FINITE_RESULT` | the final energy or variance is NaN or infinite | no |

When the scheduler has already set a verdict, e.g.
`ERROR_SCHEDULER_OUT_OF_WALLTIME` (120) for a job killed at its wall time, and
the run has neither an end nor an error record, the parser keeps that verdict.

The messages of 302, 305 and 306 point to the retrieved stdout and stderr: the
plugin shows them as text and never parses them. jqmc records an exception raised
on MPI rank 0 (and, with a per-rank verbosity, on the rank that raised it) as the
error record. An exception on another rank is not recorded: the MPI job is
aborted, the results file ends without an end record, and the run ends with
`ERROR_RUN_INCOMPLETE` (302). A run without an end record failed, and its cause
is only in the job's stderr.

## Specification

```{eval-rst}
.. aiida-calcjob:: JqmcCalculation
    :module: aiida_jqmc.calculations.jqmc
```

(restoring-accepted-checkpoint)=

## Restoring an accepted checkpoint

Create a repository snapshot with `aiida_jqmc.checkpoints.archive_checkpoint(parent_folder, retrieved)`.
The optional `retrieved` folder must belong to the same CalcJob. For a single-file checkpoint (`restart.h5`),
pass the resulting `SinglefileData` as `checkpoint_archive` alongside the original `parent_folder`. A
checkpoint-reading tool accepts `checkpoint_archives`, keyed by the corresponding entries in `parent_folders`.
Each CalcJob stages verified bytes on the original computer and keeps the original parent link and cumulative
counter. If the remote file is missing or its checksum has changed, staging uses the archived copy. Transport
and permission errors stop staging. Per-twist checkpoint directories can be archived as ZIP files with a
member manifest. Restoring a per-twist checkpoint from its archive is unsupported.
