# Changelog

## v0.1.0a3 (alpha)

The minimum supported jQMC version remains 0.3.0a2.

### Features

- **Keep checkpoints for later restarts and analysis.** Archive a sampling
  checkpoint in AiiDA before cleaning up the job directory. For a single-file
  checkpoint, pass `checkpoint_archive` with the original `parent_folder` to
  restart on the same computer. Checkpoint-reading tools accept
  `checkpoint_archives` keyed by `parent_folders`, so an extrapolation can still
  use checkpoints whose remote files have been removed. The original parent
  and cumulative step count are preserved. Per-twist checkpoint directories
  can be archived, but restoring them from the archive is unsupported. See
  {ref}`restoring-accepted-checkpoint`.

### Python API changes

- `aiida_jqmc.checkpoints.archive_checkpoint` stores a checkpoint as
  `SinglefileData` with its parent and checksum. It can also use the checkpoint
  from the original calculation's `retrieved` folder if it was retrieved.
- `aiida_jqmc.statistics.sampling_error_uncertainty` estimates the statistical
  uncertainty of an energy error bar from the number of independent blocks.
  It also supports LRDMC extrapolation when the checkpoint block counts agree.

## v0.1.0a2 (alpha)

### Features

- `JqmcToolCalculation` takes `orbital_selection` (`"integer"` or
  `"occupation"`) for `qe` and `trexio convert-to`, passed to jQMC as
  `--orbital-selection`, so that sources with fractional (smeared)
  occupations can be converted; without it jQMC's default, `integer`, applies.
  Such a conversion records the value and the selection warnings jQMC emitted
  (read from its stdout and stderr) in `output_parameters["orbital_selection"]`.
- The per-rank verbosities (`mpi-low`, `mpi-high`, `mpi-devel`) are accepted:
  the results are those of MPI rank 0, and the last VMC dump is linked from
  the log of rank 0.
- The `output_parameters` of `mcmc compute-force` and `lrdmc compute-force` have
  a `pressure` field (`{P_hydro, P_hydro_err}` in Ha/bohr^3, from jqmc-tool's
  record; null unless the command averaged a twist checkpoint directory run
  with `compute_stress = true`).
- The `output_parameters` of `lrdmc extrapolate-energy` have `mpc_cutoff` (Ha;
  null unless E_MPC is extrapolated too) and `checkpoints`
  (`[{checkpoint, num_mpi_ranks, num_binned_samples}]`, one per checkpoint read),
  as jqmc-tool records them.
- Every entry of `incomplete_twists` in `output_parameters` has `stopped_by`
  (`max_time` or `stop_flag`).

### Changes requiring user action

- jqmc 0.3.0a2 or later is required.
- Behaviour change: the plugin no longer sets `control.verbosity` to
  `"high"`; the input is passed as given, so without it jqmc's default,
  `"low"`, applies. Give `control.verbosity = "high"` to get the optimizer
  diagnostics (and the other fields jqmc prints only then) in the log and in
  `output_parameters`. At `"high"` a VMC step prints about 10 kB.
- `code` is a required input of `JqmcCalculation` and `JqmcToolCalculation`,
  and AiiDA's own `CalcJob` input checks run before the plugin's.
- A `parent_folder` of `JqmcCalculation` (and so `jqmc.parent_folder` of
  `JqmcRestartWorkChain`) and the `parent_folders` of the `jqmc-tool`
  post-processing (`compute-energy`, `compute-force`, `extrapolate-energy`,
  `analyze-output`) must be the `remote_folder` of a `JqmcCalculation`; the
  input validator rejects any other `RemoteData`. Before, a folder made by
  hand was taken with guessed defaults (`restart.h5`, `aiida.out`, a single
  twist). `ERROR_PARENT_COUNTER_UNKNOWN` (410) now means that the parent
  calculation did not finish successfully.
- `output_parameters` no longer has `parser_jqmc` (and its warning) nor
  `unparsed_numeric_lines`: nothing is parsed. The `output_parameters` of
  `JqmcToolCalculation` no longer have `warnings`. `output_parameters` always
  has `exception` (`None` when jqmc reported none), for `JqmcCalculation` and
  `JqmcToolCalculation`.
- `output_parameters` holds nothing that grows with the number of
  optimization steps. A VMC run stores `num_steps` and `last_step` (the last
  step record) instead of `steps`, and `environment.memory` keeps the stages
  printed before the first optimization step (the later ones are in the step
  records). The retrieved results file is stored with every calculation, so
  `aiida_jqmc.statistics.vmc_steps(node)` reads the records of every step
  again when they are needed, for a `JqmcCalculation` or, joined by step
  number over the jobs of its run, a `JqmcRestartWorkChain`;
  `aiida_jqmc.schemas.vmc_step_schema()` describes them. Before, a long
  optimization (about 10 kB per step at `verbosity = "high"`) could exceed
  the 256 MB limit PostgreSQL sets on a JSON value, and storing it failed.
- In the MO blocks of a VMC step record, `s_stiefel_tangent` is renamed
  `orbital_tangent_step`, as jqmc names it.
- Exit codes of `JqmcCalculation`: 302 is renamed `ERROR_RUN_INCOMPLETE` (the
  run has neither an end nor an error record, e.g. jqmc was killed; before
  `ERROR_OUTPUT_STDOUT_INCOMPLETE`); 303 `ERROR_INVALID_INPUT` is any
  exception of the error record before sampling (its counter is null, or the
  run has no job type: an error before jqmc accepted its input, such as an
  invalid `tau` or a missing required key), whatever its type, where before
  it was a `ValueError` only; 306 `ERROR_NO_RUN_RECORD` is new (jqmc printed
  its log but its results file holds no run record, e.g. the job was killed
  before jqmc wrote it), and `JqmcRestartWorkChain` resubmits such a job once,
  unchanged, a second one in a row ending the work chain with 306; 305
  `ERROR_NOT_STARTED` means that there is no run record and the log of MPI rank
  0 is empty. A run without a run record has no `output_parameters`; a run
  with `job_type` null stores what jqmc wrote (its schema is
  `output_parameters_schema(None)`). `exception` is the exception of the run's
  error record; the stderr is no longer scanned for one.
- `JqmcToolCalculation` requires the record of `jqmc_tool_output.jsonl` for
  every command, the conversions, `hamiltonian conv-wf`, `hamiltonian to-xyz`,
  `vmc average-wf` and `vmc analyze-output` included: before, a command that
  writes a file counted as done when the file was written (`analyze-output`:
  when its stdout was not empty). A job without the record ends with exit
  status 312 (`ERROR_OUTPUT_MISSING`), or 305 (`ERROR_NOT_STARTED`) with an
  empty stdout; an error record with 303 (`ERROR_TOOL_FAILED`; 313 for a tiled
  conversion), also when jqmc-tool refused its input with an `Error: ...` line
  (type `Exit`, the line's text as the message).
- A machine-readable output that is not the records of one run (more than
  one run in `jqmc_output.jsonl` or more than one record in
  `jqmc_tool_output.jsonl`, e.g. when a repeated submission ran two jobs in
  one job directory, or a line that is not a record) ends the calculation with
  exit status 307 (`ERROR_OUTPUT_MALFORMED`) of `JqmcCalculation` and
  `JqmcToolCalculation`. `JqmcRestartWorkChain` does not handle 307: it stops
  with it as with any other failure it does not handle.
- A twist-averaged calculation in which a twist was stopped by the stop flag
  ends with `ERROR_TWIST_STOPPED_EARLY` (312), as one stopped on `max_time`.
- `-s`/`--save-graph` of `jqmc-tool` needs a file name with the format as its
  suffix; before, a name without one was saved as PNG.

### Python API changes

- `merge_vmc_jobs` is removed. A VMC `JqmcRestartWorkChain` split into
  several jobs returns the `output_parameters` of its last job, as for MCMC
  and LRDMC, and the `output_hamiltonians` of every job; `num_jobs` is gone.
  `vmc_indicators` and `vmc_sampling_steps_for_target_error` read the step
  records and `last_step`.
- New in `aiida_jqmc.statistics`: `read_job_results(folder, filename)` (it
  raises `NoRunRecordError` for a file without a run and
  `MalformedOutputError` for one that is not the records of one run),
  `retrieved_job_results(retrieved, filename)`, `job_results(calculation)`
  (the full results of one job, its step records included), `run_jobs`,
  `join_vmc_steps` and `vmc_steps`; `steps_to_target_error` reads the last job
  of the run of a work chain (`run_jobs`). New in `aiida_jqmc.parsers.jqmc`:
  `output_parameters(results)`, which builds the stored `output_parameters`.
  `vmc analyze-output` links the results file of MPI rank 0 of each parent
  (`results_filename`), which jqmc-tool reads instead of the text log.
- `aiida_jqmc.calculations.jqmc.JOB_TYPES`, a tuple of the job types before,
  maps each job type to what the plugin does differently for it (`JobType`:
  `steps_key`, `counter_key`, `warmup_key`, `writes_hamiltonians`,
  `has_step_series`, `twist_average_result`). It replaces
  `aiida_jqmc.workflows.restart.STEP_KEYS` (`STEP_KEYS[job_type]` is
  `(JOB_TYPES[job_type].steps_key, JOB_TYPES[job_type].counter_key)`).
  `without_frozen_keys` of `aiida_jqmc.workflows.restart` is public.
  `default_max_time_margin` is replaced by `max_time_margin(wall, margin)`.
- `aiida_jqmc.utils.parameters_from_toml` requires a `[control]` section.
- `aiida_jqmc.statistics.energy_slope` raises `ValueError` for an energy
  error that is not finite and positive; before, such an error was replaced by
  the median of the others.
- `aiida_jqmc.tiling.inspect_tiled_hamiltonian` takes `build`, `source` and
  `requested` as required keyword arguments; `conversion_metadata["jqmc"]` is
  the version and git commit in the record of the `jqmc-tool` command (a
  combined ensemble file carries no build attributes). Only a `ValueError` of
  the check, or an `OSError` of HDF5 for a file it cannot open, is
  `ERROR_TILING_OUTPUT_INVALID`; any other exception is not caught.

### Technical changes

- The parsers read jqmc's machine-readable output instead of parsing the text
  log: `jqmc_output.jsonl` (or, with a per-rank verbosity,
  `jqmc_output_mpirank_0.jsonl`) for `JqmcCalculation` and
  `jqmc_tool_output.jsonl` for `JqmcToolCalculation`, read with jqmc's public
  reader `jqmc.output_json`. Reading it is one `json.loads` per line, where
  parsing the log cost about 1 s per MB inside the AiiDA daemon. Nothing in
  the plugin imports `jqmc.output_parser` or `jqmc._twist_average` any more:
  the readers of twist-averaged inputs come from jqmc's public names
  (`jqmc.is_twist_average_input`, `load_twist`, `load_twist_average_input`,
  `normalize_twist_weights`). Every `JqmcCalculation` retrieves its stdout,
  `jqmc_output.jsonl`, `jqmc_output_mpirank_*.jsonl` and
  `log_jqmc_mpirank_*.log` (jqmc's `PER_RANK_OUTPUT_PATTERN` and
  `PER_RANK_LOG_PATTERN`).
- The plugin no longer checks before submission what jqmc and `jqmc-tool`
  check themselves: the number of MPI processes and of walkers of a restart,
  the frozen Slater orbitals of a tiled VMC, the tiling matrix, the
  supertwist and its combination with `twist_average`, `--kind`,
  `--ao-conv-to` and `-j3 mo` of a tiled conversion, and the value of
  `control.verbosity`. jqmc reports them when it starts, as
  `ERROR_INVALID_INPUT` (303) or `ERROR_JQMC_EXCEPTION` (304) of
  `JqmcCalculation`, or exit status 313 (`ERROR_TILING_CONVERSION_FAILED`) or
  303 (`ERROR_TOOL_FAILED`) of `JqmcToolCalculation`, with its own message.
  `validate_tiling`, `validate_supertwist` and `ALLOWED_VERBOSITY` are removed.
- `aiida_jqmc.parsers.tool.add_tool_fields(results, record)` takes the
  jqmc-tool record instead of the stderr.
- `aiida_jqmc.__git_commit__` follows the git work tree only when the package
  is tracked by it, as jQMC's.

### Fixes

- A VMC `JqmcCalculation` without `all_hamiltonians` retrieves only the last
  `hamiltonian_data_opt_step_<N>.h5`, the one it stores as
  `output_hamiltonian`. The job script links it, under its own name, into the
  directory `hamiltonian_data_opt_last` after jqmc ends or fails. Before,
  every step file was fetched one by one and all but the last were discarded.
  With one dump per step, a job's thousands of files kept the daemon busy for
  many minutes.
- With `all_hamiltonians`, a dumped Hamiltonian that was not retrieved is
  `ERROR_OUTPUT_HAMILTONIAN_MISSING` (311).
- The Hamiltonians a VMC run dumped are reachable also when it failed, so that
  an optimization that diverged (e.g. until jqmc rejected a negative
  `jastrow_2b_param`, `ERROR_JQMC_EXCEPTION`) or was killed can be rolled back
  to a step before the failure. Before, a failed `JqmcCalculation` stored no
  output Hamiltonian, and a `JqmcRestartWorkChain` that stopped on a failure
  exposed no outputs at all, so the dumps of every earlier step were lost to
  the caller. Now
  - a `JqmcCalculation` stores every dump it retrieved, whatever its exit
    status, as `output_hamiltonians.step_<N>`, `<N>` being the step whose
    record names the file (by default the last dump, every dump with
    `all_hamiltonians`), and the last dump as `output_hamiltonian`; the
    plugin does not judge which step is good;
  - a `JqmcRestartWorkChain` that stops on a failure (an unhandled job
    failure or one of its own exit codes) still exposes the outputs of its
    last job and the `output_hamiltonians` of every job of the run, merged as
    on success (oldest first, a later job's file for the same step wins);
  - `aiida_jqmc.statistics.run_jobs` of a work chain includes its failed last
    job when jqmc started that job's run (its `output_parameters` have a
    `job_type`), so `vmc_steps` of a failed work chain gives the energies of
    the steps of the failed job too. The results file and `output_parameters`
    of a failed job were already stored.
- A twist-averaged calculation in which a twist stopped on `max_time` is
  reported as `ERROR_TWIST_STOPPED_EARLY` also when the stopped twist ran on
  another MPI process than the first one, or when jqmc ended without a
  BZ-averaged result because a stopped twist had too few samples for the
  requested bins. Before, such a run could finish as a success or as
  `ERROR_TWIST_RESULT_MISSING`. The stopped twists are taken from
  `incomplete_twists` of `output_parameters`.

## v0.1.0a1 (alpha)

The first alpha of aiida-jqmc. It requires Python 3.11 or later,
aiida-core 2.8 or later and jqmc (the supported versions are given by the
`jqmc` dependency in `pyproject.toml`).

### Calculations and work chains

- `JqmcCalculation` (`jqmc.jqmc`): one run of `jqmc` (`mcmc`, `vmc`,
  `lrdmc-bra`, `lrdmc-tau`), new or restarted from a checkpoint. jqmc's
  `max_time` is set from the required `max_wallclock_seconds`, so that jqmc
  stops with a checkpoint before the wall time. Twist-averaged inputs run with
  their per-twist checkpoint directory, recognized by jqmc's own check of the
  combined layout. Every VMC dump is stored on request (`all_hamiltonians`).
  `control.verbosity` defaults to `"high"`, so that every diagnostic the
  parser knows is in `output_parameters`.
- `JqmcRestartWorkChain` (`jqmc.restart`): one calculation carried to its
  target across as many jobs as needed, continuing from the checkpoint and
  leaving the keys that jqmc restores from it out of the continuations.
  Interrupted jobs are resubmitted; a job that ends with neither an exception
  nor a scheduler verdict is retried once (then `ERROR_REPEATED_CRASH`). A
  parent checkpoint must come from a successful `JqmcCalculation`. The merged
  `output_parameters` of a VMC run split into several jobs list the dumped
  Hamiltonians and warnings of every job.
- `JqmcToolCalculation` (`jqmc.tool`): `jqmc-tool` conversions (TREXIO, QE
  from a remote or stored folder, `conv-wf`), `show-info`, `to-xyz`,
  energies, forces, the LRDMC extrapolation, `analyze-output` and
  `average-wf`, with saved graphs. A file written by a run that reported an
  exception, or a tiled Hamiltonian that jQMC cannot read back as tiled, is not
  taken as its result.

### Orbital tiling

- `tiling`, `supertwist` and `twist_average` inputs of the QE and TREXIO
  conversions: Gamma, single-supertwist and weighted-ensemble supercells from
  primitive-cell orbitals. The physical supercell structure
  (`physical_structure`) and the conversion record (`conversion_metadata`)
  are outputs; a tiled VMC rejects Slater optimization flags before submission.

### Results for a caller

- `output_parameters` structures every number of the jqmc log (at the default
  `verbosity = "high"`, every VMC optimizer diagnostic), the input as applied,
  the environment and the system summary, described by closed JSON Schemas in
  `aiida_jqmc.schemas`. It records `parser_jqmc`, the jqmc that parsed the
  log, and warns when it is not the jqmc that ran.
- A run that printed "Program ends" and its checkpoint is a success even when
  the scheduler reported a failure afterwards. NaN or infinite values are
  stored as null and listed in `non_finite_values`; a NaN energy or variance
  gives `ERROR_NON_FINITE_RESULT`.
- `aiida_jqmc.statistics`: additional steps for a target error bar, VMC
  samples per step, VMC signal-to-noise and energy slope.
- `aiida_jqmc.utils.parameters_from_toml`: jqmc CLI TOML to `parameters`.

### Packaging

- The version comes from the git tags (`setuptools_scm`);
  `aiida_jqmc.__version__` (AiiDA's `version.plugin`) and
  `aiida_jqmc.__git_commit__` follow an editable checkout, and a wheel reports
  the commit it was built from.
- Releases on PyPI (`pip install aiida-jqmc`) and the documentation on GitHub
  Pages.

### Examples

- The jQMC command-line and `jqmc_workflow` tutorials through AiiDA
  (`examples/`).
