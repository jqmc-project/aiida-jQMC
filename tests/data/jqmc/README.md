# Files of real jqmc runs

Each directory holds the files a `JqmcCalculation` retrieves from one real `jqmc` run: its stdout `aiida.out`
and its results file `jqmc_output.jsonl` (with a per-rank verbosity `jqmc_output_mpirank_N.jsonl` and
`log_jqmc_mpirank_N.log` of every rank instead). They were written by development builds of jQMC 0.3.0a2, run
as the job script of a `JqmcCalculation` runs it, `mpirun -np 2 jqmc aiida.toml > aiida.out` (8 processes for the
twist-averaged runs, 1 for `mcmc_restart_ranks`), each in a new directory; a restart had the checkpoint of its
parent linked (`mcmc_max_time` from `mcmc`, `vmc_restart_low` from `vmc_high`, `mcmc_restart_ranks` from `mcmc`,
`vmc_pbc_restart_diverged` and `vmc_pbc_restart_killed` from `vmc_pbc`).
The version and the commit these builds printed are given as `0.0.0` and forty zeros (`unknown` where a build printed no commit).
The input of each run is echoed in `aiida.out` and recorded in `input_parameters.explicit` of its run record.

Hamiltonians: `../H2_ecp_ccpvdz_jsd.h5` for the H2 runs; for `vmc_jagp_low`, `H2_ae_ccpvdz_cart.h5` of jQMC's
`tests/trexio_example_files` converted by `jqmc-tool trexio convert-to -j1 1.0 -j2 1.0 -j3 mo` and
`jqmc-tool hamiltonian conv-wf -c jagp`; for the periodic runs, `jqmc-tool qe` of `../qe/Li_gamma`
(`--kind pgto -j2 1.0`; `vmc_bspline_dtn_high`: `--kind bspline --jastrow-dtn u_chi_f`) and of `../qe/Li_k_twist`
(`--kind pgto -j2 1.0 --twist-average`, 8 twists); for the `vmc_pbc` runs, `jqmc-tool qe` of `../qe/Li_gamma` with
`--kind pgto -j2 0.05`.

| directory | run |
|---|---|
| `mcmc`, `vmc` | MCMC (60 steps) and VMC (3 optimization steps), default verbosity |
| `mcmc_max_time` | restart of `mcmc` with `num_mcmc_steps = 1000000`, `max_time = 1`: stopped on max_time |
| `mcmc_high`, `vmc_high`, `lrdmc_bra_high`, `lrdmc_tau_high` | `verbosity = "high"`; `mcmc_high` and `lrdmc_bra_high` with `atomic_force` |
| `vmc_restart_low` | restart of `vmc_high`, two more optimization steps (steps 4 and 5) |
| `lrdmc_bra_max_time_low` | lrdmc-bra stopped on `max_time = 30` |
| `vmc_mo_high`, `vmc_sr_high`, `vmc_lm_low`, `vmc_lm_high` | VMC optimizer routes: MO optimization (`opt_geminal`), plain SR (`method = "sr"`, `use_lm = false`), the full linear method (`lm_subspace_dim = -1`) |
| `vmc_jagp_low` | all-electron H2 JAGP |
| `mcmc_pbc_pgto_forces_stress_mpc_high` | periodic Li (Gamma) with `atomic_force`, `compute_stress` and `[coulomb] mpc` |
| `mcmc_mixed_mpc_high` | the same Hamiltonian in `[precision] mode = "mixed"` with MPC |
| `vmc_bspline_dtn_high` | B-spline orbitals with a DTN Jastrow, `verbosity = "high"` |
| `mcmc_twist_stress_mpc_high`, `vmc_twist_low`, `lrdmc_twist` | twist-averaged runs (8 twists); MCMC with forces, stress, MPC and mixed precision |
| `mcmc_twist_stopped` | twist-averaged MCMC stopped on `max_time = 1` before every twist was complete |
| `mcmc_per_rank`, `vmc_per_rank` | `verbosity = "mpi-low"`: empty stdout, one log and one results file per rank |
| `mcmc_killed` | MCMC killed (SIGKILL of the MPI job) during its sampling: a run record and no end record |
| `vmc_pbc` | periodic Li (Gamma), 6 steps of a J2-only SR optimization from `jastrow_2b_param = 0.05` with `delta = 0.8` and `wf_dump_freq = 2` (dumps at steps 2, 4, 6) |
| `vmc_pbc_restart_diverged` | restart of `vmc_pbc` for 34 more steps: the noisy updates drive `jastrow_2b_param` negative at step 16 and jqmc stops with an error record (ValueError) after the dumps of steps 8 to 14 |
| `vmc_pbc_restart_killed` | the same restart killed (SIGKILL of the MPI job) once its results file held 4 step records: the records of steps 7 to 11 (dumps at 8 and 10) and no end record |
| `mcmc_invalid` | `num_mcmc_steps` smaller than `num_mcmc_warmup_steps`: an error record (ValueError) |
| `mcmc_restart_ranks` | restart of `mcmc` on 1 MPI process: an error record (ValueError) |
| `lrdmc_bra_invalid` | lrdmc-bra without `num_mcmc_per_measurement`: jqmc logs the missing key and exits (an error record, SystemExit with the logged text) |
| `lrdmc_tau_invalid`, `lrdmc_tau_invalid_per_rank` | `tau = -0.1`: rejected before the run starts, a run with `job_type` null and an error record (ValueError; the second with `verbosity = "mpi-low"`) |

The local paths in the files were replaced by `/path/to/...`; nothing else was changed. The tests that need a case no
run produces on demand (a NaN energy, a missing checkpoint line, an exception during sampling, a job killed before
jqmc wrote its run record) edit these files in the test itself.
