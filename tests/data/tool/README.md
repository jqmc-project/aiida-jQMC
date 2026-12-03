# Files of real jqmc-tool runs

Each directory holds the files a `JqmcToolCalculation` retrieves from one real `jqmc-tool` command: its stdout
`aiida.out`, its stderr `_scheduler-stderr.txt` and its record `jqmc_tool_output.jsonl` (`to_xyz`: also the
`structure.xyz` it wrote). They were written by development builds of jQMC 0.3.0a2, each command run in a new
directory with its inputs linked as `JqmcToolCalculation` links them; the checkpoints are those of the runs
in `../jqmc` (`mcmc/restart.h5` of `mcmc_high` or `mcmc`, `a030/restart.h5` of `lrdmc_bra_high`, `a020/restart.h5` of
an lrdmc-bra run with `alat = 0.2`, `mcmc/restart_twists` of `mcmc_twist_stress_mpc_high`). The inputs of
`to_xyz`, `average_wf` and `analyze_output` are those of a periodic Li run (`jqmc-tool qe` of `../qe/Li_gamma` with
`--kind pgto -j2 1.0`, then a VMC run of 3 J2-only SR optimization steps, `delta = 0.05`, with `wf_dump_freq = 1`,
2 MPI processes).

| directory | command |
|---|---|
| `mcmc_energy`, `lrdmc_energy`, `twist_energy` | `mcmc compute-energy` / `lrdmc compute-energy` (`-b 10 -w 100`, `-b 10 -w 50`, `-b 5 -w 2`) |
| `mcmc_force`, `lrdmc_force` | `mcmc compute-force` / `lrdmc compute-force` |
| `mcmc_force_disabled` | `mcmc compute-force` on a run without `atomic_force`: an error record |
| `extrapolate` | `lrdmc extrapolate-energy a020/restart.h5 a030/restart.h5 -p 1` |
| `extrapolate_one` | `lrdmc extrapolate-energy a030/restart.h5` (polynomial order 2, one spacing): an error record |
| `convert`, `convert_error` | `trexio convert-to` of `../H2_ecp_ccpvdz_cart.h5`; of a Hamiltonian file instead: an error record |
| `trexio_info`, `hamiltonian_info` | `trexio show-info`, `hamiltonian show-info` |
| `qe`, `qe_bspline_dtn` | `qe` of `../qe/Li_gamma` (`--kind pgto -j2 1.0`; `--kind bspline --jastrow-dtn u_chi_f`) |
| `qe_occupation` | `qe --twist-average --orbital-selection occupation` of `../qe/Li_k_twist` with fractional occupations at two twists (as `test_qe_occupation_selection_reports_the_warnings` sets them) |
| `conv_wf` | `hamiltonian conv-wf -c jagp` of `../H2_ecp_ccpvdz_jsd.h5` |
| `to_xyz` | `hamiltonian to-xyz` of the Li Hamiltonian (it prints nothing on its stdout) |
| `average_wf` | `vmc average-wf step2/hamiltonian_data_opt_step_2.h5 step3/hamiltonian_data_opt_step_3.h5` of the Li VMC run |
| `analyze_output` | `vmc analyze-output vmc/jqmc_output.jsonl` of the Li VMC run |
| `analyze_output_log` | `vmc analyze-output vmc/aiida.out`: the text log of that run, refused (an error record of type `Exit`) |

The local paths in the files were replaced by `/path/to/...`. The records were then given the fields that later jqmc-tool versions add, with the values their stdout prints: `pressure` (null) in the `compute-force` records, and `mpc_cutoff` (null) and `checkpoints` (from the `Found N MPI ranks in ...` and `Total number of binned samples` lines) in the `extrapolate-energy` records. The version and the commit the builds printed are given as `0.0.0` and forty zeros. Nothing else was changed.
