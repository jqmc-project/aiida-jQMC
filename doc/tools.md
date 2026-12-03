(tools_tags)=

# JqmcToolCalculation

{class}`~aiida_jqmc.calculations.tool.JqmcToolCalculation` (entry point
`jqmc.tool`) runs one `jqmc-tool` subcommand: a conversion that produces a
Hamiltonian, or the post-processing of checkpoints written by
{doc}`JqmcCalculation <calculations>`.

## Subcommands

| command | reads | produces |
|---|---|---|
| `trexio convert-to` | `input_file` (a TREXIO file) | `output_hamiltonian`; `output_parameters` with `orbital_selection` |
| `trexio show-info`, `hamiltonian show-info` | `input_file` (a TREXIO or Hamiltonian file) | `output_parameters` (the system summary) |
| `hamiltonian to-xyz` | `input_file` (a Hamiltonian) | `output_structure` |
| `vmc analyze-output` | the results file of MPI rank 0 (`jqmc_output.jsonl`, or `jqmc_output_mpirank_0.jsonl` with a per-rank verbosity) of each `parent_folders` entry (a `JqmcCalculation` `remote_folder`), in key order | `output_graph` with `-s` |
| `vmc average-wf` | the Hamiltonian files of the optimization steps, one per `input_files` entry, in key order | `output_hamiltonian` (the average) |
| `qe` | a Quantum ESPRESSO output directory: one `parent_folders` entry or `input_folder`, and optionally `save_path` | `output_hamiltonian`; `output_parameters` with `orbital_selection` |
| `hamiltonian conv-wf` | `input_file` (a Hamiltonian) | `output_hamiltonian` |
| `mcmc compute-energy`, `lrdmc compute-energy` | one `parent_folders` entry (a `JqmcCalculation` `remote_folder`) | `output_parameters` |
| `mcmc compute-force`, `lrdmc compute-force` | one `parent_folders` entry (a `JqmcCalculation` `remote_folder`) | `output_parameters` |
| `lrdmc extrapolate-energy` | one `parent_folders` entry (a `JqmcCalculation` `remote_folder`) per lattice spacing | `output_parameters` |

The input validator rejects any other input port, e.g. `save_path` for a
subcommand other than `qe`.

## Options

`options` holds the options of the subcommand exactly as on the command line.
A value of `true` is a flag, and a list repeats the option:

```python
options = orm.Dict({"-j2": 1.0, "-j3": "mo"})  # trexio convert-to
options = orm.Dict({"-k": "pgto+pw", "-u": ["Li=Li.upf", "H=H.upf"]})  # qe
options = orm.Dict({"-w": 100, "-b": 10})  # compute-energy
```

The plugin chooses nothing here: Jastrow parameters, projection kinds,
warmup and binning are the caller's decisions. It sets only the output file
(`-o`) of the conversions and `to-xyz`. With `-s`/`--save-graph`
(`analyze-output`, `extrapolate-energy`) the graph is stored as
`output_graph`, in the format of the suffix of the given file name, which is
required (e.g. `{"-s": "vmc.png"}`). Options that open a window
(`-g`/`--plot-graph`, `-p`/`--plot_graph` of `analyze-output`) are rejected.

`vmc analyze-output` tabulates the optimization steps of the results files of
the VMC calculations, as `aiida_jqmc.statistics.vmc_steps` returns them; use it
for its graph.

### Orbital tiling

`qe` and `trexio convert-to` have first-class inputs for jQMC orbital tiling:

```python
builder.tiling = orm.List([2, 1, 1])
builder.supertwist = orm.List([0.22, 0.13, 0.09])  # one sector
# or, instead of supertwist:
builder.twist_average = orm.Bool(True)  # weighted ensemble
```

`tiling` contains either three diagonal integers or nine row-major integers,
and must be non-singular. `supertwist` contains three finite fractional
supercell coordinates, requires `tiling`, and is mutually exclusive with
`twist_average`. jqmc-tool checks these rules; the plugin passes the inputs
as given, and a selection jqmc-tool rejects ends with exit status 313,
`ERROR_TILING_CONVERSION_FAILED`, and its message. AiiDA serializes each
matrix or vector as one argv element, for example `--tiling`,
`"2 1 1 1 1 1 3 2 1"`; quote characters are not part of the value.

The converter checks the source k-point cosets. A nontrivial Gamma supercell
still needs the complete primitive k-point coset. AiiDA neither fills missing
points nor substitutes Gamma for an invalid sector. Converter errors are
reported in the CalcJob exit message.

The six source/sector routes use the same ports:

| source | Gamma supercell | one general supertwist | weighted ensemble |
|---|---|---|---|
| QE | `tiling=[2,1,1]`, `supertwist=[0,0,0]` | `tiling=[2,1,1]`, `supertwist=[0.22,0.13,0.09]` | `tiling=[2,1,1]`, `twist_average=True` |
| PySCF/TREXIO | same | same | same |

For QE, `options` selects `--kind` from `pw`, `bspline`, `pgto` and
`pgto+pw`. For TREXIO, the converter preserves the Cartesian or spherical GTO
form; jqmc-tool rejects `--ao-conv-to` for tiled input. `pgto+bspline` and tiled
`-j3 mo` are unsupported and fail explicitly in jqmc-tool. Without these three inputs, the
conversion is untiled. `--tiling`, `--supertwist` and `--twist-average` are
given only through these inputs; in `options` they are rejected.

The tiled conversions through AiiDA are validated against the direct
`jqmc-tool` conversion of the same source by
[`tests/test_tiling.py`](https://github.com/jqmc-project/aiida-jQMC/blob/main/tests/test_tiling.py).

Tiling ends at conversion. Do not add `tiling` or `supertwist` to the QMC
TOML: `JqmcCalculation` receives the converted HDF5 as its `hamiltonian`
input, as usual.

### Orbital selection

`qe` and `trexio convert-to` take `orbital_selection`, the rule by which jQMC
selects the occupied orbitals of the mean-field source:

```python
builder.orbital_selection = orm.Str("occupation")
```

| value | orbitals selected | fractional occupations |
|---|---|---|
| `integer` | the orbitals with occupation 1 | refused |
| `occupation` | for each spin, the `N_up` (`N_down`) orbitals of largest occupation clipped to [0, 1], ties in source order | accepted, with warnings |

Without the input, `--orbital-selection` is not passed and jQMC applies its
default, `integer`; jqmc-tool rejects any other value. `occupation` converts a smeared (metallic) source into a
fixed-electron-number trial state; for integer occupations it selects the same
orbitals as `integer`. The electron numbers come from the source metadata, and
jQMC refuses a source whose spin populations are not integers. The selection
applies to every route of the table above (untiled, twist-averaged, tiled).
`--orbital-selection` is given only through this input; in `options` it is
rejected, as are the other conversion selectors.

With `orbital_selection`, the conversion also has `output_parameters`. Its
`orbital_selection` field records the value and, for each warning jQMC can
emit, whether it was emitted and the warning lines (each names the twist, spin
and source bands concerned):

`selected_not_fully_occupied`
: a selected orbital is not fully occupied;

`fully_occupied_not_selected`
: a fully occupied orbital is not selected;

`equal_occupations_split`
: the selection boundary separates orbitals of equal occupation, so the
  choice is not unique.

The plugin reports the warnings and does not judge them: the conversion
succeeds when jQMC writes the Hamiltonian.

## Files

`input_file`
: Copied into the working directory under its own file name, which is passed
  as the argument.

`input_files` (`vmc average-wf`)
: Each file is copied as `<key>/<file name>` and passed in key order; the
  original file names are kept because `jqmc-tool` records them as the sources
  of the average. Pass the steps of one optimization, e.g. the
  `output_hamiltonians` of a VMC `JqmcCalculation` run with `all_hamiltonians`;
  `jqmc-tool` refuses files that are not steps of one optimization.

`parent_folders` (post-processing)
: The `remote_folder` of a `JqmcCalculation` (nothing else: the plugin reads
  the checkpoint layout and the results file name from that calculation). Its checkpoint `restart.h5` is
  linked as `<key>/restart.h5` and passed as the argument, in key order; for a
  twist-averaged parent, its checkpoint directory `restart_twists` is linked
  instead. For
  `extrapolate-energy`, use one key per lattice spacing, e.g.
  `{"a020": ..., "a030": ...}`.

`parent_folders` and `save_path` (`qe`)
: The folder, e.g. the `remote_folder` of an aiida-quantumespresso
  `PwCalculation`, is linked whole as `<key>`. `save_path` is the path of
  `prefix.save`, or of the directory holding exactly one `*.save`, inside it:
  `out` for aiida-quantumespresso.

`input_folder` (`qe`)
: Instead of `parent_folders`: a Quantum ESPRESSO output directory stored in
  AiiDA (a `FolderData`), copied into the working directory as
  `input_folder`. `save_path` points inside it as above. The other
  subcommands reject it.

The tool runs on the computer of the parent folders (a `parent_folders`
entry must be on the computer of `code`), without MPI by default
(`withmpi = False`, one process).

```python
from aiida import orm
from aiida.engine import submit
from aiida.plugins import CalculationFactory

JqmcToolCalculation = CalculationFactory("jqmc.tool")

pw = orm.load_node(PW_PK)  # a finished PwCalculation
builder = JqmcToolCalculation.get_builder()
builder.code = orm.load_code("jqmc-tool@<computer>")
builder.command = orm.Str("qe")
builder.parent_folders = {"pw": pw.outputs.remote_folder}
builder.save_path = orm.Str("out")
builder.options = orm.Dict({"-k": "pgto+pw", "-j2": 1.0})
builder.metadata.options = {"queue_name": "<queue>", "account": "<account>", "max_wallclock_seconds": 600}
node = submit(builder)
# node.outputs.output_hamiltonian -> the `hamiltonian` of a JqmcCalculation
```

## Outputs and exit codes

`output_hamiltonian` (conversions) is the `hamiltonian_data.h5` written.
For a tiled conversion, `physical_structure` is the supercell structure read
back from that HDF5 with jQMC's loader. `conversion_metadata` records the
actual tiling matrix, representation and primitive block types, selected
supertwists, raw and normalized sector weights, electron counts, J3 basis,
jQMC build (the version and git commit jqmc-tool printed), source node UUID and Code UUID. These are output nodes of the
conversion CalcJob, while AiiDA's normal input links retain the primitive
source. The primitive input structure is never presented as the structure of
the QMC result.

Every subcommand appends one record to `jqmc_tool_output.jsonl`, which the job
retrieves: `result` when the command completed, `error` when it failed, with its
exception, or with type `Exit` and the printed message when jqmc-tool refused
its input (an `Error: ...` line). The parser requires that record: a job without
it did not give its result. It parses no text, except the orbital-selection
warnings of a conversion, which jqmc-tool only logs. A job runs one command, so
the file holds one record; a file with more is an error. The record of a command
whose result is a file (the conversions, `hamiltonian to-xyz`, `vmc average-wf`)
or a table (`vmc analyze-output`) holds no values: the file, or the graph, is the
result.

`output_parameters` (post-processing and `show-info`) are the fields of the
record (energy, forces, extrapolation or the system summary), `environment`
(the version and git commit of the jqmc-tool that ran) and `exception`, the
exception of an error record (`None` for a result). A conversion given
`orbital_selection` has `output_parameters` too, with the `orbital_selection`
field described above.

| status | label | meaning |
|---|---|---|
| 301 | `ERROR_OUTPUT_STDOUT_MISSING` | the stdout was not retrieved |
| 303 | `ERROR_TOOL_FAILED` | jqmc-tool wrote an error record: it raised an exception, or refused its input (type `Exit`, its `Error: ...` message) |
| 305 | `ERROR_NOT_STARTED` | jqmc-tool printed nothing on its stdout and gave no result |
| 307 | `ERROR_OUTPUT_MALFORMED` | `jqmc_tool_output.jsonl` is not the record of one command: it holds more than one record (e.g. a repeated submission ran two jobs in the job directory), or a line that is not JSON |
| 312 | `ERROR_OUTPUT_MISSING` | jqmc-tool ended without its result (no record, no Hamiltonian, energy, forces or extrapolation) |
| 313 | `ERROR_TILING_CONVERSION_FAILED` | jQMC rejected a tiled source, coset or option combination; the converter message is retained |
| 314 | `ERROR_TILING_OUTPUT_INVALID` | jQMC could not read the Hamiltonian that the converter wrote back as tiled (a `ValueError`, or an `OSError` of HDF5 for a file it cannot open); it is not stored as `output_hamiltonian` |

As for `JqmcCalculation`, a verdict set by the scheduler (e.g. the wall time) is
kept.

## Specification

```{eval-rst}
.. aiida-calcjob:: JqmcToolCalculation
    :module: aiida_jqmc.calculations.tool
```
