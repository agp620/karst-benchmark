# User guide

Run commands from the repository root. Use the main environment for experiments, data analysis and plots. The native solver has a second environment because its Python and numerical stack differ. [Installation and replay commands](../REPRODUCE.md)

## Inputs and routing options

All coordinates use metres in local east, north and elevation axes. Synthetic targets and interfaces are specified in physical coordinates. Grid nodes, routed edges and terminal IDs depend on the panel and grid used.

| Entry point | Inputs and options | Output and expected behaviour |
|---|---|---|
| `python -m experiments.run quartet` | `--config` selects a JSON design and `--out` selects the output directory. The default input is [quartet.json](../configs/quartet.json). | Writes the effective config, one row per C00/C10/C01/C11, and the additive cost contrasts. A disconnected quartet yields a JSON null for the cost contrast. |
| `python -m figures.synthetic_geology` | `--model S3` draws the windowed-bed example; `--out replay/window.pdf` selects a new figure path. The [geology design](../configs/synthetic_geology.json) defines S0–S5 in a common domain. | Without a model selection the figure shows all six structures. The standard Figure 1 destination is under `figures/`. |
| `python -m experiments.uncertainty_propagation` followed by `python -m analysis.uncertainty_propagation` | The [paired design](../configs/uncertainty_propagation.json) fixes geological changes, physical targets, grid and three field seeds. Both commands accept `--out` for the result directory. | Network records and per-quartet metrics; the analysis writes conditional counts and feedback comparisons. Use the same result directory for both commands. |
| `python -m experiments.pykasso_runner` in the native environment | `--out` points to the directory containing `native_inputs.npz` and `native_jobs.json`. `--smoke --workers 1` checks one job. The complete design uses `--workers` to set process count. `--timing` selects the dedicated single-worker timing panel. | Smoke mode reports cases and failures. A full run writes native polylines, cell traces, costs and arrival fields summarized as corridor masks and diagnostic values. [Native input design](../configs/generator_comparison.json) |
| `python -m tests.verify_claims --claims` | Reads the supplied results and compares counts by seed with `tests/expected_claims.json`. | Prints JSON counts from the paper, including 576 field–mapping quartets, 168 with terminal movement and 45 paired search-cost checks. |

In the small example, `baseline_phase_m` and `perturbed_phase_m` denote vertical offsets of the bed. The terminal coordinates give the reference inlet and outlet. `horizontal_step_m` sets horizontal grid spacing and `vertical_to_horizontal` sets the vertical spacing relative to it. This example defines thickness vertically. The main analytical model defines planar thickness normal to the bed. `carbonate_cost` and `weak_cost` are rates per unit length. `field_seed` fixes the realization and permits comparison of four configurations under matched heterogeneity. The small regression harness supports `R0`, `R4`, `R0_seal` and `R5_seal`. In the connectivity panel, R0d averages endpoint costs, R3 samples eight subinterval midpoints, and R4 integrates intersections with geological interfaces. Rref supplies an independent graph reference. In the sealed fault tests, R5a requires positive opening width and R5b adds a finite support radius. The connectivity design specifies the tested radii in `configs/connectivity.json`.

## Reading the outputs

The [benchmark index](BENCHMARKS.md) links each study to its archived results. The [data dictionary](DATA_DICTIONARY.md) gives the units, matching keys and study-specific meanings of routing rules. In synthetic geology grid filenames such as `S0_h100m.npz`, `h100m` denotes 100 m spacing on both horizontal axes and 25 m vertically.

| Output | Meaning |
|---|---|
| `records.csv` | Match the model, grid, perturbation, terminal group, seed, rule and applicable feedback or sealing settings. `connected` records reachability under that rule. Fields containing `weak` refer to barrier material. For example, `truth_weak_m` is the length of unique network segments inside the reference barrier in the conceptual-bias experiment. Unreachable paths have undefined path-dependent metrics. |
| `quartets.csv` and `conditions.csv` | Matched effects and descriptive counts. In the field–terminal experiments the first index exchanges geology and the second exchanges terminals. The conceptual-bias experiment fixes terminals and crosses geology with numerical rule. |
| `regret` or `graph_regret` | Excess route cost in the reference geology, normalized by the reference-graph optimum for the same terminals. The S5 comparison also reports cost integrated along the native continuous polyline. |
| `paths.json.gz` and `native_paths.json.gz` | Route identifiers link network records to node sequences or native coordinates. For pyKasso, trace and continuous-polyline comparisons use different representations. |
| `corridor_masks.npz` | The final axis compresses candidate node sets. Unpack in C order on the 35 × 15 × 10 grid. Each mask takes the union of the two inlet-specific node sets at a relative cost tolerance of 1%, 3% or 5%. Decode the last axis with `numpy.unpackbits` and keep the first 5,250 bits. |
| `results/verification/regression.json` through `results/verification/generator_comparison.json` | Archived numerical checks and replay results. A dedicated stage verifier recomputes its scientific fields. Timings and memory measurements vary by machine. |

## Matched comparisons

The connectivity panel contains 292 graph designs. For sealed routing, count false positives among the 239 reference-disconnected graphs and false negatives among the 53 reference-connected graphs. The 576 core field and terminal quartets share the same field realization across their four configurations. The remapping comparison uses the 168 quartets in which a terminal changed node, separately for fixed and updated elevation profiles. Node-set Jaccard distance is one minus the ratio of the intersection size to the union size. In the fixed-terminal bias panel, evaluate the same two networks in both geological models. Of 108 designs, 36 changed network and nine of these reversed cost order. [Paired network costs](../results/mechanisms/path_rankings.csv)

## Computational requirements

The tested configuration used 64-bit Windows, a CPU and previously installed Conda environments. The main programs used Python 3.13.2 and the native pyKasso 1.0.1/HFM 0.2.13 programs used Python 3.11.14. The repository contains approximately 30 MiB of files. Environment installations, temporary copies, and regenerated results require additional disk space. The full native panel writes to a temporary working directory for each worker. Set `--workers 1` to process jobs sequentially. Plot regeneration uses Matplotlib.

The following measurements characterize individual commands on the test host (112 logical CPUs visible to Python, 255.6 GiB RAM). BLAS and OpenMP thread limits were one. Wall time includes interpreter startup; RSS is the sampled sum over the process tree at approximately 30 ms intervals and may count shared pages more than once. These are observed workloads. A minimum system RAM value and a full-suite time across different platforms have yet to be established.

| Workload | Wall time | Peak sampled RSS |
|---|---:|---:|
| Default four-configuration example | 1.27 s | 93 MiB |
| Check the paper's claims from the supplied result tables | 1.16 s | 86 MiB |
| One native pyKasso input with one worker | 10.28 s | 493 MiB |

The full transfer experiment has 408 unique native inputs. Table 3 in the paper measures routing costs within a balanced panel using different timing boundaries. Use the dedicated timing commands when reproducing that table. [Figure and table replay](../REPRODUCE.md)
