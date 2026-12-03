# Reproducing the synthetic karst network benchmark

All inputs needed by the experiments are included. Coordinates are in metres. Model classes S0–S5 describe analytical geology. The validation target is the response of the candidate-network generators to controlled geological and numerical changes.

## Environment and a short replay

Run these commands from the source-tree root containing `configs/` and `experiments/`. The [user guide](docs/USER_GUIDE.md) lists computational requirements and the [tutorial](docs/TUTORIAL.md) includes expected outputs. For the main suite use [the pinned numerical environment](environment.yml). For native pyKasso use [the separate solver environment](environment-pykasso.yml). The supplied scripts were exercised on Windows. Package availability for other operating systems depends in particular on the HFM binary.

```powershell
conda env create -f environment.yml
conda env create -f environment-pykasso.yml
conda activate karst-benchmark-pykasso
$nativePython = (Get-Command python).Source
conda activate karst-benchmark
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m experiments.run quartet --config configs/quartet.json --out replay/example
python -B -m unittest discover -s tests
python -B -m tests.verify_claims --claims
```

The example produces four single-inlet paths with configurations C00–C11 and a cost contrast. The tests exercise geometry, boundary conditions, network metrics and search. The claims check reads the supplied per-design records and verifies the paper's main counts, seed sensitivity and timing comparisons. Each bundled file has a SHA-256 value in `SHA256SUMS`.

## Source data and figure production

The input configurations for the quartet, network and regression examples are in `configs/`. Each run writes a copy of its configuration to its output directory.

Each study has a JSON design in `configs/` and a results directory under `results/`. The user guide describes the design units and references used for comparison. `records.csv` files contain per-configuration results. Keep the panel, model, perturbation, terminal, seed, rule, regime or feedback setting, and configuration when joining rows. A route can be reused across several matched interventions. CSV time columns and process memory depend on the execution environment.

Run the seven commands from the repository root to write nine scientific figures as PDFs under `figures/`. The scripts also write CSV tables for reference validation, connectivity performance, the matched design counts and computational efficiency, plus the cost values in Figure 7. In the timing table, each network contributes its median across three runs. The summary uses the median across the 15 networks.

```powershell
python -B -m figures.synthetic_geology
python -B -m figures.reference_validation
python -B -m figures.connectivity
python -B -m figures.uncertainty_propagation
python -B -m figures.geological_bias
python -B -m figures.geological_reconstruction
python -B -m figures.generator_comparison
```

## Scientific replays

The reference panel supports two replay modes. In the pinned Windows environment, `python -B -m tests.verify_reference_validation --strict` checks the archived CSV values (excluding run time and memory) and path file exactly. For another numerical stack, use `python -B -m tests.verify_reference_validation --portable`. Both modes rerun the independent geometry and graph solvers. The portable check requires exact agreement on identifiers, connectivity, graph size, pruned-edge counts, selected and reference node sequences, and path hashes.

The number of edges evaluated during a search can vary when provisional shortest paths are tied or nearly tied. Each replay checks that the evaluated edge IDs are unique and belong to the graph and that every edge on the selected path was evaluated. The portable report lists how many searches changed their evaluation count and the largest count difference. The archived counts remain available for performance comparisons in the pinned environment.

Portable replay allows an absolute difference of 10⁻⁹ m for lengths and continuous path coordinates, consistent with the endpoint check in the continuous reference solver. For costs it uses 10⁻⁹ cost units plus a relative allowance of 10⁻¹². Relative errors use an absolute allowance of 10⁻¹² and percentage excesses use 10⁻⁹ percentage points. These replay tolerances are tighter than the independent edge and minimum-cost acceptance limits in the [reference design](configs/reference_validation.json). Portable mode prints its report. Use `--report replay/reference-portable.json` to save it separately.

The Linux CI job reruns the reference panel and checks the archived claims. Use the full main environment for the unit suite and GemPy reconstruction, and the separate native environment for the pyKasso replay below.

The [benchmark index](docs/BENCHMARKS.md) maps the former study numbers to these commands. The [data dictionary](docs/DATA_DICTIONARY.md) describes the quantities that the checks compare.

To reconstruct the numerical panels in order, use a fresh working copy. The generators write result files under their respective directories, including new measured timings. The dedicated verifiers independently rerun or reprice results and compare the reported scientific fields to their baselines. The stored verification records accompany the original measurements. For a strict comparison with the distributed snapshot, run the verifiers on an unmodified checkout first.

| Experiment | Generate and analyze | Independently check |
|---|---|---|
| Migration controls | `python -B -m experiments.run regression --out results/regression` and `python -B -m experiments.network_controls --out results/network_controls` | `python -B -m tests.verify_regression` |
| Analytical geology | `python -B -m experiments.synthetic_geology --export-grids results/synthetic_geology` | The same entry point checks geometry, shared nodes and fields and writes the synthetic geology verification record. |
| Independent reference paths | `python -B -m experiments.reference_validation` | `python -B -m tests.verify_reference_validation` |
| Connectivity | `python -B -m experiments.connectivity`, then `python -B -m analysis.connectivity` | `python -B -m tests.verify_connectivity` |
| Field and mapping | `python -B -m experiments.uncertainty_propagation`, then `python -B -m analysis.uncertainty_propagation` | `python -B -m tests.verify_uncertainty_propagation` |
| Conceptual bias | `python -B -m experiments.geological_bias`, then `python -B -m analysis.geological_bias` | `python -B -m tests.verify_geological_bias` |
| Access rules, profile feedback and route ranking | `python -B -m analysis.mechanisms` uses the stored connectivity, terminal and bias designs. | `python -B -m tests.verify_claims --claims` checks the published counts. The repository check also rebuilds and compares all five CSVs. |
| Synthetic surveys | `python -B -m experiments.geological_reconstruction`, then `python -B -m experiments.reconstructed_networks` and `python -B -m analysis.geological_reconstruction` | `python -B -m tests.verify_geological_reconstruction` |

For transfer and timing, use the two interpreters identified above. Run the two timing commands without competing simulations. Cached runtime fields in the main configuration tables are excluded from deterministic replay. Table 3 uses the balanced cold-pricing and native timing panel.

```powershell
python -B -m experiments.comparison_design
& $nativePython -B -m experiments.pykasso_runner --out results/generator_comparison --workers 6
python -B -m experiments.generator_comparison
python -B -m analysis.generator_comparison
& $nativePython -B -m experiments.pykasso_runner --out results/generator_comparison --timing
python -B -m experiments.routing_efficiency
python -B -m tests.verify_generator_comparison --native-python $nativePython --workers 6
```

To repeat the elevation-penalty and timing analyses, run the following commands sequentially in the main environment. The first reroutes the original R4 design and checks the nominal contrasts against the archived node-set distances and classifications. The second checks every profiled run against its original optimum and edge count. Compare stage timings within the same run environment. The archived CSVs are in `results/diagnostics/`. These commands write the replay to a separate directory.

```powershell
python -B -m analysis.elevation_sensitivity --out replay/diagnostics
python -B -m analysis.timing_components --out replay/diagnostics
```

## Verify a clean checkout

The verifier checks files against `SHA256SUMS` and runs the scientific workflows in a temporary copy. It recomputes the mechanism tables and elevation sensitivity, runs the four-configuration example and the zero-change control, runs the unit tests and regenerates the figures and numerical tables. Use the native interpreter selected above to include a pyKasso smoke test.

```powershell
python -B -m tests.verify_claims --repository . --native-python $nativePython --report replay/repository-verification.json
```

For a quick numerical check, use `python -B -m tests.verify_claims --claims`. It compares counts computed from individual records against the frozen counts for each field seed in [expected_claims.json](tests/expected_claims.json).

## Availability

The [GitHub repository](https://github.com/agp620/karst-benchmark) contains the code and all synthetic inputs and archived results. Record the Git commit identifier when reporting a replay. See the [software license](LICENSE), [data license](LICENSE-DATA) and [citation metadata](CITATION.cff).
