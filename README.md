# Karst Network Uncertainty Benchmark

Companion code and synthetic data for *Separating geological uncertainty from numerical errors in karst conduit network generation: A synthetic benchmark*.

This benchmark measures how a change in geological interpretation reaches a candidate conduit network through its cost field and the mapping of underground terminals. It also tests where a discrete graph creates or misses a connection. The six synthetic geological models have known interfaces, windows and fault offsets. An independent full-graph reference and a native pyKasso comparison make it possible to check the routing methods.

## Run the first example

From the repository root, using Conda and a Windows PowerShell terminal:

```powershell
conda env create -f environment.yml
conda activate karst-benchmark
python -B -m experiments.run quartet --config configs/quartet.json --out replay/example
```

Expect four records and four connected paths. In `replay/example/cost_contrasts.json`, the field-only change is approximately +0.9232 cost units, the mapping-only change is −4.4206 and their joint change is +0.5920. The interaction accounts for the difference. This small example uses one inlet and one outlet. The paired experiments in the paper also examine shared paths from two inlets. [Step-by-step tutorial](docs/TUTORIAL.md)

## Find and reproduce a result

| Task | Starting point |
|---|---|
| Find a study, its design, results and figure numbers | [Benchmark index](docs/BENCHMARKS.md) |
| Interpret matched comparisons, rule names and units | [Data dictionary](docs/DATA_DICTIONARY.md) |
| Interpret inputs, outputs and computational requirements | [User guide](docs/USER_GUIDE.md) |
| Check headline results using the supplied tables | Run `python -B -m tests.verify_claims --claims` in the main environment. |
| Trace sealed access and terminal feedback | [Paired access rules by graph](results/mechanisms/sealed_graphs.csv) · [Terminal conditions](results/mechanisms/terminal_conditions.csv) · [Feedback by design and field](results/mechanisms/paired_feedback.csv) |
| Compare costs of the same routes in two geologies | [Matched route rankings and geological exposure](results/mechanisms/path_rankings.csv) |
| Inspect the folded and faulted S5 comparison | [S5 design](configs/generator_comparison.json) · [Transfer results](results/generator_comparison/generator_agreement.csv) |
| Rebuild the scientific figures and tables or rerun the simulations | [Reproduction instructions](REPRODUCE.md) · [Main environment](environment.yml) · [Native solver environment](environment-pykasso.yml) |

The publication uses *barrier bed* for the higher-cost or sealed material. Historical column names containing `weak` identify this material. For example, `truth_weak_m` in the conceptual-bias results is the length of unique network segments inside the reference barrier. Each supplied input and result is synthetic. The field and terminal exchanges validate the generators' response to controlled changes. The user guide describes the reference calculations and the design units used for comparison.

## License and citation

The source code and documentation use the [MIT License](LICENSE). The synthetic inputs, fixtures, example results and archived experiment data in `configs/`, `tests/fixtures/`, `examples/` and `results/`, together with the reference counts in `tests/expected_claims.json`, use [Creative Commons Attribution 4.0 International](LICENSE-DATA). Third-party software retains its own licenses.

When reusing the data, credit Guanping An and Tao Huang, name the *Karst Network Uncertainty Benchmark*, link to the [repository](https://github.com/agp620/karst-benchmark) and the [data license](https://creativecommons.org/licenses/by/4.0/), and indicate any changes. Include the commit used so others can retrieve the same inputs. [Software citation](CITATION.cff)
