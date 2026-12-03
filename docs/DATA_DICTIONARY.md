# Benchmark data dictionary

Each folder under `results/` corresponds to a scientific study. A record describes a configuration or route in that study. The [benchmark index](BENCHMARKS.md) identifies the input, result and reference for each comparison.

## Matching records

| Field | Meaning and scope |
|---|---|
| `geometry_id`, `concept_id`, `perturbation_id` | Synthetic structure, geological interpretation and perturbation. S0–S5 identify homogeneous carbonate, a horizontal bed, a dipping bed, a windowed bed, a fault offset and folded/faulted beds, respectively. |
| `grid_id`, `phase`, `neighbors` | Lattice specification, translation relative to the geology, and graph neighborhood. In the connectivity study, `phase` is a fraction of a grid step. |
| `endpoint_id`, `field_seed` | Terminal layout and random-field realization. Hold both fixed when comparing numerical rules within a design. E1–E6 are layout identifiers. |
| `configuration` | In the propagation study, the two digits of C00, C10, C01 and C11 select the geological field and terminal mapping. In the bias experiment, the comparison crosses geological interpretation with routing rule at fixed terminals. |
| `panel`, `regime`, `feedback` | Study subset, finite-cost or sealed treatment, and fixed or updated preferred elevation profile. Keep these keys when pairing rows from the relevant study. |
| `observation_seed`, `fit_id` | Realization of a synthetic survey and identifier for its geological fit. The observation seed controls survey variability. The field seed controls routing-cost variability. |
| `task`, `path_id`, `path_sha256` | A shared solver input, a key to archived route geometry, and a digest of a node sequence where available. Several matched records may refer to the same path. |

## Geometry, admissibility and cost

The 24 volumes in [synthetic geology](../results/synthetic_geology/) use `S<i>_h<spacing>m.npz`. Here `h` in the **filename** is horizontal grid spacing. Both horizontal axes have that spacing and the vertical increment is one quarter of it. The files store axes `x_m`, `y_m`, `z_m` in metres and lithology in `unit`. In the connectivity CSVs, the column `h` denotes bed thickness. Horizontal and vertical spacing in those tables are `dx` and `dz`.

| Field or rule | Interpretation |
|---|---|
| `physical_open` / `continuous_connected`, `reference_connected`, `connected` | Positive-width geological opening or analytical connectivity for the design, reachability on the independent reference graph, and reachability under the evaluated routing rule. These quantities can differ on the same design. |
| `false_connected`, `missed_connected`, `fp_rate`, `fn_rate` | Under sealing, false positives use reference-disconnected graphs as their denominator and false negatives use reference-connected graphs. In the representation-error table, the graph is compared with continuous geology. |
| `routing_rule` | R0d uses endpoint averaging, R3 samples eight subinterval midpoints, R4 integrates the interface crossings and Rref denotes the study's independent reference. In the generator comparison M0 uses geometric length and M1 is the endpoint-average method displayed as R0d. |
| `R5`, `R5a`, `R5b`, `support_m`, `radius_m` | In reference validation, R5 enables the geometric opening test. In the core connectivity and bias records, R5 includes the configured 5 m support test. In the generator comparison, R5 uses the configured 5 m probe. The [mechanism table](../results/mechanisms/sealed_graphs.csv) explicitly labels the positive-width gate R5a and the four-probe gate R5b, with offsets of 1, 2, 5 or 10 m. |
| `pi_e_lower`, `pi_e_upper` | Bounds of the dimensionless normal edge-span/bed-thickness bin. `total`, `exact_weak` and `missed` in [edge-span bins](../results/connectivity/edge_span_bins.csv) are counts. |
| `path_cost`, `reference_cost`, `reference_optimum`, `regret` / `graph_regret` | Cost under the generating method, the selected network's cost under the reference, the minimum reference cost for the same terminals, and relative excess cost. A reported regret of 0.01 means 1%. The native comparison also stores `raw_reference_cost` for its continuous polyline. |
| `network_length`, `weak_length`, `truth_weak_m` | Lengths in metres. The historical word `weak` denotes the barrier bed. In the bias study, `truth_weak_m` measures the length of unique network segments inside the reference barrier. |

## Matched effects and diagnostics

| Field | Meaning and units |
|---|---|
| `metric`, `field`, `mapping`, `joint`, `interaction` | In propagation quartets, the first three contrasts are C10−C00, C01−C00 and C11−C00. Interaction is the joint contrast minus the two single changes. Each has the units of the named metric. |
| `occupied_distance` / `node_distance`, `buffer_distance`, `p90_m` | Jaccard distance between occupied node sets, Jaccard distance between buffered measurement-grid sets, and the larger of the two directed length-weighted 90th-percentile route distances in metres. Jaccard distances range from 0 to 1. |
| `moved`, `max_move_m`, `D_FE`, `dominance` | Whether any terminal changed node, the largest mapping shift in metres, field contrast minus mapping contrast, and the resulting classification for the spatial metric under the study tolerance. |
| `B_G`, `B_N`, `I_GN`, `B_total` | Geological, numerical, interaction and total contributions for the stated response metric in the four-cell error decomposition. |
| `biased_order`, `reference_order`, `same_paths` | Ordering of the same two routes under biased and reference geology, and whether their route identifiers agree. The denominator for reversals among changed routes is 36 of 108 fixed-terminal designs. |
| `runtime`, `peak_memory`, `edge_queries`, `point_queries` | Elapsed seconds, sampled resident memory in bytes, and counts of edge and point evaluations. Timing summaries that explicitly end in `_ms` use milliseconds. Counts and timings from different solvers can have different scopes. |

The [timing panel](../results/generator_comparison/routing_performance.csv) keeps a separate row for each repeat. The [component timings](../results/diagnostics/timing_components.csv) partition elapsed time for the paired full and screened searches. Missing route-dependent values can occur when the design is disconnected.
