# Tutorial: separating a changed field from a moved terminal

Activate `karst-benchmark` and run these examples from the repository root. Outputs go to `replay/`, separate from the supplied experiment tables.

## 1. Reproduce the dipping-bed example

```powershell
python -B -m experiments.run quartet --config configs/quartet.json --out replay/example
Get-Content replay/example/cost_contrasts.json
```

The bed shifts upward by 25 m. The four paths share a seed. C10 changes only the geological field, C01 changes only the terminal mapping, and C11 changes both. Inspect `inlet_node`, `outlet_node`, `path_cost` and `weak_length` in `records.csv`. The default output has the following costs (rounded).

| Configuration | Meaning | Total path cost |
|---|---|---:|
| C00 | Original field and terminals | 488.1290 |
| C10 | Changed field, original terminals | 489.0522 |
| C01 | Original field, changed terminals | 483.7084 |
| C11 | Changed field and terminals | 488.7210 |

The field effect is C10 − C00 (+0.9232) and the mapping effect is C01 − C00 (−4.4206). The joint change of +0.5920 includes an interaction of +4.0893. Inspect the full-precision [reference rows](../examples/quartet/records.csv) and [contrasts](../examples/quartet/cost_contrasts.json).

## 2. Check a change with a known answer

Use the same offset in both geological models. This also makes both terminal mappings identical in the small example. Save the modified configuration under `replay/`, which step 1 has already created.

```powershell
python -c "import json; from pathlib import Path; c=json.loads(Path('configs/quartet.json').read_text()); c['perturbed_phase_m']=c['baseline_phase_m']; Path('replay/no-change.json').write_text(json.dumps(c),encoding='utf8')"
python -B -m experiments.run quartet --config replay/no-change.json --out replay/no-change
Get-Content replay/no-change/cost_contrasts.json
```

All four paths have the same cost and the four reported contrasts are zero. Restore the original design by selecting `configs/quartet.json` again.

## 3. Trace a paper result to its denominator

The main paired experiment uses two inlets and one outlet. The matched unit is the quartet. To see how often mapping dominates *conditional on a terminal actually moving*, select the R4 core quartets for the node-set displacement metric, then group by the elevation-preference rule:

```python
import pandas as pd

q = pd.read_csv("results/uncertainty_propagation/quartets.csv")
moved = q[
    (q["panel"] == "core")
    & (q["routing_rule"] == "R4")
    & (q["metric"] == "occupied_distance")
    & q["moved"]
]
print(pd.crosstab(moved["feedback"], moved["dominance"]))
```

Both rows describe the same 168 moved-terminal quartets. With the original elevation preference held fixed, the counts are 102 field-dominated, 63 mapping-dominated and 3 ties. Updating the preference gives 63, 99 and 6. The other 408 core quartets kept the same terminal mapping. The reported shift from 63 to 99 is a change in classification within matched generator runs. [Quartet data](../results/uncertainty_propagation/quartets.csv) · [Published panel counts](../results/uncertainty_propagation/conditions.csv)

## 4. Check the external solver

With the native environment installed, use the distributed inputs for one direct fast-marching run:

```powershell
conda run -n karst-benchmark-pykasso python -B -m experiments.pykasso_runner --out results/generator_comparison --smoke --workers 1
```

Expected output is `1 cases, 0 failures []`. This checks generation from the supplied node cost and endpoints. For all 408 native inputs, including the S5 comparison, follow the [full replay sequence](../REPRODUCE.md).
