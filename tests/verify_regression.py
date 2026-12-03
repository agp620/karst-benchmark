"""Copy just code and configs to a clean directory, rerun and compare with locked controls."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from metrics.record import COLUMNS, ID

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT/"tests/fixtures"
PACKAGES = ["geology","routing","terminals","reference","experiments","metrics","analysis","costfields"]


def read_paths(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return json.load(stream)


def verify():
    report = {}
    with TemporaryDirectory(prefix="karst_regression_") as temp:
        clean = Path(temp)
        for name in PACKAGES:
            folder = clean/name
            folder.mkdir()
            for py in (ROOT/name).glob("*.py"):
                shutil.copyfile(py,folder/py.name)
        (clean/"configs").mkdir()
        for name in ("regression","network_controls","quartet"):
            shutil.copyfile(ROOT/"configs"/(name+".json"),clean/"configs"/(name+".json"))

        def run(module, *args):
            # Only the copied project is prepended to the isolated interpreter path.
            code = "import runpy,sys;sys.path.insert(0,'.');runpy.run_module(sys.argv.pop(1),run_name='__main__')"
            subprocess.run([sys.executable,"-I","-B","-c",code,module,*args],cwd=clean,check=True)

        for mode, path in [("regression","slabs"),("quartet","pair1"),("quartet","pair2")]:
            run("experiments.run",mode,"--out",path)
        run("experiments.network_controls","--out","networks")
        def records(name):
            data = pd.read_csv(clean/name/"records.csv")
            assert set(COLUMNS)<=set(data) and not data.duplicated(ID).any()
            assert data[ID].notna().all().all() and data.runtime.gt(0).all() and data.peak_memory.gt(0).all()
            outcomes = data[["path_cost","network_length","weak_length"]]
            assert outcomes[data.connected].notna().all().all() and outcomes[~data.connected].isna().all().all()
            return data
        data = records("slabs")
        expected = pd.read_csv(FIX/"synthetic_routes.csv")
        mapped = data.rename(columns=dict(geometry_id="model", routing_rule="rule", connected="routed",
                             network_length="length_m", weak_length="oracle_weak_m"))
        pd.testing.assert_frame_equal(expected,mapped[expected.columns],rtol=1e-12,atol=1e-10)
        pd.testing.assert_frame_equal(pd.read_csv(clean/"slabs/sampling.csv"),pd.read_csv(FIX/"sampling.csv"),
                                      rtol=1e-12,atol=1e-10)
        finite = data[data.routing_rule.isin(["R0","R4"])]
        lengths = finite.groupby("routing_rule").size()
        assert list(lengths)==[117,117] and len(data)==468 and data.geometry_id.nunique()==13
        report["slab_records"] = len(data)
        report["cases_per_rule"] = lengths.iloc[0].item()
        report["folded_edge_controls"] = 4
        report["unpriced_paths"] = finite.groupby("routing_rule").unpriced_weak_path.sum().to_dict()
        report["max_abs_weak_length_error_m"] = (finite.charged_weak_m-finite.weak_length).abs().groupby(finite.routing_rule).max().to_dict()
        second = records("pair2")
        stable = second.columns.difference(["runtime","peak_memory"])
        pd.testing.assert_frame_equal(records("pair1")[stable], second[stable], check_exact=True)
        assert set(second.configuration)=={"C00","C10","C01","C11"}
        report["seeded_quartet_replay"] = "identical paths and scientific columns"
        multi = records("networks")
        prior = pd.read_csv(FIX/"synthetic_networks.csv")
        pd.testing.assert_frame_equal(prior,multi[prior.columns],rtol=1e-12,atol=1e-10)
        paths = read_paths(clean/"networks/paths.json.gz")
        assert paths == read_paths(FIX/"synthetic_paths.json.gz") and len(paths)==240
        report["multi_inlet_networks"] = len(paths)
        report["identical_inlet_paths"] = sum(len(rec["paths"]) for rec in paths)
        # Verify published regression example/records when present, excluding resource timings.
        for result, saved in [("slabs","results/regression"),("networks","results/network_controls"),
                              ("pair1","examples/quartet")]:
            path=ROOT/saved/"records.csv"
            if path.exists():
                cols=records(result).columns.difference(["runtime","peak_memory"])
                pd.testing.assert_frame_equal(pd.read_csv(path)[cols],records(result)[cols],check_exact=True)
    report["fixture_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FIX.iterdir()) if p.is_file()}
    report["versions"] = {pkg:importlib.metadata.version(pkg) for pkg in ["numpy","scipy","pandas","psutil","scikit-image"]}
    report["python"] = sys.version.split()[0]
    report["clean_run_inputs"] = "Python modules and three JSON configurations"
    report["status"] = "passed"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(), indent=2)
    if args.report:
        args.report.write_text(report+"\n",encoding="utf8")
    print(report)
