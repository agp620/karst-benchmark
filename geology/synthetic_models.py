"""Analytical stratigraphy in local east, north and elevation coordinates (metres)."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic_geology.json"
WINDOW_CARBONATE = -1


def coordinates(xyz):
    points = np.asarray(xyz, dtype=float)
    if points.ndim == 0 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite Cartesian coordinates with shape (..., 3)")
    return points


@dataclass(frozen=True)
class Window:
    x_m: float
    y_m: float
    radius_m: float

    def radial_distance(self, p):
        return np.hypot(p[..., 0]-self.x_m, p[..., 1]-self.y_m)


@dataclass(frozen=True)
class Bed:
    offset_m: float
    thickness_m: float
    windows: tuple


@dataclass(frozen=True)
class Fault:
    x_m: float
    dip_deg: float
    throw_m: float

    def signed_distance(self, p, anchor_z):
        dip = np.deg2rad(self.dip_deg)
        c = 0. if self.dip_deg == 90 else np.cos(dip)
        return (p[..., 0]-self.x_m)*np.sin(dip) + (p[..., 2]-anchor_z)*c


@dataclass(frozen=True)
class Fold:
    amplitude_m: float
    wavelength_m: float
    azimuth_deg: float


@dataclass(frozen=True)
class Geology:
    name: str
    label: str
    anchor: tuple
    bounds: tuple
    dip_deg: float
    strike_deg: float
    beds: tuple
    faults: tuple
    fold: Fold | None
    role: str

    @property
    def normal(self):
        dip, strike = np.deg2rad([self.dip_deg, self.strike_deg])
        return np.array([np.sin(dip)*np.cos(strike), -np.sin(dip)*np.sin(strike), np.cos(dip)])

    def stratigraphic_coordinate(self, xyz):
        p = coordinates(xyz)
        x, y, z = (p[..., i]-self.anchor[i] for i in range(3))
        if self.fold is not None:
            f = self.fold
            angle = np.deg2rad(f.azimuth_deg)
            along = x*np.sin(angle) + y*np.cos(angle)
            z = z - f.amplitude_m*np.sin(2*np.pi*along/f.wavelength_m)
        for fault in self.faults:
            z = z - fault.throw_m*(fault.signed_distance(p, self.anchor[2]) >= 0)
        nx, ny, nz = self.normal
        return nx*x + ny*y + nz*z

    def units(self, xyz):
        """Carbonate units 0,2,4; weak beds 1,3 (bottom first); window infill -1."""
        p = coordinates(xyz)
        s = self.stratigraphic_coordinate(p)
        units = np.zeros(s.shape, dtype=np.int8)
        for i, bed in enumerate(self.beds):
            low, high = bed.offset_m-bed.thickness_m/2, bed.offset_m+bed.thickness_m/2
            inside = (s >= low) & (s <= high)
            units = np.where(s > high, 2*i+2, units)
            units = np.where(inside, 2*i+1, units)
            for w in bed.windows:
                units = np.where(inside & (w.radial_distance(p) < w.radius_m), WINDOW_CARBONATE, units)
        return units.astype(np.int8)

    def weak(self, xyz):
        units = self.units(xyz)
        return (units > 0) & (units % 2 == 1)

    def axes(self, step_m):
        step = np.asarray(step_m, dtype=float)
        if step.shape != (3,) or not np.isfinite(step).all() or (step <= 0).any():
            raise ValueError("Three positive finite spacings required")
        out = []
        for (lo, hi), ds in zip(self.bounds, step):
            n = round((hi-lo)/ds)
            if n < 1 or not np.isclose(n*ds, hi-lo, atol=1e-8, rtol=0):
                raise ValueError("Grid spacing must divide the physical domain")
            out.append(np.linspace(lo, hi, n+1))
        return tuple(out)

    def sample(self, step_m):
        axes = self.axes(step_m)
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        return axes, self.units(points)


def load_models(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding="utf8"))
    models = {}
    for name, desc in cfg["models"].items():
        beds = tuple(Bed(b["offset_m"], b["thickness_m"], tuple(Window(**w) for w in b["windows"]))
                     for b in desc["layers"])
        faults = tuple(Fault(**f) for f in desc["faults"])
        fold = Fold(**desc["fold"]) if desc["fold"] else None
        if not 0 <= desc["dip_deg"] < 90 or any(not 0 < f.dip_deg <= 90 for f in faults):
            raise ValueError(f"Invalid bedding or fault dip in {name}")
        if any(b.thickness_m <= 0 or any(w.radius_m <= 0 for w in b.windows) for b in beds):
            raise ValueError(f"Invalid layer or window in {name}")
        if any(a.offset_m+a.thickness_m/2 >= b.offset_m-b.thickness_m/2 for a,b in zip(beds,beds[1:])):
            raise ValueError(f"Beds must be ordered and separated in {name}")
        if fold and fold.wavelength_m <= 0:
            raise ValueError(f"Invalid fold wavelength in {name}")
        models[name] = Geology(name, desc["label"], tuple(cfg["anchor_m"]), tuple(map(tuple,cfg["bounds_m"])),
                               desc["dip_deg"],desc["strike_deg"],beds,faults,fold,desc.get("role","mechanism"))
    return cfg, models
