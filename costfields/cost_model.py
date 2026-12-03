"""L0--L2 unit travel costs on physical coordinates."""
from dataclasses import dataclass, field
import numpy as np
from geology.synthetic_models import coordinates


@dataclass
class CostField:
    model: object
    params: dict
    modes: np.ndarray = field(init=False, repr=False)
    phase: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        p = self.params.copy()
        self.params = p
        if p["features"] < 1 or min(p["minimum"], p["carbonate"], p["weak"],
                                    p["correlation_length_m"], p["fault_decay_m"]) <= 0:
            raise ValueError("Positive costs, length scales and feature count are required")
        rng = np.random.default_rng(p["seed"])
        self.modes = rng.normal(size=(p["features"],3))/p["correlation_length_m"]
        self.phase = rng.uniform(0,2*np.pi,p["features"])

    def noise(self, xyz):
        points = coordinates(xyz)
        flat = points.reshape(-1,3)
        values = np.empty(len(flat))
        for i in range(0,len(flat),8192):
            coords = flat[i:i+8192] - self.model.anchor
            angles = coords @ self.modes.T + self.phase
            values[i:i+len(coords)] = np.sqrt(2/len(self.phase))*np.cos(angles).sum(axis=1)
        return values.reshape(points.shape[:-1])

    def __call__(self, xyz, level="L0", terminals=None):
        p = coordinates(xyz)
        cfg = self.params
        base = np.where(self.model.weak(p),float(cfg["weak"]),float(cfg["carbonate"]))
        if level == "L0":
            return base
        if level not in ("L1","L2"):
            raise ValueError("Expected cost level L0, L1 or L2")
        cost = base + cfg["sigma"]*self.noise(p)
        if level == "L2":
            ends = coordinates(terminals)
            if ends.shape != (2,3):
                raise ValueError("L2 requires two physical terminals")
            if self.model.faults:
                distance = np.minimum.reduce([abs(f.signed_distance(p,self.model.anchor[2]))
                                              for f in self.model.faults])
                cost -= cfg["fault_preference"]*np.exp(-distance/cfg["fault_decay_m"])
            delta = ends[1]-ends[0]
            span2 = delta[:2] @ delta[:2]
            if span2 == 0:
                raise ValueError("L2 elevation profile requires distinct horizontal terminal locations")
            t = np.clip(np.sum((p[...,:2]-ends[0,:2])*delta[:2],axis=-1)/span2,0,1)
            cost += cfg["elevation_penalty_per_m"]*abs(p[...,2]-ends[0,2]-t*delta[2])
        return np.maximum(cfg["minimum"], cost)
