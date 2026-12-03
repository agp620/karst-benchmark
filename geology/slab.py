"""Local Cartesian slab with an optional vertical fault and cylindrical opening (metres)."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Slab:
    h: float
    slope: float
    throw: float
    phase: float
    fault_x: float
    window_center: tuple
    radius: float

    analytic = True
    # segments returns one-based ranks relative to descending scalar thresholds.
    weak_rank = 2

    @property
    def thresholds(self):
        return np.array([self.h / 2, -self.h / 2])

    def __call__(self, xyz):
        x, _, z = xyz.T
        side = x - self.fault_x if self.throw else np.ones(len(x))
        return z - self.phase - self.slope*x - self.throw*(side >= 0), side

    def weak_nodes(self, xyz):
        scalar, _ = self(xyz)
        offset = xyz[:, :2] - self.window_center
        return (abs(scalar) < self.h/2) & (np.sum(offset**2, axis=1) >= self.radius**2)

    def zero_width_contact(self, a, b, min_overlap):
        dx = b[:, 0] - a[:, 0]
        cross = ((a[:, 0] < self.fault_x) != (b[:, 0] < self.fault_x)) & bool(self.throw)
        t = np.divide(self.fault_x-a[:, 0], dx, out=np.zeros(len(a)), where=dx != 0)
        z = a[:, 2] + t*(b[:, 2]-a[:, 2]) - self.phase - self.slope*self.fault_x
        clearance = np.minimum(z-self.h/2, self.throw-self.h/2-z)
        return cross & (clearance >= -1e-8) & (clearance < min_overlap)


def window_interval(a,b,radius,center):
    # Disk in the horizontal plane, centred off the straight terminal line.
    v=b[:,:2]-a[:,:2]; q=a[:,:2]-center
    A=(v*v).sum(1); B=(q*v).sum(1); C=(q*q).sum(1)-radius**2
    disc=B**2-A*C
    lo=np.ones(len(a));hi=np.zeros(len(a))
    hit=(A>0)&(disc>0)&(radius>0)
    lo[hit]=np.clip((-B[hit]-np.sqrt(disc[hit]))/A[hit],0,1)
    hi[hit]=np.clip((-B[hit]+np.sqrt(disc[hit]))/A[hit],0,1)
    vertical=(A==0)&(C<0)&(radius>0)
    lo[vertical]=0;hi[vertical]=1
    return lo,hi
