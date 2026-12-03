"""Map physical targets to their nearest grid node, with lower index breaking ties."""
import numpy as np


def map_target(grid, target):
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("A terminal requires three finite coordinates")
    indices = []
    for axis, value in zip(grid.axes, target):
        if value < axis[0] or value > axis[-1]:
            raise ValueError("Terminal outside the benchmark domain")
        indices.append(np.argmin(abs(axis-value)))
    return int(np.ravel_multi_index(indices, grid.shape))


def map_pair(grid, config, vertical_shift):
    # Synthetic sites keep their baseline offset from a vertically displaced layer.
    shift = np.array([0., 0., vertical_shift])
    return tuple(map_target(grid, np.asarray(config[key])+shift) for key in ("inlet_m", "outlet_m"))
