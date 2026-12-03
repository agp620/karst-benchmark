"""Stable experiment columns and route-stage process resource measurements."""
from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter
import psutil

ID = ["geometry_id", "concept_id", "perturbation_id", "grid_id",
      "endpoint_id", "field_seed", "routing_rule", "configuration"]
COLUMNS = ID + ["connected", "path_cost", "network_length", "weak_length", "runtime", "peak_memory"]


@contextmanager
def measure():
    process = psutil.Process()
    stop = Event()
    peak = [process.memory_info().rss]
    def sample():
        while not stop.wait(0.005):
            peak[0] = max(peak[0], process.memory_info().rss)
    worker = Thread(target=sample, daemon=True)
    result = {}
    worker.start()
    start = perf_counter()
    try:
        yield result
    finally:
        result["runtime"] = perf_counter() - start
        stop.set()
        worker.join()
        result["peak_memory"] = max(peak[0], process.memory_info().rss)
