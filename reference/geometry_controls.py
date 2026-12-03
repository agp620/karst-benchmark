"""Closed-form reference measures for the four simple bed geometries."""
import math


def controls(model):
    if model.name not in {"S1", "S2", "S3", "S4"}:
        raise ValueError("Closed-form controls cover the four single-bed models")
    bed, = model.beds
    h = bed.thickness_m
    measures = {"normal_thickness_m": h,
                "vertical_thickness_m": h/math.cos(math.radians(model.dip_deg))}
    if model.name == "S3":
        window, = bed.windows
        measures.update(window_area_m2=math.pi*window.radius_m**2, window_diameter_m=2*window.radius_m)
    if model.name == "S4":
        # The shipped horizontal bed is bounded by parallel horizontal planes on each side.
        fault, = model.faults
        overlap = max(0,abs(fault.throw_m)-h)
        width = model.bounds[1][1]-model.bounds[1][0]
        measures.update(vertical_throw_m=fault.throw_m, juxtaposed_vertical_span_m=overlap,
                        juxtaposed_fault_area_m2=width*overlap/math.sin(math.radians(fault.dip_deg)))
    return measures
