"""Manuscript figures for the synthetic benchmark."""

def probe_rule_label(rule, radius_m):
    """Use manuscript rule names for the archived endpoint and four-probe methods."""
    if rule == "M1":
        return "R0d"
    return f"R5b ({radius_m:g} m)" if rule == "R5" else rule
