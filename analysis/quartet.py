"""Paired two-factor effects for any scalar response on a complete quartet."""
def contrasts(values):
    baseline, field_only, mapping_only, joint = (values[c] for c in ("C00", "C10", "C01", "C11"))
    return dict(field=field_only-baseline, mapping=mapping_only-baseline,
                interaction=joint-field_only-mapping_only+baseline, joint=joint-baseline)
