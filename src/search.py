"""Select layer widths using validation results alone."""
import pandas as pd


def frontier(table):
    # At equal size, consider the most accurate candidate first.
    ordered = table.sort_values(["file_bytes", "accuracy"], ascending=[True, False]).copy()
    previous = ordered.accuracy.cummax().shift(fill_value=-1)
    ordered["pareto"] = ordered.accuracy > previous
    return ordered


def select(table, budget=500_000):
    ordered = frontier(table)
    choices = []
    for tolerance in (0.5, 1, 2):
        eligible = ordered[ordered.drop_pp <= tolerance + 1e-10]
        choices.append((f"loss <= {tolerance} pp", eligible))
    affordable = ordered[ordered.file_bytes <= budget]
    choices.append((f"<= {budget} bytes", affordable.sort_values(
        ["accuracy", "file_bytes"], ascending=[False, True])))
    return pd.DataFrame([dict(rule=rule, bits=None if rows.empty else rows.iloc[0].bits)
                         for rule, rows in choices])
