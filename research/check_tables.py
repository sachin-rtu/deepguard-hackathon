"""Check the published aggregate arithmetic. No packages or private files needed."""

from csv import DictReader
from math import isclose
from pathlib import Path

from metrics import CompressionGrid

BASE = Path(__file__).resolve().parent


def rows(name):
    with (BASE / "tables" / (name + ".csv")).open(newline="", encoding="utf8") as f:
        return list(DictReader(f))


def near(x, y):
    if not isclose(x, y, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Expected {x}, found {y}")


auc = {
    (r["cohort"], r["model"], r["genuine"], r["fake"]): float(r["auc"])
    for r in rows("auc_grid")
}
if len(auc) != 36:
    raise ValueError("Expected 36 AUCs")
for table, expected in {
    "fixed_count": 4,
    "operating_points": 6,
    "rankings": 12,
    "resampling": 18,
    "allocations": 4,
    "sensitivity": 18,
    "ratios": 306,
}.items():
    if len(rows(table)) != expected:
        raise ValueError(f"Unexpected row count in {table}")

for p in rows("fixed_count"):
    k, m = p["cohort"], p["model"]
    R, F = int(p["n_real"]), int(p["n_fake"])
    a, b, low, high = [
        auc[k, m, "crf" + str(g), "crf" + str(f)]
        for g, f in [(32, 23), (23, 32), (23, 23), (32, 32)]
    ]
    grid = CompressionGrid(low, a, b, high)
    q = (F - R) / (2 * F)
    e1 = (1 - q) * a + q * high
    e2 = (1 - q) * b + q * low
    near(e1, float(p["expected_A"]))
    near(e2, float(p["expected_B"]))
    near(e1 - e2, float(p["fixed_count_gap"]))

    def match(row, k=k, m=m):
        return row["cohort"] == k and row["model"] == m

    (full,) = [r for r in rows("rankings") if match(r) and r["subset"] == "all"]
    near(int(full["ties_either"]), 0)
    near(grid.full_gap, float(full["signed_swap"]))
    near(grid.fixed_total_gap(R / F), float(p["fixed_count_gap"]))
    for metric, expected in [
        ("auc_swap", grid.full_gap),
        ("fixed_count", grid.fixed_total_gap(R / F)),
    ]:
        (span,) = [x for x in rows("resampling") if match(x) and x["metric"] == metric]
        near(float(span["estimate"]), expected)
    (alloc,) = [x for x in rows("allocations") if match(x)]
    near(float(alloc["expectation"]), float(p["fixed_count_gap"]))
    near(sum(float(alloc[x]) for x in ("zero", "positive", "negative")), 1)
    (sensitivity,) = [
        x for x in rows("sensitivity") if match(x) and x["subset"] == "full"
    ]
    near(float(sensitivity["gap"]), grid.full_gap)
    near((int(full["gains"]) - int(full["losses"])) / (F * R), a - b)
    curve = list(filter(match, rows("ratios")))
    if not {0.25, 0.5, 0.75, 1.0}.issubset({float(row["ratio"]) for row in curve}):
        raise ValueError("Missing target ratios")
    for row in curve:
        r = float(row["ratio"])
        near(grid.fixed_total_gap(r), float(row["gap"]))
    print(
        "Cohort",
        k,
        m,
        f"full gap {100 * (a - b):+.2f} points, fixed gap {100 * (e1 - e2):+.2f} points",
    )
for r in rows("operating_points"):
    near(
        float(r["alarms_crf32"]) - float(r["alarms_crf23"]),
        float(r["new_alarms"]) - float(r["cleared"]),
    )
    if int(r["n_fake"]):
        near(
            float(r["hits_crf32"]) - float(r["hits_crf23"]),
            float(r["new_hits"]) - float(r["lost_hits"]),
        )
print("Aggregate checks passed.")
