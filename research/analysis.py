"""Recompute the paired comparisons from a private V11 export. This script never runs inference.
Usage: python analysis.py /path/to/dg_v11_results_...zip
All outputs are aggregates. Clips with label 1 are fakes. The class ratio
and random allocation experiments are exploratory additions to V11.
"""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, help="Private V11 results ZIP")
parser.add_argument(
    "--output",
    type=Path,
    default=Path(__file__).resolve().parent / "build" / "tables",
    help="Aggregate CSV destination. Defaults to build/tables.",
)
args = parser.parse_args()
if not args.archive.is_file():
    parser.error("Please supply the V11 results ZIP")
if not __debug__:
    parser.error("Use standard Python mode so that integrity assertions run")
out = args.output
out.mkdir(exist_ok=True, parents=True)
z = zipfile.ZipFile(args.archive)
assert z.testzip() is None


def read(name):
    return pd.read_csv(
        io.BytesIO(z.read(name + ".csv")),
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
    )


p = {
    11: json.loads(z.read("protocol.json")),
    9: {"methods": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]},
}
assert p[11]["version"] == "11.0"
d = read("scores")
levels = ["original", "crf23", "crf32"]
models = ["Xception", "GenD"]
names = {8: "Celeb-DF v2", 9: "FF++ subset", 10: "FF++ genuine"}
assert d.video.is_unique and len(d) == 802 and d.label.isin([0, 1]).all()
assert d.groupby("cohort").size().to_dict() == {8: 518, 9: 180, 10: 104}
assert d.groupby("cohort").label.sum().to_dict() == {8: 340, 9: 144, 10: 0}
assert set(d[d.cohort == 9].pair).isdisjoint(set(d[d.cohort == 10].pair))
assert (
    d[levels + ["GenD_" + x for x in levels]]
    .apply(lambda x: x.between(0, 1))
    .all()
    .all()
)


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0, equal_nan=True)


def get(k, model):
    s = d.loc[d.cohort == k].copy()
    if model == "GenD":
        s[levels] = s[["GenD_" + x for x in levels]].values
    return s


def matrix(s, g, f):
    r = s.loc[s.label == 0, g].to_numpy()
    q = s.loc[s.label == 1, f].to_numpy()
    diff = q[:, None] - r
    W = (diff > 0).astype(float) + 0.5 * (diff == 0)
    equal(W.mean(), roc_auc_score(s.label, np.where(s.label == 1, s[f], s[g])))
    return W


def swap(s):
    return matrix(s, "crf32", "crf23") - matrix(s, "crf23", "crf32")


def compare(tbl, prior, key):
    a = tbl.set_index(key).sort_index()
    b = read(prior).set_index(key).sort_index()
    assert a.index.equals(b.index) and b.index.is_unique
    equal(a[b.columns].values, b.values)


grids = []
ranking = []
for k in [8, 9]:
    for model in models:
        s = get(k, model)
        for g in levels:
            for f in levels:
                grids.append(
                    {
                        "cohort": k,
                        "model": model,
                        "genuine": g,
                        "fake": f,
                        "auc": matrix(s, g, f).mean(),
                    }
                )
        subsets = {"all": s}
        if k == 9:
            subsets.update(
                {
                    m: s[s.video.str.startswith(m + "/") | s.label.eq(0)]
                    for m in p[9]["methods"]
                }
            )
        for key, t in subsets.items():
            a = matrix(t, "crf32", "crf23")
            b = matrix(t, "crf23", "crf32")
            same = (
                (
                    t.loc[t.label == 1, "pair"].to_numpy()[:, None]
                    == t.loc[t.label == 0, "pair"].to_numpy()
                )
                if k == 9
                else None
            )
            ranking.append(
                {
                    "cohort": k,
                    "model": model,
                    "subset": key,
                    "n": len(t),
                    "original": matrix(t, "original", "original").mean(),
                    "g32_f23": a.mean(),
                    "g23_f32": b.mean(),
                    "signed_swap": (a - b).mean(),
                    "order_change": (a != b).mean(),
                    "ties_either": ((a == 0.5) | (b == 0.5)).sum(),
                    "gains": (a > b).sum(),
                    "losses": (a < b).sum(),
                    "comparisons": a.size,
                    "within_group_net": (a - b)[same].sum() if k == 9 else np.nan,
                }
            )
grids, ranking = pd.DataFrame(grids), pd.DataFrame(ranking)
compare(grids, "auc_grid", ["cohort", "model", "genuine", "fake"])
compare(ranking, "rankings", ["cohort", "model", "subset"])
print("Reproduced 36 AUC values and all 12 ranking rows.")
print(
    ranking[
        [
            "cohort",
            "model",
            "subset",
            "g32_f23",
            "g23_f32",
            "signed_swap",
            "gains",
            "losses",
            "order_change",
        ]
    ]
    .round(5)
    .to_string(index=False)
)


def movement(s):
    return s.crf32.ge(0.5).astype(int) - s.crf23.ge(0.5).astype(int)


ops = []
for k in names:
    for model in models:
        s = get(k, model)
        r = s[s.label == 0]
        f = s[s.label == 1]
        delta = movement(r)
        row = {
            "cohort": k,
            "model": model,
            "threshold": 0.50,
            "n_real": len(r),
            "n_fake": len(f),
            "new_alarms": (delta == 1).sum(),
            "cleared": (delta == -1).sum(),
            "delta_fpr": delta.mean(),
            "changed": (delta != 0).mean(),
            "mean_genuine_shift": (r.crf32 - r.crf23).mean(),
            "lost_hits": (movement(f) == -1).sum(),
            "new_hits": (movement(f) == 1).sum(),
            "mean_fake_shift": (f.crf32 - f.crf23).mean(),
        }
        for key in levels:
            a, b = r[key].ge(0.5), f[key].ge(0.5)
            row["alarms_" + key] = a.sum()
            row["hits_" + key] = b.sum() if len(f) else np.nan
            row["original_fpr" if key == "original" else "fpr" + key[-2:]] = a.mean()
            row["original_recall" if key == "original" else "recall" + key[-2:]] = (
                b.mean()
            )
        ops.append(row)
ops = pd.DataFrame(ops)
compare(ops, "operating_points", ["cohort", "model"])
print("All six operating-point rows reproduced. No recall is defined on cohort 10.")
print(
    ops[
        [
            "cohort",
            "model",
            "n_real",
            "alarms_crf23",
            "alarms_crf32",
            "new_alarms",
            "cleared",
            "n_fake",
            "hits_crf23",
            "hits_crf32",
            "lost_hits",
            "new_hits",
        ]
    ].to_string(index=False)
)


# The new assignment policy fixes half of the sample at CRF 32 in both arms.
# In A, all real clips are at 32. In B, none are. Other positions go to
# uniformly sampled fakes, without replacement. Marginals suffice for expected AUC.
def controlled(s):
    nr = int(s.label.eq(0).sum())
    nf = len(s) - nr
    half = len(s) // 2
    assert len(s) % 2 == 0 and nr <= half <= nf
    q = (half - nr) / nf
    A = matrix(s, "crf32", "crf23")
    B = matrix(s, "crf23", "crf32")
    L = matrix(s, "crf23", "crf23")
    H = matrix(s, "crf32", "crf32")
    first = (1 - q) * A + q * H
    second = q * L + (1 - q) * B
    equal(first - second, (1 - q) * (A - B) + q * (H - L))
    return (
        first,
        second,
        {
            "n_real": nr,
            "n_fake": nf,
            "at32": half,
            "real32_A": nr,
            "fake32_A": half - nr,
            "real32_B": 0,
            "fake32_B": half,
            "q": q,
            "expected_A": first.mean(),
            "expected_B": second.mean(),
            "fixed_count_gap": (first - second).mean(),
            "matched_23": L.mean(),
            "matched_32": H.mean(),
            "genuine_only_vs_23": (A - L).mean(),
            "fake_only_vs_23": (B - L).mean(),
        },
    )


policy = []
for k in (8, 9):
    for m in models:
        a, b, row = controlled(get(k, m))
        policy.append(dict(cohort=k, model=m, **row))
policy = pd.DataFrame(policy)
print(
    policy[
        [
            "cohort",
            "model",
            "at32",
            "expected_A",
            "expected_B",
            "fixed_count_gap",
            "genuine_only_vs_23",
            "fake_only_vs_23",
        ]
    ]
    .round(5)
    .to_string(index=False)
)
# Additional diagnostics are post hoc and do not change the main samples.
checks = []
for k in (8, 9):
    for m in models:
        s = get(k, m)
        choices = {
            "full": s,
            "matching_pixel_summaries": s[s.max_pixel_summary_error <= 1e-10],
            "no_fallback": s[s.fallback == 0],
        }
        if k == 8:
            choices.update(
                no_YouTube=s[~s.video.str.startswith("YouTube-real/")],
                fixed_frames=s[s.short == 0],
            )
        else:
            choices.update(
                no_NeuralTextures=s[~s.video.str.startswith("NeuralTextures/")]
            )
        for label, sub in choices.items():
            checks.append(
                {
                    "cohort": k,
                    "model": m,
                    "subset": label,
                    "n": len(sub),
                    "gap": swap(sub).mean(),
                }
            )
checks = pd.DataFrame(checks)
print(
    checks.pivot(index=["cohort", "subset", "n"], columns="model", values="gap")
    .round(5)
    .to_string()
)


# Exact check using a cyclic design. Each fake appears at CRF 32 exactly K times
# in F allocations of K slots. Each arm uses exactly N/2 strongly encoded clips.
# AUC is linear in each fake's rank when the genuine scores are fixed.
def rotation_average(real, fake23, fake32, K):
    real = np.sort(real)

    def rank(x):
        return (
            np.searchsorted(real, x, side="left")
            + np.searchsorted(real, x, side="right")
        ) / (2 * len(real))

    n = len(fake23)
    use32 = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n < K
    assert (use32.sum(1) == K).all() and (use32.sum(0) == K).all()
    return np.where(use32, rank(fake32), rank(fake23)).mean()


for r in policy.itertuples():
    s = get(r.cohort, r.model)
    reals = s[s.label == 0]
    fakes = s[s.label == 1]
    arg = (fakes.crf23.to_numpy(), fakes.crf32.to_numpy())
    equal(rotation_average(reals.crf32, *arg, r.fake32_A), r.expected_A)
    equal(rotation_average(reals.crf23, *arg, r.fake32_B), r.expected_B)
print("A second calculation using balanced rotations verified all eight expected AUCs.")


def class_weights(k):
    s = get(k, "Xception")
    rng = np.random.default_rng(2026)
    if k == 8:
        tok = [re.findall("id[0-9]+", v) for v in s.video]
        ids = sorted({i for row in tok for i in row})
        fi = np.array(
            [[ids.index(t) for t in row] for row, y in zip(tok, s.label) if y]
        )
        ri = np.array(
            [ids.index(row[0]) if row else -1 for row, y in zip(tok, s.label) if not y]
        )
        assert len(ids) == 56 and fi.shape == (340, 2) and (ri == -1).sum() == 70
        for _ in range(20):
            w = rng.multinomial(56, np.ones(56) / 56, size=500)
            rw = w[:, ri].copy()
            rw[:, ri < 0] = rng.multinomial(70, np.ones(70) / 70, size=500)
            fw = w[:, fi[:, 0]] * w[:, fi[:, 1]]
            yield fw / fw.sum(1, keepdims=True), rw / rw.sum(1, keepdims=True)
    else:
        ids = sorted(s.pair.unique())
        assert k == 9 and len(ids) == 18
        counts = rng.multinomial(18, np.ones(18) / 18, size=10000)
        W = counts[:, [ids.index(x) for x in s.pair]]
        fw = W[:, s.label == 1]
        rw = W[:, s.label == 0]
        yield fw / fw.sum(1, keepdims=True), rw / rw.sum(1, keepdims=True)


samples = []


def intervals(k, metric, stats, boot):
    assert boot.shape == (10000, 2)
    for name, w in zip(models + ["Xception minus GenD"], [[1, 0], [0, 1], [1, -1]]):
        lo, hi = np.quantile(boot @ w, [0.025, 0.975])
        samples.append(
            {
                "cohort": k,
                "metric": metric,
                "model": name,
                "estimate": np.asarray(stats) @ w,
                "p025": lo,
                "p975": hi,
            }
        )


with threadpool_limits(limits=1):
    for k in [8, 9]:
        contrasts = {metric: [] for metric in ["auc_swap", "fixed_count"]}
        for model in models:
            s = get(k, model)
            a, b, _ = controlled(s)
            contrasts["auc_swap"].append(swap(s))
            contrasts["fixed_count"].append(a - b)
        draws = list(class_weights(k))
        for metric, Ds in contrasts.items():
            # Weight the between-class comparisons directly. Keep assignment fractions fixed.
            boot = np.concatenate(
                [
                    np.column_stack(
                        [np.einsum("ij,ij->i", fw @ matrix_, rw) for matrix_ in Ds]
                    )
                    for fw, rw in draws
                ],
                axis=0,
            )
            intervals(k, metric, [matrix_.mean() for matrix_ in Ds], boot)
    indices = np.random.default_rng(2026).integers(0, 52, (10000, 52))
    for what in ["delta_fpr", "score_shift"]:
        vectors = []
        for model in models:
            s = get(10, model)
            val = movement(s) if what == "delta_fpr" else s.crf32 - s.crf23
            vectors.append(val.groupby(s.pair).mean().sort_index().values)
        vals = np.column_stack(vectors)
        assert vals.shape == (52, 2)
        intervals(10, what, vals.mean(0), vals[indices].mean(1))
interval = pd.DataFrame(samples)
compare(
    interval[interval.metric != "fixed_count"],
    "resampling",
    ["cohort", "metric", "model"],
)
print(
    "Verified the 12 resampling summaries and computed six exploratory fixed-total estimates."
)
print(interval.round(5).to_string(index=False))


# New exploratory analyses. For an even N=R+F and 0<R<=F the two
# allocations keep N/2 clips at CRF32, using the most and the fewest
# possible genuine clips at 32. The k-specific identity resampling above
# is repeated on contrasts at common target ratios R/F.
def allocation_summary(s, k, m, F, R, t):
    """Check the exact expectation, then vary the allocation at a fixed case mix."""

    # Independent check: one uniform permutation per draw. The first
    # (F-R)/2 fakes stay at 32, the next R switch, the last (F-R)/2
    # stay at 23. Genuine clips all change from 23 to 32 going B to A.
    # Condition on the observed case mix. Do not combine with ID resampling.
    def rank(g, f):
        x = np.sort(s.loc[s.label == 0, g].to_numpy())
        y = s.loc[s.label == 1, f].to_numpy()
        return np.searchsorted(x, y, "left") + np.searchsorted(x, y, "right")

    keep32 = rank("crf32", "crf32") - rank("crf23", "crf32")
    switch = rank("crf32", "crf23") - rank("crf23", "crf32")
    keep23 = rank("crf32", "crf23") - rank("crf23", "crf23")
    # Exact mean from balanced cyclic allocations followed by random allocations.
    a = (F - R) // 2

    def compute(P):
        return (
            keep32[P[:, :a]].sum(1)
            + switch[P[:, a : a + R]].sum(1)
            + keep23[P[:, a + R :]].sum(1)
        ) / (2 * R * F)

    equal(
        compute((np.arange(F)[:, None] + np.arange(F)[None, :]) % F).mean(),
        t.fixed_count_gap,
    )
    rng = np.random.default_rng(417)
    sims = np.concatenate(
        [
            compute(rng.permuted(np.tile(np.arange(F), (500, 1)), axis=1))
            for _ in range(20)
        ]
    )
    assert abs(sims.mean() - t.fixed_count_gap) < 5 * sims.std() / np.sqrt(len(sims))
    # Validate one actual allocation directly with roc_auc_score.
    P = rng.permutation(F)
    f = s[s.label == 1]
    r = s[s.label == 0]
    y = np.r_[np.zeros(R), np.ones(F)]

    def actual(mode, n):
        v = f.crf23.to_numpy(copy=True)
        v[P[:n]] = f.crf32.to_numpy()[P[:n]]
        assert (mode == "crf32") * R + n == (R + F) // 2
        return roc_auc_score(y, np.r_[r[mode], v])

    equal(actual("crf32", a) - actual("crf23", a + R), compute(P[None, :])[0])
    lo, hi = np.quantile(sims, [0.025, 0.975])
    return {
        "cohort": k,
        "model": m,
        "expectation": t.fixed_count_gap,
        "average": sims.mean(),
        "p025": lo,
        "p975": hi,
        "positive": (sims > 0).mean(),
        "zero": (sims == 0).mean(),
        "negative": (sims < 0).mean(),
    }


curve = []
individual = []
with threadpool_limits(limits=1):
    for k in [8, 9]:
        draws = list(class_weights(k))
        contrasts = []
        for m in models:
            s = get(k, m)
            diff = swap(s)
            cost = matrix(s, "crf23", "crf23") - matrix(s, "crf32", "crf32")
            contrasts.extend([diff, cost])

        def weighted(M, draws):
            return np.concatenate(
                [np.einsum("ij,ij->i", fw @ M, rw) for fw, rw in draws]
            )

        W = np.stack([weighted(M, draws) for M in contrasts], axis=1)
        for i, m in enumerate(models):
            s = get(k, m)
            F, R = contrasts[i * 2].shape
            t = policy[(policy.cohort == k) & (policy.model == m)].iloc[0]
            delta, cost = [M.mean() for M in contrasts[i * 2 : i * 2 + 2]]
            ratios = np.unique(np.r_[np.arange(25, 101) / 100, R / F])
            for ratio in ratios:
                w = (1 + ratio) / 2
                est = w * delta - (1 - w) * cost
                boot = w * W[:, 2 * i] - (1 - w) * W[:, 2 * i + 1]
                lo, hi = np.quantile(boot, [0.025, 0.975])
                curve.append(
                    {
                        "cohort": k,
                        "model": m,
                        "ratio": ratio,
                        "gap": est,
                        "low": lo,
                        "high": hi,
                    }
                )
                if ratio == R / F:
                    equal(est, t.fixed_count_gap)
                    res = interval[
                        (interval.cohort == k)
                        & (interval.metric == "fixed_count")
                        & (interval.model == m)
                    ].iloc[0]
                    equal([lo, hi], [res.p025, res.p975])
                if ratio == 1:
                    equal(est, delta)

            individual.append(allocation_summary(s, k, m, F, R, t))
curve = pd.DataFrame(curve)
individual = pd.DataFrame(individual)
print("Ratio sensitivity. Values on the 0-1 AUC scale.")
print(curve[curve.ratio.isin([0.25, 0.50, 0.75, 1])].round(6).to_string(index=False))
print("Assignment variability at the observed ratio with the same clips.")
print(individual.round(6).to_string(index=False))
ops.loc[ops.n_fake == 0, ["lost_hits", "new_hits"]] = np.nan
for name, df in [
    ("auc_grid", grids),
    ("rankings", ranking),
    ("operating_points", ops),
    ("sensitivity", checks),
    ("fixed_count", policy),
    ("resampling", interval),
    ("ratios", curve),
    ("allocations", individual),
]:
    df.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")

z.close()
print("Wrote eight aggregate tables to", out)
