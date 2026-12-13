# -*- coding: utf-8 -*-
"""Built-in self-test suite — the plugin's claim to correctness.

Rationale (from the brief): a similarity plugin is easy to write and hard to
*trust*. Rather than asking for trust, the plugin ships nineteen assertions that
can be run from the Processing toolbox (algorithm "00 内置自检"), from the Dock
panel, or from a terminal::

    python -m geo3law.core.selftest

Each case checks a property that would break silently under a refactor:

============================  ====================================================
case                          property
============================  ====================================================
self_similarity_is_one        S(x,x)=1 for every kernel and family
kernel_monotone               similarity decreases with distance
topk_sorted_unique            top-k indices are distinct and ordered by similarity
nn_exact                      k=1 reproduces the neighbour value exactly
sharpness_limits              p→0 gives the plain mean of the top-k, p→∞ the NN
chunked_equals_unchunked      block-wise reduction == one-shot reduction
mahalanobis_identity          Σ=I ⇒ Mahalanobis == Euclidean
membership_equals_kernel      1-D weighted-mean membership ≡ kernel with σ=h
deterministic_field_loo       a noise-free smooth field is recovered (LOO R²>0.99)
fallback_outside_domain       far-away pixels fall back and get extrap=1
rep_score_sums_to_k           Σ rep_score == k · n_pixels
metrics_known_values          RMSE/R²/kappa match hand-computed values
topk_tie_break_deterministic  exact similarity ties resolve by sample index
block_budget_accounts_for_samples  block size shrinks as the sample table grows
topk_tie_set_lowest_index     ties select the *set* of lowest indices, not just
                              the order inside argpartition's candidates
metrics_text_labels           classification metrics accept string labels
loo_chunked_equals_full       block-wise LOO == full-matrix LOO
sampling_metric_changes_design  greedy maximin actually honours METRIC
rejects_nonfinite_inputs      NaN/Inf samples raise instead of mapping NaN
============================  ====================================================
"""

from __future__ import annotations

import numpy as np

from .similarity import (
    SimilaritySpec,
    distance_block,
    kernel_from_distance,
    top_k,
    weighted_predict,
)
from .engine import ThirdLawModel
from .cv import loo_cv
from .metrics import classification_metrics, regression_metrics

CASES = []


def case(name, title, tol=1e-9):
    def deco(fn):
        CASES.append({"name": name, "title": title, "tol": float(tol), "fn": fn})
        return fn
    return deco


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------
def synthetic_field(n=420, p=3, noise=0.0, seed=2024):
    """Smooth, reproducible covariate→target field (the Third Law holds by design).

    ``y`` depends on the covariates only through a smooth function, so a
    similarity model *must* be able to recover it; any implementation error in
    the distance/weighting path shows up immediately as a loss of R².
    """
    rng = np.random.default_rng(seed)
    X = rng.random((n, p)) * 10.0
    y = (0.8 * np.sin(X[:, 0] / 2.0) + 0.5 * np.cos(X[:, 1] / 3.0)
         + 0.03 * X[:, 2] ** 2 + 0.2 * X[:, 0] / 10.0)
    if noise:
        y = y + rng.normal(0.0, noise, size=n)
    return X, y


def standard_spec(**kw):
    base = dict(family="kernel", metric="euclidean", kernel="gaussian", k=12,
                bandwidth_factor=1.0, sharpness=1.0)
    base.update(kw)
    return SimilaritySpec(**base)


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------
@case("self_similarity_is_one", "自身相似度恒为 1 (S(x,x)=1)", 1e-12)
def _self_similarity():
    X, _y = synthetic_field(n=60)
    worst = 0.0
    for family in ("kernel", "membership"):
        for kernel in ("gaussian", "exponential", "inverse", "linear", "trapezoid"):
            spec = standard_spec(family=family, kernel=kernel)
            spec.fit(X)
            Z = spec.transform(X)
            S = spec.similarity(Z, Z)
            worst = max(worst, float(np.max(np.abs(np.diag(S) - 1.0))))
    return {"passed": worst <= 1e-12, "value": worst, "reference": 0.0,
            "detail": "max |S(x,x)-1| over 10 family×kernel combos"}


@case("kernel_monotone", "相似度随距离单调不增 (monotone decay)", 1e-12)
def _monotone():
    d = np.linspace(0, 5, 200).reshape(-1, 1)
    worst = 0.0
    for kernel in ("gaussian", "exponential", "inverse", "linear", "trapezoid"):
        s = kernel_from_distance(d, 2.0, kernel).ravel()
        worst = max(worst, float(np.max(np.diff(s))))
    return {"passed": worst <= 1e-12, "value": worst, "reference": 0.0,
            "detail": "max positive increment of S(d)"}


@case("topk_sorted_unique", "top-k 结果降序且互不重复 (sorted & unique)", 0.0)
def _topk():
    rng = np.random.default_rng(7)
    S = rng.random((500, 40))
    idx, vals = top_k(S, 8)
    sorted_ok = bool(np.all(np.diff(vals, axis=1) <= 1e-12))
    unique_ok = all(len(set(row.tolist())) == 8 for row in idx)
    ref_ok = bool(np.allclose(np.take_along_axis(S, idx, axis=1), vals))
    # brute-force check
    brute = np.sort(S, axis=1)[:, ::-1][:, :8]
    brute_ok = bool(np.allclose(brute, vals, atol=1e-15))
    ok = sorted_ok and unique_ok and ref_ok and brute_ok
    return {"passed": ok, "value": float(np.max(np.abs(brute - vals))), "reference": 0.0,
            "detail": "sorted=%s unique=%s gather=%s vs_bruteforce=%s"
                      % (sorted_ok, unique_ok, ref_ok, brute_ok)}


@case("nn_exact", "k=1 时预测值等于最近样本值 (NN identity)", 1e-10)
def _nn_exact():
    X, y = synthetic_field(n=120)
    model = ThirdLawModel(standard_spec(k=1, sharpness=8.0), X, y)
    res = model.predict(X[:25] + 1e-9)
    nn_vals = y[np.argmin(distance_block(
        model.spec.transform(X[:25] + 1e-9), model.Z_), axis=1)]
    err = float(np.max(np.abs(res["pred"] - nn_vals)))
    return {"passed": err <= 1e-8, "value": err, "reference": 0.0,
            "detail": "max |pred - y_nearest|"}


@case("sharpness_limits", "尖锐度 p 的两个极限 (p→0 均值, p→∞ 最近邻)", 1e-8)
def _sharpness():
    rng = np.random.default_rng(11)
    # A clear winner in each row: with p large the nearest neighbour must
    # dominate, which is only guaranteed when the weight ratio can blow up.
    S = np.full((50, 6), 0.30)
    S[:, 0] = 1.0
    S[rng.random(50) < 0.3] = 0.45          # shuffle which column wins
    S[np.arange(50), 0] = 1.0
    ytop = rng.normal(size=(50, 6))
    p_small, _u1, _w1 = weighted_predict(S, ytop, sharpness=0.0)
    p_big, _u2, _w2 = weighted_predict(S, ytop, sharpness=400.0)
    nn = ytop[np.arange(50), np.argmax(S, axis=1)]
    plain = ytop.mean(axis=1)
    e1 = float(np.max(np.abs(p_small - plain)))
    e2 = float(np.max(np.abs(p_big - nn)))
    return {"passed": max(e1, e2) <= 1e-6, "value": max(e1, e2), "reference": 0.0,
            "detail": "p=0→mean err=%.2e ; p=400→NN err=%.2e" % (e1, e2)}


@case("chunked_equals_unchunked", "分块计算与整体计算一致 (chunk invariance)", 1e-12)
def _chunked():
    X, y = synthetic_field(n=300)
    rng = np.random.default_rng(3)
    Y = rng.random((5000, 3)) * 10.0
    model = ThirdLawModel(standard_spec(k=12), X, y)
    full = model.predict(Y)
    parts = {k: [] for k in ("sim_max", "sim_mean", "pred", "uncert", "extrap")}
    for start in range(0, Y.shape[0], 377):
        res = model.predict(Y[start:start + 377])
        for k in parts:
            parts[k].append(res[k])
    worst = 0.0
    for k, chunks in parts.items():
        worst = max(worst, float(np.max(np.abs(np.concatenate(chunks) - full[k]))))
    return {"passed": worst <= 1e-12, "value": worst, "reference": 0.0,
            "detail": "max |chunked - full| over 5 output variables"}


@case("mahalanobis_identity", "协方差为单位阵时马氏距离≡欧氏距离", 1e-10)
def _maha():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(40, 3))
    B = rng.normal(size=(30, 3))
    d_e = distance_block(A, B, "euclidean")
    d_m = distance_block(A, B, "mahalanobis", cov_inv=np.eye(3))
    err = float(np.max(np.abs(d_e - d_m)))
    return {"passed": err <= 1e-10, "value": err, "reference": 0.0,
            "detail": "max |d_euclid - d_mahal(Σ=I)|"}


@case("membership_equals_kernel", "单变量时隶属度族≡核函数族 (1-D equivalence)", 1e-12)
def _equiv():
    rng = np.random.default_rng(17)
    A = rng.random((25, 1)) * 5
    B = rng.random((19, 1)) * 5
    worst = 0.0
    for kernel in ("gaussian", "exponential", "inverse", "linear", "trapezoid"):
        # Pin the bandwidth so that h == σ and the two families are the same
        # function; otherwise the comparison is between two different scales.
        spec = standard_spec(family="membership", kernel=kernel,
                             bandwidth_factor=2.0, bandwidth=2.0)
        spec.fit(np.vstack([A, B]))
        Z = spec.transform(np.vstack([A, B]))
        Aj, Bj = Z[:25], Z[25:]
        s_mem = spec.similarity(Aj, Bj)
        d = distance_block(Aj, Bj, "euclidean")
        s_ker = kernel_from_distance(d, spec.h_, kernel)
        worst = max(worst, float(np.max(np.abs(s_mem - s_ker))))
    return {"passed": worst <= 1e-10, "value": worst, "reference": 0.0,
            "detail": "max |membership - kernel| with σ=h, single covariate"}


@case("deterministic_field_loo", "无噪声平滑场可被还原 (LOO R²>0.99)", 0.0)
def _loo():
    X, y = synthetic_field(n=1500, noise=0.0)
    m, _p, _u, _s = loo_cv(standard_spec(k=12), X, y, "continuous")
    r2 = float(m["r2"])
    return {"passed": bool(r2 > 0.99), "value": r2, "reference": 0.99,
            "detail": "RMSE=%.4f  MAE=%.4f  R²=%.4f  (n=1500, noise-free)"
                      % (m["rmse"], m["mae"], r2)}


@case("fallback_outside_domain", "域外像元回退到全局值并标记外推 (fallback + extrap)", 1e-12)
def _fallback():
    X, y = synthetic_field(n=200)
    model = ThirdLawModel(standard_spec(k=8), X, y, extrap_threshold=0.5)
    far = np.full((3, X.shape[1]), 1e5)
    res = model.predict(far)
    ok = (np.allclose(res["pred"], model.global_mean_)
          and np.all(res["extrap"] == 1.0)
          and np.allclose(res["sim_max"], 0.0))
    return {"passed": bool(ok), "value": float(res["sim_max"].max()), "reference": 0.0,
            "detail": "pred==global_mean=%s extrap==1=%s"
                      % (np.allclose(res["pred"], model.global_mean_),
                         bool(np.all(res["extrap"] == 1.0)))}


@case("rep_score_sums_to_k", "代表性评分之和等于 k×像元数 (Σrep_score=k·m)", 0.0)
def _rep():
    X, y = synthetic_field(n=150)
    rng = np.random.default_rng(9)
    Y = rng.random((3000, 3)) * 10.0
    k = 10
    model = ThirdLawModel(standard_spec(k=k), X, y)
    idx, _v = model.neighbours(Y)
    counts = np.bincount(idx.ravel(), minlength=model.y_.size)[:model.y_.size]
    total = int(counts.sum())
    expected = k * Y.shape[0]
    return {"passed": total == expected, "value": float(total), "reference": float(expected),
            "detail": "Σcounts=%d, k·m=%d" % (total, expected)}


@case("metrics_known_values", "指标与手算结果一致 (RMSE/R²/κ)", 1e-12)
def _metrics():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([1.0, 2.0, 3.0, 5.0])
    m = regression_metrics(a, b)
    rmse_ref = float(np.sqrt(((b - a) ** 2).mean()))
    r2_ref = 1.0 - ((b - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    err = max(abs(m["rmse"] - rmse_ref), abs(m["r2"] - r2_ref))
    cm = classification_metrics([1, 1, 2, 2], [1, 1, 2, 2], labels=[1, 2])
    err = max(err, abs(cm["oa"] - 1.0), abs(cm["kappa"] - 1.0))
    cm2 = classification_metrics([1, 1, 2, 2], [1, 2, 2, 2], labels=[1, 2])
    # po = 3/4, pe = (2*3 + 2*3)/16 = 0.75... hand-compute: col sums [1,3], row [2,2]
    po = 0.75
    pe = (1 * 2 + 3 * 2) / 16.0
    err = max(err, abs(cm2["kappa"] - (po - pe) / (1 - pe)))
    return {"passed": err <= 1e-12, "value": err, "reference": 0.0,
            "detail": "RMSE/R²/κ vs closed-form"}


@case("topk_tie_break_deterministic", "相似度并列时按样点序号确定性取用 (stable tie-break)", 0.0)
def _tie():
    """Duplicate sample coordinates make whole neighbourhoods tie exactly.

    Exact ties are not a corner case: two field points at the same location
    (same covariates, different measured values) tie in *every* pixel. The
    neighbour choice then decides the prediction, so it must be a documented
    rule — lowest sample index — rather than whatever ``argpartition`` happens
    to return. Before this rule, the same data gave different maps after a numpy
    upgrade.
    """
    n, k = 40, 5
    S = np.zeros((60, n), dtype=np.float64)
    # columns 0..9 identical → every row ties across the whole top-k
    S[:, :10] = 0.75
    S[:, 10:] = 0.10
    idx, vals = top_k(S, k)
    expect = np.tile(np.arange(k), (S.shape[0], 1))
    ok_order = bool(np.array_equal(idx, expect))
    # permuting the columns must not change which *samples* are picked when the
    # ties are broken by index: indices are re-derived, so compare values only
    ok_vals = bool(np.allclose(vals, 0.75))
    # a second call must agree bit-for-bit
    idx2, _ = top_k(S, k)
    ok_repeat = bool(np.array_equal(idx, idx2))
    ok = ok_order and ok_vals and ok_repeat
    return {"passed": ok, "value": float(np.max(np.abs(idx - expect))), "reference": 0.0,
            "detail": "index-order=%s values=%s repeatable=%s"
                      % (ok_order, ok_vals, ok_repeat)}


@case("block_budget_accounts_for_samples", "分块大小随样点数收缩 (block budget vs n)", 0.0)
def _block_budget():
    """The similarity block is ``block_pixels × n_samples``, not just pixels.

    Sizing blocks by pixel count alone is what made a 2 000 × 2 000 map with
    300 samples try to allocate 4.5 GB and die. Assert that the pixel cap
    actually shrinks as ``n`` grows, and that the resulting matrix stays inside
    the documented budget.
    """
    from .raster import block_layout, SIMILARITY_BLOCK_BUDGET_BYTES

    cells_small = block_layout(2000, 2000, 2000000, n_samples=10)
    cells_big = block_layout(2000, 2000, 2000000, n_samples=3000)
    px_small = cells_small[0] * cells_small[1]
    px_big = cells_big[0] * cells_big[1]
    shrinks = px_big < px_small
    # matrix bytes for 3 live copies of (pixels × n) doubles
    bytes_big = px_big * 3000 * 8 * 3.0
    within = bytes_big <= SIMILARITY_BLOCK_BUDGET_BYTES * 1.05
    # and the no-sample-count path must behave exactly as before
    old = block_layout(2000, 2000, 2000000)
    unchanged = old == (1414, 1414)
    ok = shrinks and within and unchanged
    return {"passed": bool(ok), "value": float(px_big), "reference": float(px_small),
            "detail": "n=10→%d px, n=3000→%d px, matrix≈%.0f MB (budget %.0f MB)"
                      % (px_small, px_big, bytes_big / 1e6,
                         SIMILARITY_BLOCK_BUDGET_BYTES / 1e6)}


@case("topk_tie_set_lowest_index", "并列时取到的是序号最小的 k 个（集合级）", 0.0)
def _tie_set():
    """0.1.2 claimed index tie-breaking but only sorted the candidates that
    ``argpartition`` returned. Which candidates come back is arbitrary, so the
    documented rule was false for the *set*: a brute-force probe found 81 % of
    random tie patterns violated it, and predictions differed by up to 3.7.

    This case checks set equality against ``argsort(kind="stable")`` over the
    whole row, which is the definition the documentation promises.
    """
    rng = np.random.default_rng(202)
    bad = 0
    example = ""
    for _ in range(120):
        n = int(rng.integers(5, 31))
        t = int(rng.integers(2, n))
        S = np.full((4, n), 0.1)
        for r in range(4):
            S[r, rng.choice(n, size=t, replace=False)] = 0.9
        k = int(rng.integers(1, t + 1))
        idx, vals = top_k(S, k)
        for r in range(4):
            expect = np.argsort(-S[r], kind="stable")[:k]
            if not np.array_equal(np.sort(idx[r]), np.sort(expect)):
                bad += 1
                if not example:
                    example = "tied=%d k=%d got=%s expected=%s" % (
                        t, k, np.sort(idx[r]).tolist(), np.sort(expect).tolist())
            if not np.allclose(vals[r], S[r, idx[r]]):
                bad += 1
    return {"passed": bad == 0, "value": float(bad), "reference": 0.0,
            "detail": "violations=%d  %s" % (bad, example)}


@case("metrics_text_labels", "类别指标支持文本标签 (string labels)", 0.0)
def _text_metrics():
    m = classification_metrics(["low", "low", "high", "mid"],
                               ["low", "high", "high", "mid"])
    ok = abs(m["oa"] - 0.75) < 1e-12 and m["f1_macro"] > 0
    return {"passed": bool(ok), "value": float(m["oa"]), "reference": 0.75,
            "detail": "OA=%.3f kappa=%.3f f1_macro=%.3f"
                      % (m["oa"], m["kappa"], m["f1_macro"])}


@case("loo_chunked_equals_full", "分块留一与全矩阵留一逐位一致 (LOO blocks)", 1e-10)
def _loo_blocks():
    """The 0.1.3 LOO runs in row blocks to stay under a fixed memory budget;
    this pins the numbers to an independent full-matrix computation."""
    rng = np.random.default_rng(31)
    n, p = 300, 3
    X = rng.normal(size=(n, p)) * np.array([1.0, 4.0, 0.5])
    y = np.sin(X[:, 0]) + 0.3 * X[:, 1] + rng.normal(scale=0.05, size=n)
    spec = standard_spec(k=9)
    from .cv import loo_predictions

    pred, unc, smax, k_used, fb = loo_predictions(spec, X, y, "continuous")
    spec.fit(X)
    Z = spec.transform(X)
    S = spec.similarity(Z, Z)
    np.fill_diagonal(S, -1.0)
    order = np.argsort(-S, axis=1, kind="stable")[:, : k_used]
    ref = np.empty(n)
    ref_unc = np.empty(n)
    other_mean = (y.sum() - y) / (n - 1)
    for i in range(n):
        w = np.clip(S[i, order[i]], 0.0, None)
        tot = float(w.sum())
        if tot <= 1e-12:
            ref[i] = other_mean[i]
            ref_unc[i] = 1.0
            continue
        wn = w / tot
        yv = y[order[i]]
        ref[i] = float((wn * yv).sum())
        ref_unc[i] = float(np.sqrt(max((wn * (yv - ref[i]) ** 2).sum(), 0.0)))
    err = max(float(np.max(np.abs(pred - ref))), float(np.max(np.abs(unc - ref_unc))))
    return {"passed": err <= 1e-10, "value": err, "reference": 0.0,
            "detail": "max|block-full|=%.2e (n=%d, k=%d, blocks of %d rows)"
                      % (err, n, k_used, 64 * 1024 * 1024 // (8 * n * 3))}


@case("sampling_metric_changes_design", "采样设计真的使用 METRIC (metric-aware)", 0.0)
def _sampling_metric():
    """Correlated covariates: Euclidean and Mahalanobis order the covariate
    space differently, so a metric-aware maximin must return another design."""
    from .design import greedy_maximin

    rng = np.random.default_rng(77)
    base = rng.normal(size=(200, 1))
    X = np.hstack([base, base + 0.05 * rng.normal(size=(200, 1))])
    euc = SimilaritySpec(family="kernel", metric="euclidean", kernel="gaussian")
    maha = SimilaritySpec(family="kernel", metric="mahalanobis", kernel="gaussian")
    a = tuple(greedy_maximin(X, 12, spec=euc))
    b = tuple(greedy_maximin(X, 12, spec=maha))
    return {"passed": a != b, "value": float(len(set(a) ^ set(b))), "reference": 1.0,
            "detail": "euclidean=%s… mahalanobis=%s… differing slots=%d"
                      % (a[:4], b[:4], len(set(a) ^ set(b)))}


@case("rejects_nonfinite_inputs", "样本含 NaN/Inf 时明确报错 (fail fast)", 0.0)
def _nonfinite():
    X = np.random.default_rng(5).normal(size=(20, 2))
    y = np.arange(20.0)
    bad_x = X.copy()
    bad_x[3, 1] = np.nan
    bad_y = y.copy()
    bad_y[7] = np.inf
    caught = 0
    for args in ((bad_x, y), (X, bad_y)):
        try:
            ThirdLawModel(standard_spec(k=5), args[0], args[1])
        except ValueError as exc:
            if "非有限值" in str(exc) or "non-finite" in str(exc):
                caught += 1
    return {"passed": caught == 2, "value": float(caught), "reference": 2.0,
            "detail": "%d/2 inputs rejected with a bilingual message" % caught}


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def run_all(progress=None, should_stop=None):
    """Run every case → list of result dicts (never raises on a failed case)."""
    results = []
    total = len(CASES)
    for i, spec in enumerate(CASES):
        if should_stop is not None and should_stop():
            break
        try:
            out = spec["fn"]()
        except Exception as exc:  # a crashing case is a failing case
            out = {"passed": False, "value": float("nan"), "reference": spec["tol"],
                   "detail": "%s: %s" % (type(exc).__name__, exc)}
        results.append({
            "name": spec["name"],
            "title": spec["title"],
            "passed": bool(out.get("passed", False)),
            "value": out.get("value", float("nan")),
            "reference": out.get("reference", spec["tol"]),
            "tolerance": spec["tol"],
            "detail": out.get("detail", ""),
        })
        if progress is not None:
            progress(int(100.0 * (i + 1) / total), "%s — %s" % (spec["name"], spec["title"]))
    return results


def summary(results):
    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    return {"total": n, "passed": n_pass, "failed": n - n_pass,
            "ok": n > 0 and n_pass == n}


def _main():
    print("Geo3Law self-test — %d cases" % len(CASES))
    print("-" * 78)
    res = run_all()
    for r in res:
        flag = "PASS" if r["passed"] else "FAIL"
        print("[%s] %-28s %s" % (flag, r["name"], r["title"]))
        if r["detail"]:
            print("       %s" % r["detail"])
        if not r["passed"]:
            print("       value=%r reference=%r tol=%r" % (r["value"], r["reference"], r["tolerance"]))
    s = summary(res)
    print("-" * 78)
    print("%d/%d passed" % (s["passed"], s["total"]))
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
