"""
stat_functions.py  [NEW]
========================
Effect-size and confidence-interval helpers used by the analysis notebooks to
report the statistics quoted in the manuscript.

Functions
---------
  cohens_d_paired — Cohen's d for paired samples (mean difference / SD of the
                     differences).
  cohens_d_ind    — Cohen's d for two independent samples (pooled SD).
  cohens_d_1samp  — Cohen's d for one sample against a reference value mu0.
  ci_paired       — two-sided (1 - alpha) t CI for the mean paired difference.
  ci_ind          — two-sided (1 - alpha) t CI for the difference between two
                     independent means.
  ci_1samp        — two-sided (1 - alpha) t CI for a single-sample mean.

Writing to statistics_summary.csv:
  ttest_rows      — run a family of paired / one-sample / independent t-tests
                     (BH across the family) and format summary rows.
  mk_row          — format a Mann–Kendall (pymannkendall) result.
  anova_rows      — format a two-way anova_lm table (eta², partial eta² + CI).
  partial_eta_sq_ci — noncentral-F CI for partial eta².
  write_stats     — replace a panel's rows in statistics_summary.csv.

All functions in this file are new (written for this project).
"""

import numpy as np
from scipy import stats

def cohens_d_paired(x, y):
    diff = np.array(x) - np.array(y)
    return np.mean(diff) / np.std(diff, ddof=1)

def cohens_d_ind(x, y):
    x, y = np.array(x), np.array(y)
    n1, n2 = len(x), len(y)
    pooled_std = np.sqrt(((n1-1)*np.var(x, ddof=1) + (n2-1)*np.var(y, ddof=1)) / (n1+n2-2))
    return (np.mean(x) - np.mean(y)) / pooled_std

def cohens_d_1samp(x, mu0):
    x = np.array(x)
    return (np.mean(x) - mu0) / np.std(x, ddof=1)

def ci_paired(x, y, alpha=0.05):
    diff = np.array(x) - np.array(y)
    n = len(diff)
    se = stats.sem(diff)
    t_crit = stats.t.ppf(1 - alpha/2, df=n-1)
    return np.mean(diff) - t_crit*se, np.mean(diff) + t_crit*se

def ci_ind(x, y, alpha=0.05):
    x, y = np.array(x), np.array(y)
    se = np.sqrt(stats.sem(x)**2 + stats.sem(y)**2)
    t_crit = stats.t.ppf(1 - alpha/2, df=len(x)+len(y)-2)
    return (np.mean(x)-np.mean(y)) - t_crit*se, (np.mean(x)-np.mean(y)) + t_crit*se

def ci_1samp(x, alpha=0.05):
    x = np.array(x)
    n = len(x)
    se = stats.sem(x)
    t_crit = stats.t.ppf(1 - alpha/2, df=n-1)
    return np.mean(x) - t_crit*se, np.mean(x) + t_crit*se

# =============================================================================
# Writing results to statistics_summary.csv
# -----------------------------------------------------------------------------
# Each figure-notebook cell that runs a statistical test calls `write_stats`
# with one row per test. Rows are keyed by "Figure / panel": re-running a cell
# replaces that panel's rows in place, so the CSV always holds the latest run.
# Column names of statistics_summary.csv.
# =============================================================================

import os
import csv

SUMMARY_COLUMNS = [
    "Figure / panel", "Test and comparison", "Independent unit", "N", "df",
    "Effect size (definition = value)", "Unadjusted P", "Adjusted P",
    "95% CI of estimated effect",
]

# Same convention as the other modules: base_path is the parent of the cwd (code/).
_base_path = os.path.sep.join(os.path.abspath("__file__").split(os.path.sep)[:-2])
SUMMARY_CSV = os.path.join(_base_path, "statistics_summary.csv")

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _minus(s):
    return s.replace("-", "−")


def fmt_num(x, sig=4, sci_below=1e-3):
    """Number as in the summary table: 4 significant digits, a×10⁻ⁿ when tiny."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    x = float(x)
    if not np.isfinite(x):
        return "∞" if x > 0 else "−∞"
    if x != 0 and abs(x) < sci_below:
        mant, exp = f"{x:.{sig-1}e}".split("e")
        mant = mant.rstrip("0").rstrip(".") if "." in mant else mant
        return _minus(f"{mant}×10" + str(int(exp)).translate(_SUP))
    return _minus(f"{x:.{sig}g}")


def fmt_fixed(x, dec):
    """Fixed decimals with a Unicode minus; dec='sci' gives 3 significant digits."""
    if dec == "sci":
        return fmt_num(x, sig=3)
    return _minus(f"{x:.{dec}f}")


def fmt_ci(lo, hi, label, dec=4):
    return f"{label}: [{fmt_fixed(lo, dec)}, {fmt_fixed(hi, dec)}]"


def bh_adjust(pvals):
    """Benjamini–Hochberg adjusted p-values (same as multipletests 'fdr_bh')."""
    pvals = np.asarray(pvals, dtype=float)
    out = np.full_like(pvals, np.nan)
    ok = np.where(np.isfinite(pvals))[0]
    if len(ok):
        p = pvals[ok]; n = len(p); order = np.argsort(p)
        q = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
        adj = np.empty(n); adj[order] = np.minimum(q, 1.0)
        out[ok] = adj
    return out


def _adj_text(p_adj, k, first, mark="", p_sig=4):
    if k is None:
        return "not corrected"
    size = (f"{k} test" + ("s" if k > 1 else "")) if (first or k == 1) else f"{k}"
    return f"{fmt_num(p_adj, p_sig)}{(' ' + mark) if mark else ''} (BH, {size})"


def ttest_rows(panel, tests, kind="paired", unit="seed", correct=True, mark="",
               alternative="two-sided", mu0=0.0, d_dec=3, ci_dec=4, p_sig=4):
    """
    Run one family of t-tests and return summary rows.

    tests : list of dicts with keys
        test     : text for "Test and comparison"
        x, y     : samples (y only for kind='paired'/'ind')
        ci_label : text before the CI, e.g. "before − after"
        unit     : optional per-row override of `unit`
    kind  : 'paired' (x − y, d_z), '1samp' (x − mu0, d_1), 'ind' (x − y, d_s)
    correct : BH across the family (True) or None for "not corrected".
              Rows of a family get "(BH, k tests)" on the first row, "(BH, k)" after.
    mark  : marker appended to the adjusted P (e.g. '†' when the notebook's own
            printout applies no correction).
    """
    res = []
    for t in tests:
        x = np.asarray(t["x"], dtype=float)
        if kind == "paired":
            y = np.asarray(t["y"], dtype=float)
            m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]
            p = stats.ttest_rel(x, y, alternative=alternative)[1]
            d = cohens_d_paired(x, y); lo, hi = ci_paired(x, y)
            n_txt, df, sym = f"{len(x)} pairs", len(x) - 1, "d_z"
        elif kind == "1samp":
            x = x[~np.isnan(x)]
            p = stats.ttest_1samp(x, mu0, alternative=alternative)[1]
            d = cohens_d_1samp(x, mu0); lo, hi = ci_1samp(x); lo, hi = lo - mu0, hi - mu0
            n_txt, df, sym = f"{len(x)}", len(x) - 1, "d_1"
        elif kind == "ind":
            y = np.asarray(t["y"], dtype=float)
            x, y = x[~np.isnan(x)], y[~np.isnan(y)]
            p = stats.ttest_ind(x, y, alternative=alternative)[1]
            d = cohens_d_ind(x, y); lo, hi = ci_ind(x, y)
            n_txt, df, sym = f"{len(x)} vs. {len(y)}", len(x) + len(y) - 2, "d_s"
        else:
            raise ValueError(kind)
        if not np.isfinite(d):  # zero variance of the differences: t-test undefined
            p = np.nan
        res.append(dict(t, p=p, d=d, lo=lo, hi=hi, n_txt=n_txt, df=df, sym=sym))

    k = sum(np.isfinite(r["p"]) for r in res)
    p_adj = bh_adjust([r["p"] for r in res]) if correct else [None] * len(res)
    rows, first = [], True
    for r, pa in zip(res, p_adj):
        if np.isfinite(r["d"]):
            eff = f"{r['sym']} = {fmt_fixed(r['d'], d_dec)}"
            p_txt = fmt_num(r["p"], p_sig)
            adj = _adj_text(pa, k if correct else None, first, mark, p_sig)
            first = False
        else:
            eff = f"{r['sym']} = ∞ (zero variance; test degenerate)"
            p_txt, adj = "— (scipy returns t = ∞)", "—"
        rows.append({
            "Figure / panel": r.get("panel", panel),
            "Test and comparison": r["test"],
            "Independent unit": r.get("unit", unit),
            "N": r.get("n_txt_override", r["n_txt"]),
            "df": str(r["df"]),
            "Effect size (definition = value)": eff,
            "Unadjusted P": p_txt,
            "Adjusted P": adj,
            "95% CI of estimated effect": fmt_ci(r["lo"], r["hi"], r["ci_label"], ci_dec),
        })
    return rows


def mk_row(panel, test, unit, n_txt, mk_result, slope_unit=None, slope_dec=3, p=None,
           adj="not corrected (1 test)"):
    """Row for a pymannkendall.original_test result. `p` overrides the (underflow-prone) mk p."""
    p = mk_result.p if p is None else p
    eff = f"Kendall τ = {fmt_fixed(mk_result.Tau, 3)}, Z = {fmt_fixed(mk_result.z, 3)}"
    if slope_unit is not None:
        eff += f", Sen slope = {fmt_fixed(mk_result.slope, slope_dec)} {slope_unit}"
    return {"Figure / panel": panel, "Test and comparison": test, "Independent unit": unit,
            "N": n_txt, "df": "—", "Effect size (definition = value)": eff,
            "Unadjusted P": fmt_num(p), "Adjusted P": adj, "95% CI of estimated effect": "—"}


def partial_eta_sq_ci(F, df1, df2, alpha=0.05):
    """CI for partial eta² by noncentral-F inversion: eta²_p = λ / (λ + df1 + df2 + 1)."""
    from scipy.optimize import brentq
    from scipy.stats import ncf

    def lam_for(target):
        f = lambda lam: ncf.cdf(F, df1, df2, lam) - target
        if f(0) < 0:          # even λ = 0 puts F above this quantile
            return 0.0
        hi = max(10.0, F * df1 * 10)
        while f(hi) > 0:
            hi *= 2
        return brentq(f, 0, hi)

    lo, hi = lam_for(1 - alpha / 2), lam_for(alpha / 2)
    N = df1 + df2 + 1
    return lo / (lo + N), hi / (hi + N)


def anova_rows(panel, outcome, anova_table, n_txt="150 (10 × 15)", unit="seed × condition",
               terms=("C(speed)", "C(MI)", "C(speed):C(MI)"),
               names=("speed", "MI", "speed × MI")):
    """Rows for a two-way statsmodels anova_lm table that has an 'eta_sq' column."""
    df2 = anova_table.loc["Residual", "df"]
    rows = []
    for ii, (term, name) in enumerate(zip(terms, names)):
        r = anova_table.loc[term]
        F, df1 = r["F"], r["df"]
        eta_p = F * df1 / (F * df1 + df2)
        lo, hi = partial_eta_sq_ci(F, df1, df2)
        rows.append({
            "Figure / panel": panel,
            "Test and comparison": f"{outcome}: {name}" if ii == 0 else f"Same, {name}",
            "Independent unit": unit,
            "N": n_txt if ii == 0 else n_txt.split(" ")[0],
            "df": f"({df1:.0f}, {df2:.0f})",
            "Effect size (definition = value)": f"η² = {r['eta_sq']:.3f} (η²_p = {eta_p:.3f})",
            "Unadjusted P": fmt_num(r["PR(>F)"]),
            "Adjusted P": "not corrected",
            "95% CI of estimated effect": f"η²_p †: [{lo:.3f}, {hi:.3f}]",
        })
    return rows


def write_stats(rows, csv_path=None):
    """
    Upsert rows into statistics_summary.csv. All existing rows of each panel in
    `rows` are replaced by the new ones, at the position of that panel's first
    existing row (or appended at the end if the panel is new).
    """
    csv_path = csv_path or SUMMARY_CSV
    old = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
    for panel in dict.fromkeys(r["Figure / panel"] for r in rows):
        new = [r for r in rows if r["Figure / panel"] == panel]
        pos = next((i for i, r in enumerate(old) if r["Figure / panel"] == panel), len(old))
        old = [r for r in old if r["Figure / panel"] != panel]
        pos = min(pos, len(old))
        old[pos:pos] = new
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in SUMMARY_COLUMNS} for r in old)
    print(f"[statistics_summary.csv] wrote {len(rows)} row(s): "
          + ", ".join(dict.fromkeys(r['Figure / panel'] for r in rows)))
