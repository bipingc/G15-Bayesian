"""Data-collection helper for the BMCB project, Level 01 (ruler vs probe design).

Design: a precise "ruler" (variance 0.01) is compared with a noisy "probe"
(variance 64). The ruler slides along the axis; the 50% point (PSE) is where
the observer places the probe. Its dependence on the probe position gives the
prior (mu0, sigma0^2).

Subcommands
-----------
pilot     write the first CSV (probe at 0, ruler sweeps -10..10)
refine    fit the results so far, write the next CSV(s) around the predicted PSEs
fit       maximum-likelihood fit of (mu0, sigma0^2) + bootstrap CI + two-step check
simulate  fake observer applied to a CSV (testing only, never use on real data)
"""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

RULER_VAR, PROBE_VAR = 0.01, 64.0
COLS = ["Trial", "S1_val", "S1_var", "S2_val", "S2_var"]


# ----------------------------------------------------------------- model ---
def predict_p(mu0, s0, x1, v1, x2, v2):
    """P(c=1): candidate 1 judged further right. s0 is the prior variance."""
    w1 = s0 / (s0 + v1)
    w2 = s0 / (s0 + v2)
    mean = w1 * x1 - w2 * x2 + (w2 - w1) * mu0
    sd = np.sqrt(w1 ** 2 * v1 + w2 ** 2 * v2)
    return norm.cdf(mean / sd)


def predicted_pse(mu0, s0, x_probe):
    """Ruler position where P=0.5, and the psychometric sd in ruler units."""
    w1 = s0 / (s0 + RULER_VAR)
    w2 = s0 / (s0 + PROBE_VAR)
    r = w2 / w1
    pse = r * x_probe + (1 - r) * mu0
    sd = np.sqrt(w1 ** 2 * RULER_VAR + w2 ** 2 * PROBE_VAR) / w1
    return pse, sd


# ------------------------------------------------------------- CSV in/out ---
def make_rows(trials, rng):
    """trials: list of (ruler_x, probe_x, ruler_slot). Returns a shuffled frame."""
    rows = []
    for xr, xp, slot in trials:
        if slot == 1:
            rows.append((xr, RULER_VAR, xp, PROBE_VAR))
        else:
            rows.append((xp, PROBE_VAR, xr, RULER_VAR))
    df = pd.DataFrame(rows, columns=COLS[1:]).sample(frac=1, random_state=rng.integers(1 << 31))
    df = df.reset_index(drop=True)
    df.insert(0, "Trial", np.arange(1, len(df) + 1))
    return df


def write_chunks(df, out, chunk):
    """Write df to out (or out_partN.csv) in chunks of at most `chunk` rows."""
    paths = []
    n_parts = int(np.ceil(len(df) / chunk))
    for i in range(n_parts):
        part = df.iloc[i * chunk:(i + 1) * chunk].copy()
        part["Trial"] = np.arange(1, len(part) + 1)
        path = out if n_parts == 1 else f"{out.removesuffix('.csv')}_part{i + 1}.csv"
        part.to_csv(path, index=False)
        paths.append(path)
    print(f"{len(df)} trials -> {', '.join(paths)}")


def load_results(paths):
    """Read downloaded results; tolerant to column naming; returns tidy frame."""
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        low = {c.lower().strip(): c for c in d.columns}

        def col(prefix):
            for k, c in low.items():
                if k.startswith(prefix):
                    return c
            raise KeyError(f"no column starting with {prefix!r} in {p}: {list(d.columns)}")

        frames.append(pd.DataFrame({
            "x1": d[col("s1_val")], "v1": d[col("s1_var")],
            "x2": d[col("s2_val")], "v2": d[col("s2_var")],
            "c": d[col("decision")].astype(int)}))
    d = pd.concat(frames, ignore_index=True)
    ruler1 = np.isclose(d.v1, RULER_VAR) & np.isclose(d.v2, PROBE_VAR)
    ruler2 = np.isclose(d.v2, RULER_VAR) & np.isclose(d.v1, PROBE_VAR)
    d["ruler_slot"] = np.where(ruler1, 1, np.where(ruler2, 2, 0))
    d["xr"] = np.where(ruler1, d.x1, np.where(ruler2, d.x2, np.nan))
    d["xp"] = np.where(ruler1, d.x2, np.where(ruler2, d.x1, np.nan))
    d["y"] = np.where(ruler1, d.c, np.where(ruler2, 1 - d.c, -1))  # 1 = ruler judged further right
    return d


# ---------------------------------------------------------------- fitting ---
def _nll(theta, a):
    mu0, log_s0 = theta
    p = predict_p(mu0, np.exp(log_s0), a["x1"], a["v1"], a["x2"], a["v2"])
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.sum(a["c"] * np.log(p) + (1 - a["c"]) * np.log1p(-p))


def fit_ml(d, starts=None):
    a = {k: d[k].to_numpy(float) for k in ("x1", "v1", "x2", "v2", "c")}
    if starts is None:
        starts = [(m, np.log(s)) for m in (-3, 0, 3) for s in (0.5, 4, 30)]
    best = None
    for st in starts:
        r = minimize(_nll, st, args=(a,), method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-7, maxiter=2000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x[0], float(np.exp(best.x[1]))


def bootstrap(d, mu0, s0, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        b = d.iloc[rng.integers(0, len(d), len(d))]
        out.append(fit_ml(b, starts=[(mu0, np.log(s0))]))
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5], axis=0)


def fit_pse(g):
    """Probit fit for one probe position: P(ruler judged right) = Phi((xr - pse)/s)."""
    xr, y = g.xr.to_numpy(float), g.y.to_numpy(float)

    def nll(t):
        p = np.clip(norm.cdf((xr - t[0]) / np.exp(t[1])), 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))

    best = min((minimize(nll, [m, np.log(s)], method="Nelder-Mead") for m in (xr.min(), np.median(xr), xr.max())
                for s in (0.2, 1.0)), key=lambda r: r.fun)
    return best.x[0], float(np.exp(best.x[1]))


def two_step(d):
    """PSE per probe position, then regression PSE = r*x_probe + (1-r)*mu0."""
    rows = []
    for xp, g in d.groupby("xp"):
        if g.xr.nunique() >= 4:
            pse, s = fit_pse(g)
            rows.append((xp, pse, s, len(g)))
    t = pd.DataFrame(rows, columns=["probe_x", "PSE", "psych_sd", "n"])
    print("\nPSE per probe position (probit fit):")
    print(t.round(3).to_string(index=False))
    if len(t) >= 2:
        r, b = np.polyfit(t.probe_x, t.PSE, 1)
        mu0 = b / (1 - r)
        s0 = (PROBE_VAR * r - RULER_VAR) / (1 - r)  # exact, no w1~1 approximation
        print(f"two-step: slope r={r:.4f}  mu0={mu0:.3f}  sigma0^2={s0:.3f}")
    return t


# -------------------------------------------------------------- subcommands ---
def cmd_pilot(args):
    rng = np.random.default_rng(args.seed)
    grid = np.arange(-10, 10 + 1e-9, 0.5)
    trials = [(x, 0.0, slot) for x in grid for slot in (1, 2) for _ in range(args.reps // 2)]
    write_chunks(make_rows(trials, rng), args.out, args.chunk)


def cmd_refine(args):
    d = load_results(args.results)
    d = d[d.ruler_slot > 0]
    mu0, s0 = fit_ml(d)
    s0 = float(np.clip(s0, 0.05, 400))
    print(f"current estimate from {len(d)} trials: mu0={mu0:.3f}  sigma0^2={s0:.3f}")
    rng = np.random.default_rng(args.seed)
    trials = []
    for xp in args.probes:
        pse, sd = predicted_pse(mu0, s0, xp)
        half = 3 * sd + args.margin
        grid = np.linspace(pse - half, pse + half, args.npts).round(3)
        print(f"probe {xp:+.1f}: predicted PSE {pse:.2f}, ruler grid [{grid[0]:.2f}, {grid[-1]:.2f}]")
        trials += [(x, xp, slot) for x in grid for slot in (1, 2) for _ in range(args.reps // 2)]
    write_chunks(make_rows(trials, rng), args.out, args.chunk)


def cmd_fit(args):
    d = load_results(args.results)
    bad = (d.ruler_slot == 0).sum()
    if bad:
        print(f"warning: {bad} trials are not ruler/probe pairs and are ignored by the two-step table")
    mu0, s0 = fit_ml(d)
    print(f"{len(d)} trials | ML fit: mu0={mu0:.3f}  sigma0^2={s0:.3f}")
    if args.boot:
        lo, hi = bootstrap(d, mu0, s0, args.boot)
        print(f"95% bootstrap CI: mu0 [{lo[0]:.3f}, {hi[0]:.3f}]  sigma0^2 [{lo[1]:.3f}, {hi[1]:.3f}]")
    two_step(d[d.ruler_slot > 0])
    sym = d[d.ruler_slot > 0].groupby("ruler_slot").y.mean()
    print("\nmean P(ruler judged right) by ruler slot (should be close):", sym.round(3).to_dict())


def cmd_simulate(args):
    """Independent sample-level observer: draw statements, shrink, compare."""
    rng = np.random.default_rng(args.seed)
    d = pd.read_csv(args.csv)
    est = []
    for j in (1, 2):
        v = d[f"S{j}_var"].to_numpy(float)
        m = d[f"S{j}_val"].to_numpy(float) + np.sqrt(v) * rng.standard_normal(len(d))
        w = args.var0 / (args.var0 + v)
        est.append(w * m + (1 - w) * args.mu0)
    d["Decision (S1>S2)"] = (est[0] > est[1]).astype(int)
    d.to_csv(args.out, index=False)
    print(f"fake observer mu0={args.mu0}, sigma0^2={args.var0} -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pilot")
    p.add_argument("--out", default="pilot.csv")
    p.add_argument("--reps", type=int, default=10, help="repetitions per ruler position (half per slot)")
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(f=cmd_pilot)

    p = sub.add_parser("refine")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--probes", nargs="+", type=float, default=[-10, 0, 10])
    p.add_argument("--npts", type=int, default=17)
    p.add_argument("--reps", type=int, default=60, help="repetitions per grid point (half per slot)")
    p.add_argument("--margin", type=float, default=1.0, help="extra half-width added to the grid")
    p.add_argument("--out", default="phase.csv")
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2)
    p.set_defaults(f=cmd_refine)

    p = sub.add_parser("fit")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--boot", type=int, default=200)
    p.set_defaults(f=cmd_fit)

    p = sub.add_parser("simulate")
    p.add_argument("--csv", required=True)
    p.add_argument("--mu0", type=float, required=True)
    p.add_argument("--var0", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(f=cmd_simulate)

    args = ap.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
