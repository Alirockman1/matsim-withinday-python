#!/usr/bin/env python3
"""
Seed-robustness report for single-agent RL runs: one agent_tracking_<seed>.csv per seed and condition,
optionally the Q-table checkpoints (q_table_*.pkl) of every seed.

    python robustness_analysis_2.py \
        --root runs/ \
        --group   "without_prev_mode=without_prev_mode/**/agent_tracking_*.csv" \
        --qtables "without_prev_mode=without_prev_mode/**/Qtable/q_table_*.pkl" \
        --group   "with_dynamic_alpha=with_dynamic_alpha/**/agent_tracking_*.csv" \
        --qtables "with_dynamic_alpha=with_dynamic_alpha/**/Qtable/q_table_*.pkl" \
        --out report

Files written to --out
  fig1_seed_effect.png          per group: reward curves per seed, post-conv mode shares, post-conv mean reward per seed
  fig2_robustness_metrics.png   all groups side by side (4 plots): test reward box plot, test between-seed IQR,
                                optimal vs suboptimal convergence, convergence iteration box plot
  metrics.csv                   one row per run (including convergence start iteration, evaluation, and status)
"""
from pathlib import Path
import argparse, glob, hashlib, os, pickle, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
try:
    from scipy.stats import mannwhitneyu
except Exception:
    mannwhitneyu = None

rng = np.random.default_rng(0)
COL = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
GREEN, RED, GREY = "#2ca02c", "#d62728", "#bbbbbb"
STATUS_STYLE = {"optimal": dict(color=GREEN, marker="o"), "not_converged": dict(color="#ff7f0e", marker="^"), "suboptimal": dict(color=RED, marker="X")}
STATUS_LABEL = {"optimal": "Optimal", "not_converged": "Not Converged", "suboptimal": "Suboptimal"}

# Set global matplotlib parameters for research paper style (12pt labels/ticks/legends, 14pt titles)
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.titlesize": 14,
    "figure.titlesize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


# ------------------------------------------------------------------------------------------------ loading
def gl(pat):
    return sorted(glob.glob(pat, recursive=True))


def read(f):
    return pd.read_csv(f, dtype={"experienced_modes": str}).sort_values("iteration").reset_index(drop=True)


def load_groups(root, specs):
    G = {}
    if isinstance(root, list):
        root = root[0]
    root_path = Path(root)
    
    for sp in specs:
        name, pat = sp.split("=", 1)
        seen, runs = {}, {}
        for f in gl(str(root_path / pat)):
            h = hashlib.md5(open(f, "rb").read()).hexdigest()
            if h in seen:
                print(f"WARNING [{name}]: {os.path.basename(f)} is byte-identical to {seen[h]} -> dropped"); continue
            seen[h] = os.path.basename(f); d = read(f)
            if d.agent_id.nunique() > 1:
                print(f"WARNING [{name}]: {os.path.basename(f)} has multiple agents -> dropped"); continue
            s = int(d.seed.iloc[0])
            if s in runs:
                print(f"WARNING [{name}]: seed {s} appears twice -> dropped"); continue
            runs[s] = d
        G[name] = runs; print(f"{name}: {len(runs)} runs, seeds {sorted(runs)}")
    return G


def softmax_entropy(Q, tau):
    A = Q.shape[1]
    if A < 2:
        return np.zeros(len(Q))
    z = Q / tau; z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(1) / np.log(A)


def q_seed_stats_at_iteration(cks, target_iter, taus, tie_tol):
    target_ck = cks.get(target_iter)
    if not target_ck and cks:
        closest_iter = min(cks.keys(), key=lambda k: abs(k - target_iter))
        target_ck = cks[closest_iter]
    
    if not target_ck:
        return {}

    cfg = target_ck.get("config_arg", {}) or {}
    tie = tie_tol if tie_tol is not None else float(cfg.get("tieTolerance", 1.0))
    
    Q, N, W = [], [], []
    for agent, qs in target_ck["q_tables"].items():
        mem = (target_ck.get("memories") or {}).get(agent, {})
        for s, qa in qs.items():
            acts = sorted(qa); cnt = [mem.get(s, {}).get("action_counts", {}).get(x, 0) for x in acts]
            w_count = mem.get(s, {}).get("state_count", sum(cnt))
            Q.append([qa[x] for x in acts]); N.append(cnt); W.append(w_count)
            
    Q, N, W = np.array(Q, float), np.array(N, float), np.array(W, float)
    if W.sum() == 0:
        W = np.ones_like(W)
    w = W / W.sum()
    
    out = {}
    for t in taus:
        out[f"H_tau{t:g}"] = float((w * softmax_entropy(Q, t)).sum())
    return out


def load_q_checkpoints(specs, a):
    Q_checkpoints = {}
    for sp in specs:
        name, pat = sp.split("=", 1)
        by_seed = {}
        for f in gl(pat):
            try:
                d = pickle.load(open(f, "rb")); cfg = d.get("config_arg", {}) or {}
                seed = cfg.get("randomSeed"); m = re.search(r"seed_(\d+)", f)
                seed = int(seed) if seed is not None else (int(m.group(1)) if m else None)
                if seed is None: continue
                it = d.get("iteration", 0)
                by_seed.setdefault(seed, {})[it] = d
            except Exception as e:
                print(f"WARNING [{name}]: could not read {f}: {e}")
        Q_checkpoints[name] = by_seed
    return Q_checkpoints


# ------------------------------------------------------------------------------------------------ convergence & classification logic
def check_reward_convergence(train_df, a):
    rewards = train_df.total_day_reward.values
    window = getattr(a, 'conv_window', 30)
    tol = getattr(a, 'conv_tol', 5.0)
    
    if len(rewards) < window:
        return False, np.nan, np.nan

    rolling_series = pd.Series(rewards)
    rolling_median = rolling_series.rolling(window, min_periods=window).median()
    rolling_q75 = rolling_series.rolling(window, min_periods=window).quantile(0.75)
    rolling_q25 = rolling_series.rolling(window, min_periods=window).quantile(0.25)
    rolling_iqr = rolling_q75 - rolling_q25
    
    stable_mask = (rolling_iqr <= tol) & (rolling_median.diff().abs().rolling(10, min_periods=1).mean() < 0.5)
    stable_indices = np.where(stable_mask)[0]
    if len(stable_indices) > 0:
        conv_idx = stable_indices[0]
        conv_iter = train_df.iteration.iloc[conv_idx]
        return True, int(conv_iter), float(rolling_median.iloc[conv_idx])
    
    return False, np.nan, np.nan


def classify_status_and_gap(row, test_score, best, bound):
    gap = test_score - best
    if not row["converged"] or np.isnan(row["conv_it"]):
        return "not_converged", gap
    
    if abs(gap) <= bound:
        status = "optimal"
    else:
        status = "suboptimal"
    return status, gap


def get_post_conv_window_slice(train_df, converged, conv_it, n):
    if converged and not np.isnan(conv_it):
        after_conv = train_df[train_df.iteration >= conv_it]
        if len(after_conv) > 0:
            return after_conv.iloc[:n]
    return train_df.iloc[-n:]


def get_post_conv_full_slice(train_df, converged, conv_it, n):
    if converged and not np.isnan(conv_it):
        after_conv = train_df[train_df.iteration >= conv_it]
        if len(after_conv) > 0:
            return after_conv
    return train_df.iloc[-n:]


# ------------------------------------------------------------------------------------------------ metrics & evaluation
def metrics(G, Q_ckpts, a):
    allr = pd.concat([d for r in G.values() for d in r.values()])
    pm = allr.groupby("experienced_modes").total_day_reward.agg(["mean", "size"])
    pm = pm[pm["size"] >= a.min_plan_count]
    best_plan, best = pm["mean"].idxmax(), pm["mean"].max()
    sd_best = allr.loc[allr.experienced_modes == best_plan, "total_day_reward"].std()
    
    rows = []
    print("\n--- Convergence Start Iterations per Seed ---")
    for g, runs in G.items():
        for s, d in runs.items():
            n = len(d)
            cut = max(n - a.test_iters, 1)
            train_eval, test = d.iloc[:cut], d.iloc[cut:]
            
            converged, conv_it, conv_reward = check_reward_convergence(train_eval, a)
            print(f"Model: {g} | Seed {s} -> Converged: {converged} | Start Iteration: {conv_it}")
            
            post_train_slice = get_post_conv_full_slice(train_eval, converged, conv_it, a.post_window)
            post_conv_mean_score = float(post_train_slice.total_day_reward.mean())
            
            mode_means = post_train_slice.groupby("experienced_modes").total_day_reward.mean()
            post_conv_max_mode_score = float(mode_means.max()) if len(mode_means) > 0 else post_conv_mean_score

            seed_q_ckpts = Q_ckpts.get(g, {}).get(s, {})
            q_stats = {}
            if converged and not np.isnan(conv_it) and seed_q_ckpts:
                q_stats = q_seed_stats_at_iteration(seed_q_ckpts, conv_it, a.tau, a.tie_tol)
            elif seed_q_ckpts:
                last_ck_iter = max(seed_q_ckpts.keys())
                q_stats = q_seed_stats_at_iteration(seed_q_ckpts, last_ck_iter, a.tau, a.tie_tol)

            vc = test.experienced_modes.value_counts()
            tp = vc.index[0]
            test_reward = float(test.total_day_reward.mean())
            last = d.iloc[-100:]
            
            row = dict(
                group=g, seed=s, final=last.total_day_reward.mean(),
                post_conv_mean=post_conv_mean_score,
                post_conv_max_mode=post_conv_max_mode_score,
                converged=converged, conv_it=conv_it, conv_reward=conv_reward,
                test_reward=test_reward, best_ref=best, test_plan=tp,
                test_is_best=bool(tp == best_plan), n_iter=n
            )
            row.update(q_stats)
            if a.opt_bound >= a.subopt_bound:
                bound = a.opt_bound
            else:
                bound = a.subopt_bound
            status, gap = classify_status_and_gap(row, test_reward, best, bound)
            row["status"] = status
            row["gap"] = gap
            rows.append(row)
            
    return pd.DataFrame(rows), best, best_plan, pm, a.opt_bound, sd_best


def classify(M, tol, hcol, a):
    if hcol in M and M[hcol].notna().any():
        M["entropy_ok"] = ~(M[hcol] > a.entropy_max)
    else:
        M["entropy_ok"] = True
    return M


def boot_ci(x, f=np.mean, n=3000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (np.nan, np.nan)
    return tuple(np.percentile([f(rng.choice(x, len(x))) for _ in range(n)], [2.5, 97.5]))


def compare(M, base, hcol, out):
    mets = [c for c in ["final", "post_conv_mean", "test_reward", "gap", "conv_it", hcol] if c in M and M[c].notna().any()]
    iqr = lambda v: np.percentile(v, 75) - np.percentile(v, 25); rows = []; xb = M[M.group == base]
    for g in [g for g in dict.fromkeys(M.group) if g != base]:
        xg = M[M.group == g]
        for c in mets:
            a_, b_ = xb[c].dropna().values, xg[c].dropna().values
            if len(a_) < 2 or len(b_) < 2: continue
            p = mannwhitneyu(a_, b_, alternative="two-sided").pvalue if mannwhitneyu else np.nan
            rows.append({"group": g, "metric": c, f"{base} n": len(a_), f"{base} median": np.median(a_), f"{base} IQR": iqr(a_), "n": len(b_),
                         "median": np.median(b_), "IQR": iqr(b_), "median diff": np.median(b_) - np.median(a_), "MWU p": p})
    C = pd.DataFrame(rows); C.to_csv(os.path.join(out, f"comparison_vs_{base}.csv".replace(" ", "_")), index=False)


# ------------------------------------------------------------------------------------------------ figure 1
def fig1(G, M, best, best_plan, a, out):
    names = list(G); w = a.window; t = a.test_iters; n_post = a.post_window
    fig, ax = plt.subplots(len(names), 3, figsize=(20, 4.8 * len(names)), squeeze=False)
    others = [p for p in M.test_plan.value_counts().index if p != best_plan][:2]
    pc = {best_plan: GREEN}; pc.update(dict(zip(others, ["#1f77b4", "#ff7f0e"]))); pc["other"] = GREY
    
    dotted_ref = M.post_conv_max_mode.mean()

    for r, g in enumerate(names):
        runs = G[g]; c = COL[r % len(COL)]; seeds = sorted(runs)
        x = M[M.group == g].sort_values("seed")
        
        curves = pd.DataFrame({s: runs[s].set_index("iteration").total_day_reward.rolling(w).mean() for s in seeds})
        for s in seeds: ax[r, 0].plot(curves.index, curves[s], color=c, lw=1.0, alpha=0.55)
        ax[r, 0].plot(curves.index, curves.mean(axis=1), color="k", lw=2.2, label="Mean over Seeds")
        ax[r, 0].fill_between(curves.index, curves.min(axis=1), curves.max(axis=1), color=c, alpha=0.12)
        ax[r, 0].axvspan(runs[seeds[0]].iteration.iloc[-t], curves.index.max(), color="k", alpha=0.08, label=f"Test Phase ({t} iters)")
        ax[r, 0].axhline(dotted_ref, color="k", ls=":", lw=1.2, label=f"Baseline ({dotted_ref:.1f})")
        ax[r, 0].set(ylim=(100, 510), xlabel="Training Iteration", ylabel="Mean Day Reward", title=f"{g}: Reward Trajectory per Seed")
        ax[r, 0].legend(fontsize=12, loc="lower right")
        ax[r, 0].grid(True, alpha=0.35)
        
        comp_rows = []
        for s in seeds:
            d_s = runs[s]
            cut = max(len(d_s) - t, 1)
            train_s = d_s.iloc[:cut]
            row_m = x[x.seed == s].iloc[0]
            slice_s = get_post_conv_window_slice(train_s, row_m.converged, row_m.conv_it, n_post)
            
            row_shares = [(slice_s.experienced_modes == p).mean() if p != "other" else 0.0 for p in pc]
            row_shares[-1] = max(0.0, 1.0 - sum(row_shares[:-1]))
            comp_rows.append(row_shares)
            
        comp = np.array(comp_rows)
        left = np.zeros(len(seeds))
        for j, p in enumerate(pc):
            lbl = p + (" (Optimal)" if p == best_plan else "")
            ax[r, 1].barh(range(len(seeds)), comp[:, j], left=left, color=pc[p], label=lbl)
            left += comp[:, j]
        ax[r, 1].set_yticks(range(len(seeds))); ax[r, 1].set_yticklabels([f"Seed {s}" for s in seeds]); ax[r, 1].invert_yaxis()
        ax[r, 1].set(xlim=(0, 1), xlabel="Choice Share Ratio", title=f"{g}: Post-Convergence Mode Share")
        ax[r, 1].grid(True, alpha=0.35)
        if r == 0:
            ax[r, 1].legend(fontsize=12, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2)
        
        ax[r, 2].bar(range(len(x)), x.post_conv_mean, color=c, alpha=0.85)
        model_mean = x.post_conv_mean.mean()
        ax[r, 2].axhline(model_mean, color="#222222", ls="--", lw=1.8, label=f"Model Mean ({model_mean:.1f})")
        ax[r, 2].axhline(dotted_ref, color="k", ls=":", lw=1.2, label=f"Baseline ({dotted_ref:.1f})")
        ax[r, 2].set_xticks(range(len(x))); ax[r, 2].set_xticklabels(x.seed.astype(str), rotation=45)
        y_min = min(300, x.post_conv_mean.min() - 15) if len(x) else 300
        ax[r, 2].set_ylim(y_min, max(510, dotted_ref + 20))
        ax[r, 2].set(title=f"{g}: Post-Convergence Mean Reward", ylabel="Reward Score")
        ax[r, 2].legend(fontsize=12, loc="lower right")
        ax[r, 2].grid(True, alpha=0.35)
        
    fig.suptitle("Training Dynamics and Post-Convergence Performance Evaluation", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out, "fig1_seed_effect.png"), dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 2
def fig2(M, best, tol, hcol, a, out):
    names = list(dict.fromkeys(M.group))
    fig, ax = plt.subplots(2, 2, figsize=(15.5, 10.8))
    xs = np.arange(len(names))
    tops, labels = [], []
    iqr = lambda v: np.percentile(v, 75) - np.percentile(v, 25)

    for i, g in enumerate(names):
        x = M[M.group == g].sort_values("seed")
        c = COL[i % len(COL)]
        j = rng.normal(0, 0.06, len(x))
        xi = np.full(len(x), i) + j
        st = x.status.values
        gp = x.gap.values
        test_vals = x.test_reward.dropna().values

        if len(test_vals) > 0:
            bp = ax[0, 0].boxplot(
                [test_vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                medianprops=dict(color="k", lw=2.0),
                whiskerprops=dict(color=c, lw=1.2),
                capprops=dict(color=c, lw=1.2),
                boxprops=dict(edgecolor=c, lw=1.5)
            )
            bp["boxes"][0].set_facecolor(c)
            bp["boxes"][0].set_alpha(0.35)

        q = iqr(test_vals) if len(test_vals) >= 2 else 0.0
        lq, hq = boot_ci(test_vals, iqr)
        ax[0, 1].bar(i, q, color=c, alpha=0.8)
        if len(test_vals) >= 2 and not np.isnan(lq) and not np.isnan(hq):
            ax[0, 1].errorbar(i, q, yerr=[[max(q - lq, 0)], [max(hq - q, 0)]], color="k", capsize=4)
        top = hq if (hq == hq and not np.isnan(hq)) else q
        tops.append(top if top > 0 else 1.0)
        if len(test_vals) >= 2:
            ax[0, 1].text(i, top * 1.02, f"IQR {q:.2f}", ha="center", fontsize=12)

        for s_, sty in STATUS_STYLE.items():
            m = st == s_
            if m.any():
                ax[1, 0].scatter(xi[m], gp[m], s=80, zorder=3, **sty)
        labels.append(f"{g}")

        conv_vals = x.conv_it.dropna().values
        if len(conv_vals) > 0:
            bp_conv = ax[1, 1].boxplot(
                [conv_vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                medianprops=dict(color="k", lw=2.0),
                whiskerprops=dict(color=c, lw=1.2),
                capprops=dict(color=c, lw=1.2),
                boxprops=dict(edgecolor=c, lw=1.5)
            )
            bp_conv["boxes"][0].set_facecolor(c)
            bp_conv["boxes"][0].set_alpha(0.35)

    for a_ in (ax[0, 0], ax[0, 1], ax[1, 1]):
        a_.set_xticks(xs)
        a_.set_xticklabels(names, rotation=15)
    for a_ in (ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]):
        a_.grid(True, alpha=0.35)

    ax[0, 0].set(ylabel="Test Reward", title="Test-Phase Reward Distribution")
    ax[0, 0].axhline(best, color="k", ls=":")

    ax[0, 1].set_ylim(0, (max(tops) * 1.18) if tops else 10)
    ax[0, 1].set(ylabel="Interquartile Range", title="Between-Seed Interquartile Range (Test Phase)")

    gaps = M.gap.dropna().values
    lo_ = min(-3 * a.subopt_bound, np.min(gaps) - a.subopt_bound) if len(gaps) else -3.0
    hi_ = max(3 * a.subopt_bound, np.max(gaps) + a.subopt_bound) if len(gaps) else 3.0

    ax[1, 0].axhspan(-a.opt_bound, a.opt_bound, color=GREEN, alpha=0.12, label="Optimal Zone")
    ax[1, 0].axhspan(a.opt_bound, a.subopt_bound, color=RED, alpha=0.12, label="Suboptimal Zone")
    ax[1, 0].axhspan(-a.subopt_bound, -a.opt_bound, color=RED, alpha=0.12)

    ax[1, 0].axhline(0, color="k", ls=":", lw=1)
    ax[1, 0].set_ylim(lo_, hi_ + 0.4 * (hi_ - lo_))
    ax[1, 0].set_xlim(-.5, len(names) - 0.5)
    ax[1, 0].set_xticks(xs)
    ax[1, 0].set_xticklabels(labels, fontsize=12)
    ax[1, 0].legend(handles=[Line2D([0], [0], linestyle="", markersize=9, label=STATUS_LABEL[k], **v) for k, v in STATUS_STYLE.items()], fontsize=12, loc="upper left")
    ax[1, 0].set(ylabel="Performance Gap", title=f"Convergence Optimality & Performance Gap\n(Green: ±{a.opt_bound}, Red: ±{a.subopt_bound})")

    ax[1, 1].set(ylabel="Iteration", title="Convergence Iteration Distribution")

    fig.suptitle("Comparative Robustness Metrics Across Model Conditions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out, "fig2_robustness_metrics.png"), dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", action="append", required=True, help='"name=root to the files"')
    p.add_argument("--group", action="append", required=True, help='"name=glob of the CSVs" (repeatable)')
    p.add_argument("--qtables", action="append", default=[], help='"name=glob of the q_table*.pkl checkpoints"')
    p.add_argument("--baseline", default=None, help="baseline group for comparisons")
    p.add_argument("--out", default="report")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--test-iters", type=int, default=10)
    p.add_argument("--post-window", type=int, default=50)
    p.add_argument("--conv-window", type=int, default=30)
    p.add_argument("--conv-tol", type=float, default=5.0)
    p.add_argument("--opt-bound", type=float, default=0.5, help="Green shaded zone threshold for optimal status (default: 0.5)")
    p.add_argument("--subopt-bound", type=float, default=1.0, help="Red shaded zone threshold for suboptimal status (default: 1.0)")
    p.add_argument("--opt-z", type=float, default=2.0)
    p.add_argument("--opt-tol", type=float, default=None)
    p.add_argument("--tau", type=float, nargs="+", default=[1.0, 3.0])
    p.add_argument("--tie-tol", type=float, default=None)
    p.add_argument("--entropy-max", type=float, default=0.5)
    p.add_argument("--min-plan-count", type=int, default=50)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)

    G = load_groups(a.root, a.group)
    Q_ckpts = load_q_checkpoints(a.qtables, a) if a.qtables else {}
    
    M, best, best_plan, pm, tol, sd_best = metrics(G, Q_ckpts, a); hcol = f"H_tau{a.tau[0]:g}"
    
    M = classify(M, tol, hcol, a); M.to_csv(os.path.join(a.out, "metrics.csv"), index=False)

    compare(M, a.baseline or list(G)[0], hcol, a.out)
    fig1(G, M, best, best_plan, a, a.out)
    fig2(M, best, tol, hcol, a, a.out)
    print("Saved evaluation metrics, figures (fig1 & fig2), and reports in", a.out)


if __name__ == "__main__":
    main()