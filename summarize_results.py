"""
Collect every finished run (results/*/metrics.json) into tables and figures.

  python summarize_results.py --results_dir results --main_run r18_ft_s0

Writes to <results_dir>/summary/:
  all_runs.csv            one row per run, all metrics
  seed_summary.csv        mean and std over seeds for configs run with several seeds
  table_main.tex          LaTeX table: baselines, Nutrition5k paper, LLM, all model runs
  scatter_<run>.pdf       predicted vs. true carbs on the test set (+ LLM if available)
  error_by_category.pdf   test MAE and signed error per carbohydrate category
  val_curves.pdf          validation MAE per epoch for the model runs
  split_gap.pdf           validation vs. test MAE, random vs. grouped validation split
"""
import argparse, glob, json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carb_common import CAT_EDGES, CAT_NAMES, carb_category

PAPER_ROWS = [  # Nutrition5k paper (Thames et al., 2021), carbohydrate MAE on their test images
    ("Nutrition5k: mean baseline", "---", 12.5),
    ("Nutrition5k: direct prediction", "RGB", 6.1),
    ("Nutrition5k: depth as 4th channel", "RGB-D", 4.6),
]
NON_EXPERIMENT_KEYS = {"seed", "out_dir", "data_root", "cache_dir", "num_workers",
                       "keep_model", "split_stats_only", "no_amp"}


def label(cfg):
    if cfg.get("method") == "llm_zero_shot":
        return f"LLM zero-shot ({cfg['model']})"
    s = cfg["backbone"]
    s += ", random init" if cfg.get("scratch") else ", ImageNet"
    s += ", frozen" if cfg.get("freeze_backbone") else ", fine-tuned"
    if cfg.get("hidden", 128) != 128:
        s += f", head {cfg['hidden'] or 'linear'}"
    if cfg.get("input") == "rgbd":
        s += ", RGB-D"
    if cfg.get("val_mode") == "random":
        s += " [random val split]"
    return s


def load_runs(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "metrics.json"))):
        run = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            r = json.load(f)
        cfg = r["config"]
        row = {"run": run, "label": label(cfg), "is_llm": cfg.get("method") == "llm_zero_shot",
               "seed": cfg.get("seed"), "val_mode": cfg.get("val_mode"),
               "input": "RGB-D" if cfg.get("input") == "rgbd" else "RGB",
               "config_key": json.dumps({k: v for k, v in cfg.items()
                                         if k not in NON_EXPERIMENT_KEYS}, sort_keys=True),
               "val_mae": r.get("val", {}).get("mae", np.nan),
               "best_epoch": r.get("best_epoch"), "params_trainable_M":
                   (r.get("params_trainable") or np.nan) / 1e6,
               "train_minutes": r.get("train_minutes")}
        for k, v in r["test"].items():
            row[f"test_{k}"] = v
        row["_baselines"] = r.get("baselines")
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(x, d=2):
    return "---" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_latex(df, main_run, path):
    lines = [r"\begin{table}[H]", r"  \centering", r"  \small",
             r"  \begin{tabular}{llccccc}", r"    \toprule",
             r"    Method & Input & Val.\ MAE & Test MAE & Within 15\,g (\%) & Signed err. & Cat.\ acc.\ (\%) \\",
             r"    \midrule"]
    main = df[df.run == main_run]
    if len(main) and main.iloc[0]["_baselines"]:
        b = main.iloc[0]["_baselines"]
        for name, key in [("Constant: training mean", "train_mean"),
                          ("Constant: training median", "train_median")]:
            v, t = b[key]["val"], b[key]["test"]
            lines.append(f"    {name} & --- & {fmt(v['mae'])} & {fmt(t['mae'])} & "
                         f"{fmt(t['within_15g_pct'], 1)} & {t['mean_signed_error']:+.2f} & "
                         f"{fmt(t['category_acc_pct'], 1)} \\\\")
        lines.append(r"    \midrule")
    for name, inp, mae in PAPER_ROWS:
        lines.append(f"    {name}$^\\dagger$ & {inp} & --- & {mae} & --- & --- & --- \\\\")
    lines.append(r"    \midrule")
    # one row per configuration; several seeds -> mean +- std
    rows = []
    for key, g in df.groupby("config_key", sort=False):
        r = g.iloc[0].copy()
        r["is_main"] = main_run in set(g.run)
        num = ["val_mae", "test_mae", "test_within_15g_pct", "test_mean_signed_error",
               "test_category_acc_pct"]
        for c in num:
            r[c] = g[c].mean()
        r["n_seeds"] = len(g)
        r["val_std"], r["test_std"] = g.val_mae.std(), g.test_mae.std()
        rows.append(r)
    agg = pd.DataFrame(rows).sort_values(["is_llm", "test_mae"], ascending=[False, True])
    for _, r in agg.iterrows():
        name = r["label"].replace("_", r"\_")
        if r["n_seeds"] > 1:
            name += f" ({r['n_seeds']} seeds)"
        if r["is_main"]:
            name = r"\textbf{" + name + "}"
        pm = lambda m, sd: fmt(m) + (f"$\\pm${sd:.2f}" if r["n_seeds"] > 1 else "")
        lines.append(f"    {name} & {r['input']} & {pm(r['val_mae'], r['val_std'])} & "
                     f"{pm(r['test_mae'], r['test_std'])} & "
                     f"{fmt(r['test_within_15g_pct'], 1)} & {r['test_mean_signed_error']:+.2f} & "
                     f"{fmt(r['test_category_acc_pct'], 1)} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              r"  \caption{Carbohydrate prediction on the official test split (MAE and signed "
              r"error in grams; signed error $<0$ means under-estimation). $^\dagger$Reported by "
              r"the Nutrition5k paper on its own test images; not directly comparable.}",
              r"  \label{tab:results}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_preds(results_dir, run):
    p = os.path.join(results_dir, run, "test_predictions.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def scatter(results_dir, runs, out):
    runs = [r for r in runs if read_preds(results_dir, r) is not None]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 4), squeeze=False)
    for ax, run in zip(axes[0], runs):
        p = read_preds(results_dir, run)
        lim = max(p.true_carb.max(), p.pred_carb.max()) * 1.05
        ax.scatter(p.true_carb, p.pred_carb, s=8, alpha=0.5)
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        for e in CAT_EDGES:
            ax.axvline(e, color="gray", lw=0.6, ls=":"); ax.axhline(e, color="gray", lw=0.6, ls=":")
        mae = (p.pred_carb - p.true_carb).abs().mean()
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="True carbohydrates (g)",
               ylabel="Predicted carbohydrates (g)", title=f"{run} (MAE {mae:.2f} g)")
        ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out); plt.close()


def error_by_category(results_dir, runs, out):
    rows = []
    for run in runs:
        p = read_preds(results_dir, run)
        if p is None:
            continue
        cat = carb_category(p.true_carb)
        err = p.pred_carb - p.true_carb
        for c, name in enumerate(CAT_NAMES):
            m = cat == c
            if m.any():
                rows.append((run, name, err[m].abs().mean(), err[m].mean(), int(m.sum())))
    if not rows:
        return None
    d = pd.DataFrame(rows, columns=["run", "category", "mae", "signed_error", "n"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    width = 0.8 / len(runs)
    for i, run in enumerate(runs):
        s = d[d.run == run]
        x = np.arange(len(s)) + i * width
        ax[0].bar(x, s.mae, width, label=run); ax[1].bar(x, s.signed_error, width, label=run)
    for a, t in zip(ax, ["Test MAE (g)", "Mean signed error (g)"]):
        a.set_xticks(np.arange(len(CAT_NAMES)) + width * (len(runs) - 1) / 2)
        a.set_xticklabels([f"{c}\n(n={n})" for c, n in
                           zip(CAT_NAMES, d[d.run == runs[0]].n)], fontsize=8)
        a.set_ylabel(t); a.grid(alpha=0.3, axis="y")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out); plt.close()
    return d


def val_curves(results_dir, runs, out):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for run in runs:
        p = os.path.join(results_dir, run, "history.csv")
        if os.path.exists(p):
            h = pd.read_csv(p); ax.plot(h.epoch, h.val_mae, marker="o", ms=2.5, label=run)
    ax.set(xlabel="Epoch", ylabel="Validation MAE (g)", title="Validation MAE per epoch")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out); plt.close()


def split_gap(df, runs, out):
    """Validation vs. test MAE for the same model with grouped vs. random validation split."""
    d = df[df.run.isin(runs)].set_index("run").reindex(runs).dropna(subset=["test_mae"])
    if len(d) < 2:
        return
    fig, ax = plt.subplots(figsize=(5, 3.6))
    x = np.arange(len(d))
    ax.bar(x - 0.18, d.val_mae, 0.36, label="validation MAE")
    ax.bar(x + 0.18, d.test_mae, 0.36, label="test MAE")
    ax.set_xticks(x); ax.set_xticklabels([f"{m} val. split" for m in d.val_mode])
    for i, (v, t) in enumerate(zip(d.val_mae, d.test_mae)):
        ax.text(i - 0.18, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.18, t, f"{t:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("MAE (g)"); ax.legend(); ax.grid(alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(out); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--main_run", default="r18_ft_s0")
    ap.add_argument("--random_run", default="r18_ft_random_s0",
                    help="same model as main_run but with the random validation split")
    ap.add_argument("--llm_run", default=None, help="default: first LLM run found")
    args = ap.parse_args()
    out = os.path.join(args.results_dir, "summary"); os.makedirs(out, exist_ok=True)

    df = load_runs(args.results_dir)
    if df.empty:
        print("No finished runs found."); return
    df.drop(columns=["_baselines"]).to_csv(os.path.join(out, "all_runs.csv"), index=False)

    model_runs = df[~df.is_llm]
    multi = model_runs.groupby("config_key").filter(lambda g: len(g) > 1)
    if len(multi):
        s = multi.groupby("config_key").agg(label=("label", "first"), n_seeds=("run", "count"),
                                            val_mae_mean=("val_mae", "mean"), val_mae_std=("val_mae", "std"),
                                            test_mae_mean=("test_mae", "mean"), test_mae_std=("test_mae", "std"))
        s.reset_index(drop=True).to_csv(
            os.path.join(out, "seed_summary.csv"), index=False)
        print("\nSeed summary:\n", s.reset_index(drop=True).to_string(index=False))

    write_latex(df, args.main_run, os.path.join(out, "table_main.tex"))
    llm = args.llm_run or (df[df.is_llm].run.iloc[0] if df.is_llm.any() else None)
    compare = [args.main_run] + ([llm] if llm else [])
    scatter(args.results_dir, compare, os.path.join(out, f"scatter_{'_vs_'.join(compare)}.pdf"))
    cat = error_by_category(args.results_dir, compare, os.path.join(out, "error_by_category.pdf"))
    if cat is not None:
        cat.to_csv(os.path.join(out, "error_by_category.csv"), index=False)
    val_curves(args.results_dir, list(model_runs.run), os.path.join(out, "val_curves.pdf"))
    split_gap(df, [args.main_run, args.random_run], os.path.join(out, "split_gap.pdf"))

    cols = ["run", "val_mae", "test_mae", "test_percent_mae", "test_within_15g_pct",
            "test_category_acc_pct", "test_top_quartile_mae", "test_mean_signed_error",
            "params_trainable_M", "train_minutes"]
    print("\nAll runs (sorted by test MAE):")
    print(df.sort_values("test_mae")[cols].round(2).to_string(index=False))
    print(f"\nWrote tables and figures to {out}")


if __name__ == "__main__":
    main()
