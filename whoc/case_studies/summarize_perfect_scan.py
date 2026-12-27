"""Summarize the perfect-forecast prediction-time scan written by
whoc/wind_forecast/run_scripts/run_perfect_scan_kestrel.sh (one pred_<t>s folder per prediction time).

Gains are paired: every prediction time is evaluated on the same seeds (those present in all runs) and the
same time window per seed ([--start_s, earliest end over all runs]); the percent power gain is computed per seed
against the --baseline_s run and then averaged (with standard error over seeds). Fails if the baseline run is
missing. Writes perfect_scan_summary.csv, perfect_scan_per_seed.csv and perfect_scan_power_gain.png into the scan root.

  python summarize_perfect_scan.py [--scan_root DIR] [--baseline_s 0] [--start_s 1200]
"""

import argparse
import glob
import os
import pickle
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FAMILY = "baseline_controllers_perfect_forecaster_awaken"
DEFAULT_ROOT = "/projects/awaken/ahenry/whoc/floris_case_studies_lpf30s_perfect_scan"


def load_series(scan_root):
    """Per (pred_s, controller, seed) time series of farm power and yaw actuation from the per-seed csv files."""
    series = {}
    for pred_dir in sorted(glob.glob(os.path.join(scan_root, "pred_*s", FAMILY))):
        pred_s = int(re.search(r"pred_(\d+)s", pred_dir).group(1))
        for ts_path in sorted(glob.glob(os.path.join(pred_dir, "time_series_results_case_*_seed_*.csv"))):
            m = re.search(r"case_(.+)_seed_(\d+)\.csv$", os.path.basename(ts_path))
            if m is None:
                continue
            case_name, seed = m.group(1), int(m.group(2))
            with open(os.path.join(pred_dir, f"input_config_case_{case_name}.pkl"), "rb") as fp:
                cfg = pickle.load(fp)
            ctrl = cfg["controller"]["controller_class"]
            df = pd.read_csv(
                ts_path,
                low_memory=False,
                usecols=lambda c: c == "Time" or c.startswith("TurbinePower_") or c.startswith("TurbineYawAngleChange_"),
            )
            power_cols = [c for c in df.columns if c.startswith("TurbinePower_")]
            yaw_cols = [c for c in df.columns if c.startswith("TurbineYawAngleChange_")]
            out = pd.DataFrame(
                {
                    "Time": df["Time"],
                    "power": df[power_cols].sum(axis=1, min_count=len(power_cols)),
                    "yaw": df[yaw_cols].abs().sum(axis=1) if yaw_cols else float("nan"),
                }
            ).dropna(subset=["Time", "power"])
            if (pred_s, ctrl, seed) in series:
                raise SystemExit(f"More than one case for controller {ctrl}, pred {pred_s} s, seed {seed}")
            series[(pred_s, ctrl, seed)] = out
    if not series:
        raise SystemExit(f"No {FAMILY}/time_series_results_case_*_seed_*.csv found under {scan_root}/pred_*s")
    return series


def paired_table(series, start_s):
    """Mean power/yaw per (pred_s, controller, seed), all over the identical window for every prediction time:
    [start_s, earliest end time of that seed over all prediction times and controllers],
    restricted to the seeds present for every prediction time and controller."""
    keys = list(series)
    preds = sorted({k[0] for k in keys})
    ctrls = sorted({k[1] for k in keys})
    seeds_by_run = {(p, c): {k[2] for k in keys if k[0] == p and k[1] == c} for p in preds for c in ctrls}
    common = set.intersection(*seeds_by_run.values())
    all_seeds = set.union(*seeds_by_run.values())
    for (p, c), sd in sorted(seeds_by_run.items()):
        if sd != common:
            print(f"WARNING: pred {p} s / {c} has seeds {sorted(sd)}; dropping {sorted(sd - common)}")
    if not common:
        raise SystemExit("No seed is present for every prediction time and controller")
    print(f"Using {len(common)} seeds common to all runs (of {len(all_seeds)} seen): {sorted(common)}")

    end = {sd: min(series[k]["Time"].max() for k in keys if k[2] == sd) for sd in common}
    rows = []
    for (p, c, sd), df in series.items():
        if sd not in common:
            continue
        w = df[(df["Time"] >= start_s) & (df["Time"] <= end[sd])]
        rows.append(
            {"pred_s": p, "controller": c, "seed": sd, "n_steps": len(w),
             "power": w["power"].mean(), "yaw": w["yaw"].mean()}
        )
    tab = pd.DataFrame(rows)
    steps = tab.groupby(["controller", "seed"])["n_steps"].nunique()
    if (steps > 1).any():
        print("WARNING: different numbers of time steps across prediction times for the same seed:")
        print(tab.pivot_table(index=["controller", "seed"], columns="pred_s", values="n_steps").loc[steps[steps > 1].index])
    return tab


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--scan_root", default=DEFAULT_ROOT)
    parser.add_argument("--baseline_s", type=int, default=0, help="prediction time (s) the gain is relative to")
    parser.add_argument("--start_s", type=float, default=1200, help="discard the first start_s seconds of every run")
    args = parser.parse_args()

    tab = paired_table(load_series(args.scan_root), args.start_s)
    if args.baseline_s not in set(tab["pred_s"]):
        raise SystemExit(f"No {args.baseline_s} s run found under {args.scan_root}; run it or pass --baseline_s")

    base = tab[tab["pred_s"] == args.baseline_s].set_index(["controller", "seed"])["power"]
    tab = tab.join(base.rename("base_power"), on=["controller", "seed"])
    tab["gain_pct"] = 100 * (tab["power"] - tab["base_power"]) / tab["base_power"]

    g = tab.groupby(["controller", "pred_s"])
    summary = pd.DataFrame(
        {
            "farm_power": g["power"].mean(),
            "power_gain_pct": g["gain_pct"].mean(),
            "power_gain_pct_se": g["gain_pct"].sem(),
            "yaw_change_abs": g["yaw"].mean(),
            "n_seeds": g["seed"].nunique(),
        }
    )
    summary.to_csv(os.path.join(args.scan_root, "perfect_scan_summary.csv"))
    tab.to_csv(os.path.join(args.scan_root, "perfect_scan_per_seed.csv"), index=False)

    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print(f"\nPaired per-seed power gain (%) relative to {args.baseline_s} s (mean, standard error over seeds):")
    print(summary[["power_gain_pct", "power_gain_pct_se", "yaw_change_abs", "n_seeds"]].to_string())
    for ctrl, sub in summary.groupby(level="controller"):
        sub = sub.droplevel("controller").drop(args.baseline_s, errors="ignore")
        if sub.empty:
            continue
        best = sub["power_gain_pct"].idxmax()
        print(f"{ctrl}: best prediction time {best} s, gain {sub.loc[best, 'power_gain_pct']:.3g} "
              f"+/- {sub.loc[best, 'power_gain_pct_se']:.2g} %")

    ctrls = sorted(summary.index.get_level_values("controller").unique())
    fig, axes = plt.subplots(1, len(ctrls), figsize=(6 * len(ctrls), 5), squeeze=False)
    for ax, ctrl in zip(axes[0], ctrls):
        sub = summary.loc[ctrl]
        ax.errorbar(sub.index, sub["power_gain_pct"], yerr=sub["power_gain_pct_se"], marker="o", capsize=3)
        ax.set_title(f"{ctrl}\nMean paired farm power gain (%)")
        ax.set_xlabel("Prediction horizon (s)")
    fig.tight_layout()
    out = os.path.join(args.scan_root, "perfect_scan_power_gain.png")
    fig.savefig(out)
    print(f"\nWrote {out}, perfect_scan_summary.csv and perfect_scan_per_seed.csv")


if __name__ == "__main__":
    main()
