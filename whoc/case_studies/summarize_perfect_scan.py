"""Summarize the perfect-forecast prediction-time scan written by
whoc/wind_forecast/run_scripts/run_perfect_scan_kestrel.sh (one pred_<t>s folder per prediction time).

For each controller, prints mean farm power and yaw actuation against prediction time, the percent power
gain relative to the 0 s run (or the smallest prediction time present with --baseline_s), and the best
prediction time. Writes perfect_scan_summary.csv and perfect_scan_power_gain.png into the scan root.

  python summarize_perfect_scan.py [--scan_root DIR] [--baseline_s 0]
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


def load_scan(scan_root):
    rows = []
    for path in sorted(glob.glob(os.path.join(scan_root, "pred_*s", FAMILY, "agg_results_all.csv"))):
        pred_s = int(re.search(r"pred_(\d+)s", path).group(1))
        family_dir = os.path.dirname(path)
        agg = pd.read_csv(path, header=[0, 1], index_col=[0, 1], skipinitialspace=True)
        for (_, case_name), row in agg.iterrows():
            with open(os.path.join(family_dir, f"input_config_case_{case_name}.pkl"), "rb") as fp:
                cfg = pickle.load(fp)
            rows.append(
                {
                    "pred_s": pred_s,
                    "controller": cfg["controller"]["controller_class"],
                    "n_target_turbines": len(cfg["controller"]["target_turbine_indices"]),
                    "farm_power": row[("FarmPower", "mean")],
                    "yaw_change_abs": row.get(("YawAngleChangeAbs", "mean"), float("nan")),
                }
            )
    if not rows:
        raise SystemExit(f"No {FAMILY}/agg_results_all.csv found under {scan_root}/pred_*s")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--scan_root", default=DEFAULT_ROOT)
    parser.add_argument(
        "--baseline_s",
        type=int,
        default=0,
        help="prediction time (s) the gain is relative to; if absent, the smallest time present is used",
    )
    args = parser.parse_args()

    df = load_scan(args.scan_root)
    power = df.pivot_table(index="pred_s", columns="controller", values="farm_power")
    yaw = df.pivot_table(index="pred_s", columns="controller", values="yaw_change_abs")

    baseline_s = args.baseline_s if args.baseline_s in power.index else power.index.min()
    if baseline_s != args.baseline_s:
        print(f"WARNING: no {args.baseline_s} s run found; gains are relative to {baseline_s} s")
    gain = 100 * (power - power.loc[baseline_s]) / power.loc[baseline_s]

    summary = pd.concat({"farm_power": power, "power_gain_pct": gain, "yaw_change_abs": yaw}, axis=1)
    summary.to_csv(os.path.join(args.scan_root, "perfect_scan_summary.csv"))

    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print(f"Power gain (%) relative to {baseline_s} s:\n{gain}\n")
    print(f"Mean yaw actuation:\n{yaw}\n")
    for ctrl in gain.columns:
        best = gain[ctrl].drop(baseline_s, errors="ignore").idxmax()
        print(f"{ctrl}: best prediction time {best} s, gain {gain.loc[best, ctrl]:.3g} %")

    fig, axes = plt.subplots(1, len(gain.columns), figsize=(6 * len(gain.columns), 5), squeeze=False)
    for ax, ctrl in zip(axes[0], gain.columns):
        ax.plot(gain.index, gain[ctrl], marker="o")
        ax.set_title(f"{ctrl}\nMean farm power gain (%)")
        ax.set_xlabel("Prediction horizon (s)")
    fig.tight_layout()
    out = os.path.join(args.scan_root, "perfect_scan_power_gain.png")
    fig.savefig(out)
    print(f"\nWrote {out} and perfect_scan_summary.csv")


if __name__ == "__main__":
    main()
