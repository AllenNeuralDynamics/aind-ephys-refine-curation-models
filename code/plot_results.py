"""Plots and summary tables from units.json, written by run_capsule.py. Can be rerun on its own:

    python plot_results.py [--results-folder ../results]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

CLASSES = ["neural", "noise"]
# labelings plotted per family and grouping key
FAMILIES = {
    "unitrefine": {
        "curator": ["unitrefine_default", "unitrefine_tuned"],
        "probe_type": ["unitrefine_default", "unitrefine_tuned", "unitrefine_tuned_by_type"],
    },
    "bombcell": {
        "curator": ["bombcell_default", "bombcell_tuned"],
        "probe_type": ["bombcell_default", "bombcell_tuned"],
    },
}
PREDICTIONS = [l for family in FAMILIES.values() for l in family["probe_type"]]
PLOT_NAMES = {"default": "pre (default)", "tuned": "post (tuned)", "tuned_by_type": "post (tuned per probe type)"}
# colors from the dataviz palette (CVD-validated)
PLOT_COLORS = ["#257de0", "#f47230", "#00b894"]
FLIP_COLORS = {"fixed": "#00b894", "mismatch": "#e5484d"}


def plot(results_folder):
    results_folder = Path(results_folder)
    units_df = pd.DataFrame(json.loads((results_folder / "units.json").read_text()))
    for family in FAMILIES:
        (results_folder / family).mkdir(exist_ok=True)

    # Confusion matrices
    for prediction_name in PREDICTIONS:
        df = units_df[units_df[prediction_name] != "unknown"]
        human, labels = df["human"], df[prediction_name]
        conf_matrix = confusion_matrix(human, labels, labels=CLASSES)
        balanced_accuracy = balanced_accuracy_score(human, labels)
        accuracy = accuracy_score(human, labels)
        fig, ax = plt.subplots()
        ax.imshow(conf_matrix)
        for (index, value) in np.ndenumerate(conf_matrix):
            # index is (row, col) = (human, predicted); annotate expects (x, y)
            ax.annotate(str(value), xy=index[::-1], color="white", fontsize="15")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Human Label")
        ax.set_xticks(ticks=range(len(CLASSES)), labels=CLASSES)
        ax.set_yticks(ticks=range(len(CLASSES)), labels=CLASSES)
        ax.set_title(f"Predicted {prediction_name} vs Human Label")
        fig.suptitle(f"Balanced Accuracy: {balanced_accuracy:.3f} - Accuracy: {accuracy:.3f}")
        fig.savefig(results_folder / prediction_name.split("_")[0] / f"{prediction_name}.pdf")
        plt.close(fig)

    # Flipped: the tuned label differs from the default one (units without a default label are skipped).
    # Labels are binary, so a flipped unit either now matches the human (fixed) or no longer does (mismatch).
    for family in FAMILIES:
        default, tuned = units_df[f"{family}_default"], units_df[f"{family}_tuned"]
        units_df[f"flipped_{family}"] = (default != "unknown") & (default != tuned)
        units_df[f"fixed_{family}"] = units_df[f"flipped_{family}"] & (tuned == units_df["human"])
        units_df[f"mismatch_{family}"] = units_df[f"flipped_{family}"] & (tuned != units_df["human"])
        flipped = units_df[units_df[f"flipped_{family}"]]
        units_flipped = {
            path: df[["unit_id", "human", f"{family}_default", f"{family}_tuned"]].to_dict(orient="records")
            for path, df in flipped.groupby("path")
        }
        (results_folder / family / "units_flipped.json").write_text(json.dumps(units_flipped, indent=2))
        print(f"{family}: {len(flipped)} units flipped from default to tuned "
              f"({units_df[f'fixed_{family}'].sum()} fixed, {units_df[f'mismatch_{family}'].sum()} mismatch)")

    probes_used_file = results_folder / "probes_used.csv"
    if probes_used_file.exists():
        probes_used_df = pd.read_csv(probes_used_file, index_col="probe")
        for family in FAMILIES:
            for stat in ["flipped", "fixed", "mismatch"]:
                probes_used_df[f"n_{stat}_{family}"] = units_df.groupby("probe")[f"{stat}_{family}"].sum()
        probes_used_df.to_csv(probes_used_file)

    # Per-curator and per-probe-type scores and flip counts
    for key in ["curator", "probe_type"]:
        group_rows = []
        for group, df in units_df.groupby(key):
            row = {key: group, "n_probes": df["probe"].nunique(), "n_units": len(df),
                   "n_neural": int((df["human"] == "neural").sum()), "n_noise": int((df["human"] == "noise").sum())}
            for prediction_name in PREDICTIONS:
                df_known = df[df[prediction_name] != "unknown"]
                if len(df_known) == 0:
                    row[f"accuracy_{prediction_name}"] = row[f"balanced_accuracy_{prediction_name}"] = np.nan
                    continue
                row[f"accuracy_{prediction_name}"] = accuracy_score(df_known["human"], df_known[prediction_name])
                row[f"balanced_accuracy_{prediction_name}"] = balanced_accuracy_score(df_known["human"], df_known[prediction_name])
            for family in FAMILIES:
                for stat in ["flipped", "fixed", "mismatch"]:
                    row[f"n_{stat}_{family}"] = int(df[f"{stat}_{family}"].sum())
            group_rows.append(row)
        group_df = pd.DataFrame(group_rows).set_index(key)
        group_df.to_csv(results_folder / f"per_{key}_results.csv", float_format="%.4f")
        print(group_df.to_string(float_format="%.3f"))

        tick_labels = [
            f"{g}\n{p} probes\n{neural} neural\n{noise} noise"
            for g, p, neural, noise in zip(group_df.index, group_df["n_probes"], group_df["n_neural"], group_df["n_noise"])
        ]
        for family, family_labelings in FAMILIES.items():
            labelings = family_labelings[key]
            fig, axs = plt.subplots(nrows=3, sharex=True, figsize=(max(8, len(group_df) * 1.6), 10))
            for ax, score in zip(axs, ["accuracy", "balanced_accuracy"]):
                plot_df = group_df[[f"{score}_{l}" for l in labelings]].set_axis(
                    [PLOT_NAMES[l.removeprefix(f"{family}_")] for l in labelings], axis=1
                )
                plot_df.plot.bar(ax=ax, color=PLOT_COLORS[:len(labelings)], width=0.7, edgecolor="white", linewidth=1, legend=False)
                ax.set_ylabel(score.replace("_", " "))
                ax.set_ylim(0, 1)
            flip_df = group_df[[f"n_fixed_{family}", f"n_mismatch_{family}"]].set_axis(
                ["flipped, fixed (tuned = human)", "flipped, mismatch (tuned ≠ human)"], axis=1
            )
            flip_df.plot.bar(ax=axs[2], stacked=True, color=list(FLIP_COLORS.values()), width=0.7, edgecolor="white", linewidth=1)
            axs[2].set_ylabel("flipped units")
            axs[2].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
            for ax in axs:
                ax.grid(axis="y", color="#e0e0e0", linewidth=0.8)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
            axs[-1].set_xticks(range(len(group_df)), tick_labels, rotation=0, ha="center", fontsize="small")
            axs[-1].set_xlabel("")
            fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=len(labelings), frameon=False)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(results_folder / family / f"per_{key}.pdf")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-folder", default=Path(__file__).parent.parent / "results")
    plot(parser.parse_args().results_folder)
