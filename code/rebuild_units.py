"""Rebuild units.json for a run made before run_capsule.py wrote it, then make the plots.

Uses probes_used.csv, the model folder (training_data.csv, labels.csv, model_info.json, best_model.skops) and the
analyzers on S3 (lazy load, for the automated unitrefine_default labels). Needs access to the AIND S3 buckets.

The out-of-fold UnitRefine predictions are recomputed: the run did not fix a random seed, so they can differ a little
from the original run. unitrefine_default, human and Bombcell labels are exact.

    python rebuild_units.py [--results-folder ../results] [--model-folder ../results/allen_noise_neural_...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import spikeinterface as si
from skops.io import get_untrusted_types, load

from plot_results import plot
from run_capsule import MIN_TRAIN_PROBES_PER_TYPE, N_CV_FOLDS
from utils import cross_validated_labels, unitrefine_default_labels

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--results-folder", type=Path, default=Path(__file__).parent.parent / "results")
parser.add_argument("--model-folder", type=Path, default=None,
                    help="Default: the latest allen_noise_neural* folder in results/unitrefine or results")


def main():
    args = parser.parse_args()
    results_folder = args.results_folder
    model_folder = args.model_folder or sorted(
        list(results_folder.glob("unitrefine/allen_noise_neural*")) + list(results_folder.glob("allen_noise_neural*"))
    )[-1]
    print(f"Model folder: {model_folder}")

    # drop the flip counts of the old layout: plot() writes them per family
    probes_used = pd.read_csv(results_folder / "probes_used.csv", index_col="probe")
    probes_used = probes_used.drop(columns=["n_flipped", "n_flipped_to_human"], errors="ignore")
    training_data = pd.read_csv(model_folder / "training_data.csv")
    label_conversion = {int(k): v for k, v in json.loads((model_folder / "model_info.json").read_text())["label_conversion"].items()}
    human = np.array([label_conversion[l] for l in pd.read_csv(model_folder / "labels.csv", index_col=0).iloc[:, 0]])
    model_file = model_folder / "best_model.skops"
    best_model = load(model_file, trusted=get_untrusted_types(file=model_file))
    # units were concatenated probe by probe, in probes_used.csv order
    assert probes_used["n_units"].sum() == len(training_data) == len(human)

    unit_ids, unitrefine_default = [], []
    start = 0
    for probe, row in probes_used.iterrows():
        print(f"Loading automated labels: {row['path']}")
        analyzer = si.load(row["path"], lazy=True)
        expected_ids = training_data["unit_id"].iloc[start:start + row["n_units"]].astype(str).tolist()
        assert [str(u) for u in analyzer.unit_ids] == expected_ids, f"unit ids of {probe} do not match training_data.csv"
        labels, _ = unitrefine_default_labels(analyzer)
        unit_ids.extend(analyzer.unit_ids.tolist())
        unitrefine_default.append(labels)
        start += row["n_units"]

    repeat = lambda column: np.repeat(probes_used[column].to_numpy(), probes_used["n_units"])
    groups, probe_types = np.repeat(probes_used.index.to_numpy(), probes_used["n_units"]), repeat("probe_type")
    metrics = training_data.drop(columns="unit_id")
    cv_labels, *_ = cross_validated_labels(
        metrics, human, groups, probe_types, best_model, label_conversion, N_CV_FOLDS, MIN_TRAIN_PROBES_PER_TYPE
    )
    units_df = pd.DataFrame(dict(
        curator=repeat("curator"), probe_type=probe_types, probe=groups, path=repeat("path"), unit_id=unit_ids,
        human=human, unitrefine_default=np.concatenate(unitrefine_default), **cv_labels,
    ))
    (results_folder / "units.json").write_text(json.dumps(units_df.to_dict(orient="records")))
    probes_used.to_csv(results_folder / "probes_used.csv")
    plot(results_folder)


if __name__ == "__main__":
    main()
