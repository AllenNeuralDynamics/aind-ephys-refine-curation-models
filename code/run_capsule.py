import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
import warnings

import spikeinterface as si
import spikeinterface.curation as sc
from spikeinterface.curation.model_based_curation import _format_metric_dataframe
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from skops.io import dump
import matplotlib.pyplot as plt

from aind_data_access_api.document_db import MetadataDbClient

from utils import (
    get_all_ecephys_derived,
    list_postprocessed_zarr_folders,
    bombcell_noise_labels,
    tune_bombcell_noise_thresholds,
)


warnings.filterwarnings("ignore", message=".*older version of spikeinterface.*")


API_GATEWAY_HOST = "api.allenneuraldynamics.org"
DATABASE = "metadata_index"
COLLECTION = "data_assets"

HF_REPO_ID = "AllenInstitute/UnitRefine_noise_neural_classifier"
N_CV_FOLDS = 5

# TODO: noise-neural versus mua-sua

_BACKWARD_COMPATIBILITY_MAP = {
    "peak_to_valley": {"name": "peak_to_trough_duration"},
    "peak_trough_ratio": {"name": "peak_after_to_trough_ratio", "flip_sign": True},
    "half_width": {"name": "trough_half_width"},
}


data_folder = Path("../data")
scratch_folder = Path("../scratch")
results_folder = Path("../results")

MIN_LABELS_FRACTION = 0.1


def run() -> None:
    # Resolve DocDB id of data asset

    docdb_api_client = MetadataDbClient(
        host=API_GATEWAY_HOST,
        database=DATABASE,
        collection=COLLECTION,
        version="v2"
    )

    print("Loading sorted entries from DocDB...")
    responses = get_all_ecephys_derived(docdb_api_client, additional_includes_in_name="sorted")
    responses_with_qc = [r for r in responses if r["quality_control"] is not None]
    sort_indices = np.argsort([r["name"] for r in responses_with_qc])
    responses_with_qc = list(np.array(responses_with_qc)[sort_indices])

    print(f"Found {len(responses_with_qc)}/{len(responses)} with QC")

    curation_rows = []
    probes_with_human_curation = []
    for r in responses_with_qc:
        session = r["name"]
        if "sorted-ephys-curation" in r["name"]:
            continue
        curation_metrics = [m for m in r["quality_control"].get("metrics", []) if "Sorting Curation" in m["name"]]
        for c in curation_metrics:
            history = c.get("curation_history", [])
            if len(history) > 1:
                stream = c["name"].split(" - ")[1]
                print(f"Found curation for: {session} - stream: {stream}")
                latest_curation = history[-1]
                latest_value_dict = json.loads(c["value"][-1])
                manual_labels = latest_value_dict.get("manual_labels")
                removed = latest_value_dict.get("removed")
                merges = latest_value_dict.get("merges")
                splits = latest_value_dict.get("splits")

                print(f"\tLatest curation from: {latest_curation['curator']} on {latest_curation['timestamp']}")
                print(f"\tLatest value: # labels {len(manual_labels)} -- # removed {len(removed)} -- # merges {len(merges)} -- # splits {len(splits)}")
                d = dict(session_name=session, curation_name=c["name"], stream=stream, curation=latest_value_dict, location=r["location"], curator=latest_curation["curator"])
                probes_with_human_curation.append(d)

                # --- every curation entry for the CSV ---
                values = c.get("value", [])
                for i, entry in enumerate(history[1:]):
                    index = i + 1
                    try:
                        value_dict = json.loads(values[index]) if i < len(values) else {}
                    except (json.JSONDecodeError, TypeError):
                        value_dict = {}
                    curation_rows.append(dict(
                        session_name=session,
                        stream=stream,
                        curation_name=c["name"],
                        entry_index=index,
                        curator=entry.get("curator"),
                        date=entry.get("timestamp"),
                        n_labels=len(value_dict.get("manual_labels") or []),
                        n_removed=len(value_dict.get("removed") or []),
                        n_merges=len(value_dict.get("merges") or []),
                        n_splits=len(value_dict.get("splits") or []),
                    ))

    curation_df = pd.DataFrame(curation_rows)
    curation_df["date"] = pd.to_datetime(curation_df["date"], errors="coerce")
    curation_df.to_csv(results_folder / "curation_entries.csv", index=False)
    print(f"Wrote {len(curation_df)} curation entries to curation_entries.csv")

    # Gather data
    print(f"Gathering data")
    metric_list = []
    labels_list = []
    original_label_list = []
    groups_list = []
    curators_used = set()

    for p in probes_with_human_curation:
        loc = p["location"]
        stream = p["stream"]
        curator = p["curator"]
        session_name = p["session_name"]
        try:
            postprocessed_folder = list_postprocessed_zarr_folders(loc)
        except Exception:
            print(f"Failed to read streams for session {session_name} from location: {loc}")
            continue
        substrings = stream.split("_")
        postprocessed_matches = [p for p in postprocessed_folder if all(s in p for s in substrings)]
        if len(postprocessed_matches) == 1 and len(p["curation"]["manual_labels"]) > 0:
            print(f"\tLocation {loc} - stream {stream} - curator {curator}")

            postprocessed_folder = postprocessed_matches[0]
    
            num_labels = len(p["curation"]["manual_labels"])
            num_units = len(p["curation"]["unit_ids"])
            if num_labels < MIN_LABELS_FRACTION * num_units:
                print(f"\t\tSkipping - incomplete curation (<10%): #labels {num_labels} - #units {num_units}")
                continue
    
            analyzer = si.load(postprocessed_folder, lazy=True)
            metrics = analyzer.get_metrics_extension_data()
            if "waveform_baseline_flatness" not in metrics.columns:
                print("\t\tRecomputing template_metrics!")
                analyzer.compute("template_metrics", save=False)
                metrics = analyzer.get_metrics_extension_data()

            # old analyzers (SI < 0.103.2) use old metric names: map to the new ones, which the model expects at inference
            for old_name, updated_dict in _BACKWARD_COMPATIBILITY_MAP.items():
                updated_name = updated_dict["name"]
                if old_name in metrics.columns and updated_name not in metrics.columns:
                    metrics = metrics.rename(columns={old_name: updated_name})
                    if updated_dict.get("flip_sign", False):
                        metrics[updated_name] = -1 * metrics[updated_name]
            metric_list.append(metrics)
            groups_list.append([f"{session_name}_{stream}"] * len(metrics))
            curators_used.add(curator)

            labels = ["neural"] * analyzer.get_num_units()
            for label_entry in p["curation"]["manual_labels"]:
                unit_id = label_entry["unit_id"]
                quality_label = label_entry["labels"]["quality"]
                unit_index = analyzer.sorting.id_to_index(unit_id)
                if quality_label[0] == "noise":
                    labels[unit_index] = "noise"
            labels_list.append(labels)
            labels_unique, counts_unique = np.unique(labels, return_counts=True)
            print(f"\t\tLabels: {[(l, c) for l, c in zip(labels_unique, counts_unique)]}")
    
            if "unitrefine_label" in analyzer.get_sorting_property_keys():
                original_labels = analyzer.get_sorting_property("unitrefine_label").astype("U10")
                original_labels[original_labels != "noise"] = "neural"
            elif "decoder_label" in analyzer.get_sorting_property_keys():
                original_labels = analyzer.get_sorting_property("decoder_label").astype("U10")
                original_labels[original_labels != "noise"] = "neural"
            else:
                print(f"Unit refine labels not found", analyzer.get_sorting_property_keys())
                original_labels = np.array(["unknown"] * analyzer.get_num_units(), dtype="U10")
            original_label_list.append(original_labels)
    
    human_labels_full = np.concatenate(labels_list)
    original_labels_full = np.concatenate(original_label_list)
    metrics_full = pd.concat(metric_list)
    all_metrics_file = scratch_folder / "all_metrics.csv"
    metrics_full.to_csv(all_metrics_file)

    human_labels_unique, human_counts_unique = np.unique(human_labels_full, return_counts=True)
    print(f"Full human labels: {[(l, c) for l, c in zip(human_labels_unique, human_counts_unique)]}")

    # Select metric names based on intersection across sessions
    metric_sets = [set(m.columns) for m in metric_list]
    intersection = set.intersection(*metric_sets)
    all_elements = set.union(*metric_sets)
    left_out = all_elements - intersection
    print(f"Leaving out {left_out} metrics. Using {len(intersection)}")
    metric_names = list(intersection)

    print(f"Training new model")
    trainer = sc.train_model(
        mode="csv", # You can supply a labelled csv file instead of an analyzer
        labels=[human_labels_full],
        metrics_paths=[all_metrics_file],
        folder=results_folder / "allen_noise_neural", # Where to save the model and model_info.json file
        metric_names=metric_names, # Specify which metrics to use for training: by default uses those already calculted
        imputation_strategies=["median"], # Defaults to all
        scaling_techniques=["standard_scaler"], # Defaults to all
        overwrite=True, # Whether or not to overwrite `folder` if it already exists. Default is False.
        search_kwargs={'cv': 3} # Parameters used during the model hyperparameter search
    )
    best_model = trainer.best_pipeline
    label_conversion = trainer.label_conversion
    classes = [label_conversion[k] for k in sorted(label_conversion)]
    model_folder = results_folder / "allen_noise_neural"

    print("Evaluating new model with session-grouped cross-validation")
    metrics_filt = metrics_full.drop(columns=list(left_out))
    expected = best_model.feature_names_in_  # Pipeline exposes this from the first step
    metrics_full_f = _format_metric_dataframe(metrics_filt)
    metrics_full_f = metrics_full_f[expected]  # reorder (and will KeyError if any are missing)
    class_to_int = {v: k for k, v in label_conversion.items()}
    y_full = np.array([class_to_int[l] for l in human_labels_full])
    groups_full = np.concatenate(groups_list)
    n_groups = len(np.unique(groups_full))
    assert len(groups_full) == len(y_full) == len(metrics_full_f)
    # Out-of-fold predictions: each probe is predicted by a model that never saw it.
    # Hyperparameters were tuned by train_model on unit-level splits, so this is still slightly optimistic.
    cv = GroupKFold(n_splits=min(N_CV_FOLDS, n_groups))
    oof_ints = cross_val_predict(clone(best_model), metrics_full_f, y_full, groups=groups_full, cv=cv)
    new_labels_full = np.array([label_conversion[l] for l in oof_ints])

    print("Tuning Bombcell noise thresholds with session-grouped cross-validation")
    default_noise_thresholds = sc.bombcell_get_default_thresholds()["noise"]
    bombcell_default_labels = bombcell_noise_labels(metrics_filt, default_noise_thresholds)
    bombcell_tuned_labels = np.empty(len(human_labels_full), dtype="U10")
    for train_idx, test_idx in cv.split(metrics_filt, groups=groups_full):  # same folds as cross_val_predict
        fold_thresholds, _ = tune_bombcell_noise_thresholds(
            metrics_filt.iloc[train_idx], human_labels_full[train_idx], default_noise_thresholds
        )
        bombcell_tuned_labels[test_idx] = bombcell_noise_labels(metrics_filt.iloc[test_idx], fold_thresholds)
    tuned_noise_thresholds, train_score = tune_bombcell_noise_thresholds(
        metrics_filt, human_labels_full, default_noise_thresholds
    )
    print(f"\tTuned noise thresholds (balanced accuracy on all units {train_score:.3f}): {tuned_noise_thresholds}")
    bombcell_thresholds = sc.bombcell_get_default_thresholds()
    bombcell_thresholds["noise"] = tuned_noise_thresholds
    (results_folder / "bombcell_thresholds.json").write_text(json.dumps(bombcell_thresholds, indent=2))

    known = original_labels_full != "unknown"
    predictions = {
        "original": (human_labels_full[known], original_labels_full[known]),
        "new": (human_labels_full, new_labels_full),
        "bombcell_default": (human_labels_full, bombcell_default_labels),
        "bombcell_tuned": (human_labels_full, bombcell_tuned_labels),
    }

    cv_results = dict(n_probes=n_groups, n_units=len(y_full), n_curators=len(curators_used), n_folds=cv.n_splits,
                      class_counts={l: int(c) for l, c in zip(human_labels_unique, human_counts_unique)})
    for prediction_name, (human, labels) in predictions.items():
        conf_matrix = confusion_matrix(human, labels, labels=classes)
        balanced_accuracy = balanced_accuracy_score(human, labels)
        cv_results[f"balanced_accuracy_{prediction_name}"] = float(balanced_accuracy)
        print(f"\t{prediction_name}: balanced accuracy {balanced_accuracy:.3f} on {len(human)} units")

        fig, ax = plt.subplots()
        ax.imshow(conf_matrix)
        for (index, value) in np.ndenumerate(conf_matrix):
            # index is (row, col) = (human, predicted); annotate expects (x, y)
            ax.annotate(str(value), xy=index[::-1], color="white", fontsize="15")
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('Human Label')
        ax.set_xticks(ticks=range(len(classes)), labels=classes)
        ax.set_yticks(ticks=range(len(classes)), labels=classes)
        ax.set_title(f'Predicted {prediction_name} vs Human Label')
        fig.suptitle(f"Balanced Accuracy: {balanced_accuracy:.3f}")
        fig.savefig(results_folder / f"{prediction_name}.pdf")

    print("Refitting best pipeline on all data")
    best_model.fit(metrics_full_f, y_full)
    dump(best_model, model_folder / "best_model.skops")
    (model_folder / "cv_results.json").write_text(json.dumps(cv_results, indent=2))

    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        from huggingface_hub import HfApi

        print(f"Uploading model to Hugging Face: {HF_REPO_ID}")
        model_card = f"""---
license: mit
library_name: spikeinterface
tags:
- spike-sorting
- curation
- unitrefine
---

# UnitRefine noise vs neural classifier (Allen Institute)

Classifies spike-sorted units as `noise` or `neural` from SpikeInterface quality and template metrics.
Trained on manual curations of Allen Institute ecephys sessions (curators were asked to label noise units only;
unlabeled units are treated as neural).

## How to use

```python
from spikeinterface.curation import model_based_label_units

labels = model_based_label_units(
    sorting_analyzer=sorting_analyzer,
    repo_id="{HF_REPO_ID}",
    trust_model=True,
)
```

## Training data

- Probes: {n_groups}, units: {len(y_full)}, curators: {len(curators_used)}
- Class counts: {cv_results["class_counts"]}
- SpikeInterface version: {si.__version__}

## Performance

Session-grouped {cv.n_splits}-fold cross-validation (no probe in both train and test):

- Balanced accuracy (this model): {cv_results["balanced_accuracy_new"]:.3f}
- Balanced accuracy (previous automated labels): {cv_results["balanced_accuracy_original"]:.3f}

The final model is refit on all units.
"""
        (model_folder / "README.md").write_text(model_card)
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=model_folder,
            repo_id=HF_REPO_ID,
            repo_type="model",
            commit_message=f"Retrain on {n_groups} curated probes ({len(y_full)} units)",
        )
    else:
        print("HF_TOKEN not set: not uploading to Hugging Face")

    print("Done!")

if __name__ == "__main__":
    run()
