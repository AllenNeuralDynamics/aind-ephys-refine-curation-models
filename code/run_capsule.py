import argparse
from datetime import date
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
from spikeinterface.metrics.quality import compute_noise_cutoffs
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from skops.io import dump
import matplotlib.pyplot as plt

from aind_data_access_api.document_db import MetadataDbClient

from utils import (
    get_all_ecephys_derived,
    list_postprocessed_zarr_folders,
    bombcell_noise_labels,
    tune_bombcell_noise_thresholds,
    get_probe_model,
    probe_family,
)


warnings.filterwarnings("ignore", message=".*older version of spikeinterface.*")


API_GATEWAY_HOST = "api.allenneuraldynamics.org"
DATABASE = "metadata_index"
COLLECTION = "data_assets"

HF_REPO_ID = "AllenInstitute/UnitRefine_noise_neural_classifier"
N_CV_FOLDS = 5

# TODO: noise-neural versus mua-sua

# Old data-portal versions stored the curator's email: map the part before "@" to the full name
CURATOR_NAME_MAP = {
    "joshs": "Josh Siegle",
    "ethan.mcbride": "Ethan McBride",
    "severined": "Severine Durand"
}


def curator_name(curator):
    if curator and "@" in curator:
        return CURATOR_NAME_MAP.get(curator.split("@")[0], curator)
    return curator


data_folder = Path("../data")
scratch_folder = Path("../scratch")
results_folder = Path("../results")

MIN_LABELS_FRACTION = 0.1
MAX_ORIGINAL_NOISE_FRACTION = 0.8  # probes whose automated labels are mostly noise are bad sessions: skipped
MIN_TRAIN_PROBES_PER_TYPE = 4  # per-probe-type models are only trained with at least this many training probes

parser = argparse.ArgumentParser(description="Retrain UnitRefine and Bombcell curation models from manual curations")
parser.add_argument(
    "--model-suffix", default="",
    help="Suffix for the model folder and Hugging Face repo, always followed by the current date, e.g. 'v2' -> "
    f"allen_noise_neural_v2_YYYY-MM-DD and {HF_REPO_ID}_v2_YYYY-MM-DD. Default: only the date",
)
parser.add_argument(
    "--upload-model", default="false", type=str.lower, choices=["true", "false"],
    help="Whether to upload the model to Hugging Face (needs the HF_TOKEN environment variable). Default: false",
)


def run() -> None:
    args = parser.parse_args()
    suffix = (f"_{args.model_suffix}" if args.model_suffix else "") + f"_{date.today().isoformat()}"
    model_folder = results_folder / f"allen_noise_neural{suffix}"
    hf_repo_id = f"{HF_REPO_ID}{suffix}"
    upload_model = args.upload_model == "true"
    hf_token = os.getenv("HF_TOKEN")
    if upload_model and not hf_token:
        raise ValueError("--upload-model true needs the HF_TOKEN environment variable")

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
                docdb_probe_model = get_probe_model(r, stream)
                print(f"Found curation for: {session} - stream: {stream} - DocDB probe model: {docdb_probe_model}")
                latest_curation = history[-1]
                latest_value_dict = json.loads(c["value"][-1])
                manual_labels = latest_value_dict.get("manual_labels")
                removed = latest_value_dict.get("removed")
                merges = latest_value_dict.get("merges")
                splits = latest_value_dict.get("splits")

                print(f"\tLatest curation from: {latest_curation['curator']} on {latest_curation['timestamp']}")
                print(f"\tLatest value: # labels {len(manual_labels)} -- # removed {len(removed)} -- # merges {len(merges)} -- # splits {len(splits)}")
                d = dict(session_name=session, curation_name=c["name"], stream=stream, curation=latest_value_dict, location=r["location"], curator=curator_name(latest_curation["curator"]), docdb_probe_model=docdb_probe_model)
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
                        curator=curator_name(entry.get("curator")),
                        docdb_probe_model=docdb_probe_model,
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
    curators_list = []
    probe_types_list = []
    paths_list = []
    unit_ids_list = []  # flat list of native unit ids (int or str), kept as-is for units_flipped.json
    probes_used_rows = []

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
            if not (analyzer.has_extension("spike_amplitudes") or analyzer.has_extension("amplitude_scalings")):
                # noise_cutoff needs amplitudes: without them the metric would be dropped for every probe
                print("\t\tSkipping - no spike_amplitudes/amplitude_scalings")
                continue
            # analyzer model_name is often empty (older runs, ND_Ephys.5 DocDB entries lack probes): fall back to DocDB
            probe_model = analyzer.get_probegroup().probes[0].model_name or p["docdb_probe_model"]
            probe_type = probe_family(probe_model)
            if probe_type is None:
                print(f"\t\tSkipping - probe model {probe_model} is not Neuropixels 1.0/2.0")
                continue
            print(f"\t\tProbe: {probe_model} -> {probe_type}")
            property_keys = analyzer.get_sorting_property_keys()
            default_label_source = next((k for k in ("unitrefine_label", "decoder_label") if k in property_keys), None)
            if default_label_source is not None:
                original_labels = analyzer.get_sorting_property(default_label_source).astype("U10")
                original_labels[original_labels != "noise"] = "neural"
            else:
                print(f"Unit refine labels not found", analyzer.get_sorting_property_keys())
                original_labels = np.array(["unknown"] * analyzer.get_num_units(), dtype="U10")
            noise_fraction = np.mean(original_labels == "noise")
            if noise_fraction >= MAX_ORIGINAL_NOISE_FRACTION:
                print(f"\t\tSkipping - bad session: {noise_fraction:.0%} of units have automated noise labels")
                continue
            original_label_list.append(original_labels)

            # Always recompute, so every probe has the same template metrics (names and params) as the pipeline:
            # params match aind-ephys-pipeline default_params.json (upsampling_factor=10 is the SI default)
            print("\t\tRecomputing template_metrics")
            analyzer.compute(
                "template_metrics", include_multi_channel_metrics=True, delete_existing_metrics=True, save=False
            )
            metrics = analyzer.get_metrics_extension_data()
            if "noise_cutoff" not in metrics.columns:
                # standalone function: analyzer.compute("quality_metrics") re-reads old metrics by name and can break
                # on old analyzers. SI defaults match the pipeline params. sd_ratio needs the recording: skipped.
                print("\t\tComputing noise_cutoff")
                noise_cutoffs = compute_noise_cutoffs(analyzer)
                metrics["noise_cutoff"] = pd.Series(noise_cutoffs.noise_cutoff)
                metrics["noise_ratio"] = pd.Series(noise_cutoffs.noise_ratio)
            metric_list.append(metrics)
            probe_key = f"{session_name}_{stream}"
            groups_list.append([probe_key] * len(metrics))
            paths_list.append([postprocessed_folder] * len(metrics))
            unit_ids_list.extend(analyzer.unit_ids.tolist())
            curators_list.append([curator] * len(metrics))
            probe_types_list.append([probe_type] * len(metrics))

            labels = ["neural"] * analyzer.get_num_units()
            for label_entry in p["curation"]["manual_labels"]:
                unit_id = label_entry["unit_id"]
                quality_label = label_entry["labels"]["quality"]
                unit_index = analyzer.sorting.id_to_index(unit_id)
                if quality_label[0] == "noise":
                    labels[unit_index] = "noise"
            labels_list.append(labels)
            probes_used_rows.append(dict(
                probe=probe_key, session_name=session_name, stream=stream, path=postprocessed_folder, curator=curator,
                probe_model=probe_model, probe_type=probe_type, default_label_source=default_label_source,
                n_units=len(labels), n_manual_labels=num_labels, n_noise_human=labels.count("noise"),
                n_noise_unitrefine_default=int(np.sum(original_labels == "noise")),
            ))
            labels_unique, counts_unique = np.unique(labels, return_counts=True)
            print(f"\t\tLabels: {[(l, c) for l, c in zip(labels_unique, counts_unique)]}")
    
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
        folder=model_folder, # Where to save the model and model_info.json file
        metric_names=metric_names, # Specify which metrics to use for training: by default uses those already calculted
        imputation_strategies=["median"], # Defaults to all
        scaling_techniques=["standard_scaler"], # Defaults to all
        overwrite=True, # Whether or not to overwrite `folder` if it already exists. Default is False.
        search_kwargs={'cv': 3} # Parameters used during the model hyperparameter search
    )
    best_model = trainer.best_pipeline
    label_conversion = trainer.label_conversion
    classes = [label_conversion[k] for k in sorted(label_conversion)]

    print("Evaluating new model with session-grouped cross-validation")
    metrics_filt = metrics_full.drop(columns=list(left_out))
    expected = best_model.feature_names_in_  # Pipeline exposes this from the first step
    metrics_full_f = _format_metric_dataframe(metrics_filt)
    metrics_full_f = metrics_full_f[expected]  # reorder (and will KeyError if any are missing)
    class_to_int = {v: k for k, v in label_conversion.items()}
    y_full = np.array([class_to_int[l] for l in human_labels_full])
    groups_full = np.concatenate(groups_list)
    curators_full = np.concatenate(curators_list)
    probe_types_full = np.concatenate(probe_types_list)
    n_groups = len(np.unique(groups_full))
    assert len(groups_full) == len(y_full) == len(metrics_full_f)
    # Out-of-fold predictions: each probe is predicted by a model that never saw it.
    # Hyperparameters were tuned by train_model on unit-level splits, so this is still slightly optimistic.
    cv = GroupKFold(n_splits=min(N_CV_FOLDS, n_groups))
    oof_ints = cross_val_predict(clone(best_model), metrics_full_f, y_full, groups=groups_full, cv=cv)
    new_labels_full = np.array([label_conversion[l] for l in oof_ints])

    print("Evaluating probe-type-specific models on the same folds")
    new_by_type_labels = new_labels_full.copy()  # types with too few training probes keep the global prediction
    by_type_model = np.zeros(len(y_full), dtype=bool)
    for train_idx, test_idx in cv.split(metrics_full_f, groups=groups_full):
        for probe_type in np.unique(probe_types_full[test_idx]):
            tr = train_idx[probe_types_full[train_idx] == probe_type]
            te = test_idx[probe_types_full[test_idx] == probe_type]
            if len(np.unique(groups_full[tr])) < MIN_TRAIN_PROBES_PER_TYPE:
                continue
            type_model = clone(best_model).fit(metrics_full_f.iloc[tr], y_full[tr])
            new_by_type_labels[te] = [label_conversion[l] for l in type_model.predict(metrics_full_f.iloc[te])]
            by_type_model[te] = True
    print(f"\t{by_type_model.sum()}/{len(y_full)} units predicted by a probe-type-specific model")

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
        "unitrefine_default": (human_labels_full[known], original_labels_full[known]),
        "unitrefine_tuned": (human_labels_full, new_labels_full),
        "unitrefine_tuned_by_type": (human_labels_full, new_by_type_labels),
        "bombcell_default": (human_labels_full, bombcell_default_labels),
        "bombcell_tuned": (human_labels_full, bombcell_tuned_labels),
    }

    cv_results = dict(n_probes=n_groups, n_units=len(y_full), n_curators=len(np.unique(curators_full)), n_folds=cv.n_splits,
                      class_counts={l: int(c) for l, c in zip(human_labels_unique, human_counts_unique)},
                      probe_type_counts={t: len(np.unique(groups_full[probe_types_full == t])) for t in np.unique(probe_types_full)},
                      n_units_by_type_model=int(by_type_model.sum()))
    for prediction_name, (human, labels) in predictions.items():
        conf_matrix = confusion_matrix(human, labels, labels=classes)
        balanced_accuracy = balanced_accuracy_score(human, labels)
        accuracy = accuracy_score(human, labels)
        cv_results[f"balanced_accuracy_{prediction_name}"] = float(balanced_accuracy)
        cv_results[f"accuracy_{prediction_name}"] = float(accuracy)
        print(f"\t{prediction_name}: balanced accuracy {balanced_accuracy:.3f} - accuracy {accuracy:.3f} on {len(human)} units")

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
        fig.suptitle(f"Balanced Accuracy: {balanced_accuracy:.3f} - Accuracy: {accuracy:.3f}")
        fig.savefig(results_folder / f"{prediction_name}.pdf")

    # Per-curator and per-probe-type scores
    units_df = pd.DataFrame(dict(
        curator=curators_full, probe_type=probe_types_full, probe=groups_full, path=np.concatenate(paths_list),
        unit_id=unit_ids_list, human=human_labels_full,
        unitrefine_default=original_labels_full, unitrefine_tuned=new_labels_full,
        unitrefine_tuned_by_type=new_by_type_labels, bombcell_default=bombcell_default_labels,
        bombcell_tuned=bombcell_tuned_labels,
    ))
    # pre (default) vs post (tuned) bars; colors from the dataviz palette (CVD-validated)
    plot_names = {
        "unitrefine_default": "pre (default)",
        "unitrefine_tuned": "post (tuned)",
        "unitrefine_tuned_by_type": "post (tuned per probe type)",
    }
    plot_colors = ["#257de0", "#f47230", "#00b894"]
    plot_labelings = {
        "curator": ["unitrefine_default", "unitrefine_tuned"],
        "probe_type": ["unitrefine_default", "unitrefine_tuned", "unitrefine_tuned_by_type"],
    }
    for key, labelings in plot_labelings.items():
        group_rows = []
        for group, df in units_df.groupby(key):
            row = {key: group, "n_probes": df["probe"].nunique(), "n_units": len(df), "n_noise": int((df["human"] == "noise").sum())}
            for prediction_name in predictions:
                df_known = df[df[prediction_name] != "unknown"]
                if len(df_known) == 0:
                    row[f"accuracy_{prediction_name}"] = row[f"balanced_accuracy_{prediction_name}"] = np.nan
                    continue
                row[f"accuracy_{prediction_name}"] = accuracy_score(df_known["human"], df_known[prediction_name])
                row[f"balanced_accuracy_{prediction_name}"] = balanced_accuracy_score(df_known["human"], df_known[prediction_name])
            group_rows.append(row)
        group_df = pd.DataFrame(group_rows).set_index(key)
        group_df.to_csv(results_folder / f"per_{key}_results.csv", float_format="%.4f")
        print(group_df.to_string(float_format="%.3f"))

        fig, axs = plt.subplots(nrows=2, sharex=True, figsize=(max(6, len(group_df) * len(labelings) / 2), 7))
        tick_labels = [f"{g}\n({n} probes)" for g, n in zip(group_df.index, group_df["n_probes"])]
        for ax, score in zip(axs, ["accuracy", "balanced_accuracy"]):
            plot_df = group_df[[f"{score}_{l}" for l in labelings]].set_axis([plot_names[l] for l in labelings], axis=1)
            plot_df.plot.bar(ax=ax, color=plot_colors[:len(labelings)], width=0.7, edgecolor="white", linewidth=1, legend=False)
            ax.set_ylabel(score.replace("_", " "))
            ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#e0e0e0", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axs[-1].set_xticks(range(len(group_df)), tick_labels, rotation=45, ha="right")
        axs[-1].set_xlabel("")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=len(labelings), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(results_folder / f"per_{key}.pdf")

    # Units whose out-of-fold tuned prediction differs from the existing automated label (units without one are skipped)
    flipped = (units_df["unitrefine_default"] != "unknown") & (units_df["unitrefine_default"] != units_df["unitrefine_tuned"])
    flipped_correct = flipped & (units_df["unitrefine_tuned"] == units_df["human"])
    probes_used_df = pd.DataFrame(probes_used_rows).set_index("probe")
    probes_used_df["n_flipped"] = flipped.groupby(units_df["probe"]).sum()
    probes_used_df["n_flipped_to_human"] = flipped_correct.groupby(units_df["probe"]).sum()
    probes_used_df.to_csv(results_folder / "probes_used.csv")
    units_flipped = {
        path: df[["unit_id", "human", "unitrefine_default", "unitrefine_tuned"]].to_dict(orient="records")
        for path, df in units_df[flipped].groupby("path")
    }
    (results_folder / "units_flipped.json").write_text(json.dumps(units_flipped, indent=2))
    print(f"{flipped.sum()} units flipped from unitrefine_default to unitrefine_tuned ({flipped_correct.sum()} now match the human label)")

    print("Refitting best pipeline on all data")
    best_model.fit(metrics_full_f, y_full)
    dump(best_model, model_folder / "best_model.skops")
    (model_folder / "cv_results.json").write_text(json.dumps(cv_results, indent=2))

    if upload_model:
        from huggingface_hub import HfApi

        print(f"Uploading model to Hugging Face: {hf_repo_id}")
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
    repo_id="{hf_repo_id}",
    trust_model=True,
)
```

## Training data

- Probes: {n_groups}, units: {len(y_full)}, curators: {cv_results["n_curators"]}
- Class counts: {cv_results["class_counts"]}
- SpikeInterface version: {si.__version__}

## Performance

Session-grouped {cv.n_splits}-fold cross-validation (no probe in both train and test):

- Balanced accuracy (this model): {cv_results["balanced_accuracy_unitrefine_tuned"]:.3f}
- Balanced accuracy (previous automated labels): {cv_results["balanced_accuracy_unitrefine_default"]:.3f}
- Accuracy (this model): {cv_results["accuracy_unitrefine_tuned"]:.3f}
- Accuracy (previous automated labels): {cv_results["accuracy_unitrefine_default"]:.3f}

The final model is refit on all units.
"""
        (model_folder / "README.md").write_text(model_card)
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=model_folder,
            repo_id=hf_repo_id,
            repo_type="model",
            commit_message=f"Retrain on {n_groups} curated probes ({len(y_full)} units)",
        )
    else:
        print("--upload-model false: not uploading to Hugging Face")

    print("Done!")

if __name__ == "__main__":
    run()
