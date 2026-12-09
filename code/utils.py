import copy

import boto3
import numpy as np
from botocore import UNSIGNED
from botocore.config import Config


def list_postprocessed_zarr_folders(location):
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

    if location.startswith("s3://"):
        location_no_s3 = location[len("s3://"):]
    else:
        location_no_s3 = location
    loc_split = location_no_s3.split("/")
    bucket = loc_split[0]
    session = "/".join(loc_split[1:])
    if session[-1] == "/":
        session = session[:-1]

    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(
        Bucket=bucket,
        Prefix=f"{session}/postprocessed/",
        Delimiter="/",
    )
    zarr_folders = []
    for page in pages:
        for prefix in page.get("CommonPrefixes", []):
            prefix_str = prefix["Prefix"]
            if prefix_str.endswith(".zarr/") or prefix_str.endswith(".zarr/"):
                zarr_folders.append(f"s3://{bucket}/{prefix_str}")
    return zarr_folders


def get_all_ecephys_derived(
    client, additional_includes_in_name: str | None = None, version: str = "v2"
) -> list[dict]:
    """Get a limited set of all records from the database.

    Returns
    -------
    list[dict]
        List of records, limited to 50 entries.
    additional_includes_in_name : str, optional
        Comma-separated list of additional fields to include in the results, by default None
    """
    filter_query = {
        "$or": [
            {"data_description.modality.abbreviation": "ecephys"},
            {"data_description.modalities.abbreviation": "ecephys"},
        ],
        "data_description.data_level": "derived",
    }
    responses = client.retrieve_docdb_records(
        filter_query=filter_query,
    )
    responses_filt = []
    if additional_includes_in_name:
        additional_fields = [field.strip() for field in additional_includes_in_name.split(",")]
        for record in responses:
            for field in additional_fields:
                if field in record["name"]:
                    responses_filt.append(record)
    else:
        responses_filt = responses
    return responses_filt


NP1_PART_NUMBERS = {"NP1000", "NP1001", "PRB_1_4_0480_1", "PRB_1_4_0480_1_C", "PRB_1_2_0480_2"}


def probe_family(model):
    """'NP1.0' or 'NP2.0' from a DocDB probe_model or a probeinterface part number. None for any other probe."""
    if model is None:
        return None
    if model.startswith("Neuropixels 1.0") or model in NP1_PART_NUMBERS:
        return "NP1.0"
    # NP20xx: single shank (NP2000/3/4), multi shank (NP2010/13/14) and quad base (NP2020/21)
    if model.startswith(("Neuropixels 2.0", "NP20", "PRB2_")):
        return "NP2.0"
    return None


def get_probe_model(record, stream):
    """Probe model from the DocDB instrument for the probe whose name (case/space-insensitive) is in `stream`."""
    stream = stream.replace(" ", "").lower()
    for component in (record.get("instrument") or {}).get("components", []):
        for probe in component.get("probes") or []:
            name = (probe.get("name") or "").replace(" ", "").lower()
            if probe.get("object_type") == "Ephys probe" and name and name in stream:
                return probe.get("probe_model")
    return None


def bombcell_noise_labels(metrics, noise_thresholds):
    """Label units "noise"/"neural" with only the Bombcell noise section (missing metrics are skipped)."""
    from spikeinterface.curation import bombcell_label_units

    noise_thresholds = {m: t for m, t in noise_thresholds.items() if m in metrics.columns}
    labels = bombcell_label_units(
        external_metrics=metrics.reset_index(drop=True), thresholds={"noise": noise_thresholds}
    )["bombcell_label"].to_numpy()
    return np.where(labels == "noise", "noise", "neural")


def tune_bombcell_noise_thresholds(metrics, human_labels, start_thresholds, n_candidates=20, n_passes=3):
    """Coordinate descent on each "greater"/"less" bound, maximizing balanced accuracy vs human labels.

    Candidates are quantiles of each metric, plus None (bound disabled). Starts from (and on ties keeps)
    `start_thresholds`. Returns (thresholds, balanced_accuracy).
    """
    from sklearn.metrics import balanced_accuracy_score

    thresholds = {m: dict(t) for m, t in start_thresholds.items() if m in metrics.columns}

    def score(t):
        return balanced_accuracy_score(human_labels, bombcell_noise_labels(metrics, t))

    best = score(thresholds)
    for _ in range(n_passes):
        improved = False
        for metric in thresholds:
            values = metrics[metric].to_numpy(dtype=float)
            if thresholds[metric].get("abs", False):
                values = np.abs(values)
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue
            quantiles = np.unique(np.quantile(values, np.linspace(0, 1, n_candidates)))
            candidates = [float(q) for q in quantiles] + [None]
            for side in ("greater", "less"):
                for candidate in candidates:
                    trial = copy.deepcopy(thresholds)
                    trial[metric][side] = candidate
                    trial_score = score(trial)
                    if trial_score > best:
                        best, thresholds, improved = trial_score, trial, True
        if not improved:
            break
    return thresholds, best
