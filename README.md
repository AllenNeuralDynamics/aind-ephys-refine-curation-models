# aind-ephys-refine-curation-models

Retrains automated spike-sorting curation models from the manual curations that scientists save in DocDB:

- a **UnitRefine** classifier (noise vs neural), optionally uploaded to Hugging Face
- tuned **Bombcell** noise thresholds

Both are scored on held-out probes and compared against the automated labels that are already in use.

## What it does

1. **Collect curations.** Queries DocDB for derived ecephys `sorted` assets and reads the `Sorting Curation` QC
   metrics. For each probe, it keeps the latest curation entry that a person made.
2. **Build labels.** Loads each probe's postprocessed analyzer from S3 (anonymous access). Units a curator labeled
   `noise` become `noise`, and every other unit becomes `neural`. Curators were asked to label only noise units,
   so `removed`, `merges` and `splits` are ignored. Probes where fewer than 10% of units are labeled
   (`MIN_LABELS_FRACTION`) are skipped.
3. **Gather metrics.** Uses the quality and template metrics from each analyzer, recomputing template metrics when
   they are outdated. Old metric names (SI < 0.103.2) are renamed to the current ones. Only metrics present for
   every probe are used.
4. **Train UnitRefine.** Calls `spikeinterface.curation.train_model` (random forest, median imputation, standard
   scaling, Bayesian hyperparameter search). The best pipeline is then refit on all units.
5. **Tune Bombcell noise thresholds.** Starting from the SI defaults, adjusts each noise-metric bound (or switches it
   off) to maximize balanced accuracy against the human labels.
6. **Evaluate.** Uses session-grouped cross-validation (`N_CV_FOLDS`, default 5) for both models, so a probe is never
   in both train and test. It compares four labelings against the human labels:

   | Name | Labels |
   |---|---|
   | `original` | Automated labels already on the analyzer (`unitrefine_label` or `decoder_label`) |
   | `new` | Retrained UnitRefine model, out-of-fold |
   | `bombcell_default` | Bombcell with default noise thresholds |
   | `bombcell_tuned` | Bombcell with tuned noise thresholds, out-of-fold |

7. **Upload** the model folder to Hugging Face if `HF_TOKEN` is set.

## Outputs (`results/`)

| File | Content |
|---|---|
| `allen_noise_neural/best_model.skops` | UnitRefine pipeline refit on all units |
| `allen_noise_neural/model_info.json` | Metric parameters, requirements, label conversion |
| `allen_noise_neural/training_data.csv`, `labels.csv` | Training metrics and labels |
| `allen_noise_neural/model_accuracies.csv` | Hyperparameter search results from `train_model` (unit-level split) |
| `allen_noise_neural/cv_results.json` | Unit, probe and curator counts, plus grouped-CV balanced accuracy for all four labelings |
| `allen_noise_neural/README.md` | Model card (written only when uploading) |
| `bombcell_thresholds.json` | Full Bombcell thresholds: tuned `noise` section, default `mua` and `non-somatic` |
| `{original,new,bombcell_default,bombcell_tuned}.pdf` | Confusion matrices vs human labels |
| `curation_entries.csv` | Every human curation entry found (curator, date, counts) |

The cross-validated scores in `cv_results.json` are the ones to quote. The Bombcell score printed for all units, and
the scores in `model_accuracies.csv`, are optimistic.

## Running

On Code Ocean, use **Reproducible Run**. No data assets need to be attached. Locally:

```bash
cd code
python run_capsule.py
```

Running locally needs network access to `api.allenneuraldynamics.org` and to the AIND S3 buckets.

### Hugging Face upload

Add a Code Ocean secret that exposes `HF_TOKEN` as an environment variable. The token needs write access to the
`AllenInstitute` organization. When `HF_TOKEN` is set, the run creates or updates the **public** repo
[`AllenInstitute/UnitRefine_noise_neural_classifier`](https://huggingface.co/AllenInstitute/UnitRefine_noise_neural_classifier)
and uploads the whole model folder, including the training metrics and labels. Without the token, the upload is
skipped.

## Using the results

```python
import spikeinterface.curation as sc

# UnitRefine model
labels = sc.model_based_label_units(
    sorting_analyzer=analyzer,
    repo_id="AllenInstitute/UnitRefine_noise_neural_classifier",
    trust_model=True,
)

# Tuned Bombcell thresholds
labels = sc.bombcell_label_units(analyzer, thresholds="bombcell_thresholds.json")
```

## Settings

These are constants at the top of `code/run_capsule.py`:

| Constant | Default | Meaning |
|---|---|---|
| `HF_REPO_ID` | `AllenInstitute/UnitRefine_noise_neural_classifier` | Upload target |
| `N_CV_FOLDS` | `5` | Folds for session-grouped cross-validation |
| `MIN_LABELS_FRACTION` | `0.1` | Minimum fraction of labeled units for a probe to be used |

## Caveats

- Units without a manual label are treated as `neural`. This is only valid because curators labeled noise units and
  could not see any prefilled automated labels.
- Hyperparameters for UnitRefine are still selected on unit-level splits, so the grouped-CV score is slightly
  optimistic.
- With few curated probes, the tuned Bombcell thresholds can overfit. Check `bombcell_tuned` against
  `bombcell_default` before adopting them.
