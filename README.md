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
   so `removed`, `merges` and `splits` are ignored. Probes are skipped when fewer than 10% of units are labeled
   (`MIN_LABELS_FRACTION`), or when 80% or more of the existing automated labels are `noise`
   (`MAX_ORIGINAL_NOISE_FRACTION`), since those are bad sessions. Probes without `spike_amplitudes` or
   `amplitude_scalings` are also skipped, because `noise_cutoff` cannot be computed for them. Curator emails from old data-portal versions are
   mapped to full names with `CURATOR_NAME_MAP`.
3. **Gather metrics.** Uses the quality metrics stored on each analyzer. Template metrics are always recomputed with
   the pipeline's parameters, so every probe has the same names and settings. `noise_cutoff` and `noise_ratio` are
   computed when missing. `sd_ratio` needs the recording, so it is not recomputed. Only metrics present for every
   probe are used.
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

7. **Upload** the model folder to Hugging Face with `--upload-model true`.

## Outputs (`results/`)

| File | Content |
|---|---|
| `allen_noise_neural/best_model.skops` | UnitRefine pipeline refit on all units |
| `allen_noise_neural/model_info.json` | Metric parameters, requirements, label conversion |
| `allen_noise_neural/training_data.csv`, `labels.csv` | Training metrics and labels |
| `allen_noise_neural/model_accuracies.csv` | Hyperparameter search results from `train_model` (unit-level split) |
| `allen_noise_neural/cv_results.json` | Unit, probe and curator counts, plus grouped-CV accuracy and balanced accuracy for all four labelings |
| `allen_noise_neural/README.md` | Model card (written only when uploading) |
| `bombcell_thresholds.json` | Full Bombcell thresholds: tuned `noise` section, default `mua` and `non-somatic` |
| `{original,new,bombcell_default,bombcell_tuned}.pdf` | Confusion matrices vs human labels |
| `per_curator_results.csv` | Per curator: probe, unit and noise counts, plus accuracy and balanced accuracy for all four labelings |
| `per_curator.pdf` | Accuracy and balanced accuracy per curator, `original` (pre) vs `new` (post) |
| `curation_entries.csv` | Every human curation entry found (curator, date, counts) |

The model folder is `allen_noise_neural[_<suffix>]_<YYYY-MM-DD>/`, with the run date.

The cross-validated scores in `cv_results.json` are the ones to quote. The Bombcell score printed for all units, and
the scores in `model_accuracies.csv`, are optimistic.

## Running

On Code Ocean, use **Reproducible Run**. No data assets need to be attached. Locally:

```bash
cd code
python run_capsule.py [--model-suffix v2] [--upload-model true]
```

| Argument | Default | Meaning |
|---|---|---|
| `--model-suffix` | none | Appended as `_<suffix>` to the model folder and the Hugging Face repo name, followed by `_<YYYY-MM-DD>` (the run date, always added) |
| `--upload-model` | `false` | `true` uploads the model folder to Hugging Face (needs `HF_TOKEN`) |

Running locally needs network access to `api.allenneuraldynamics.org` and to the AIND S3 buckets.

### Hugging Face upload

Add a Code Ocean secret that exposes `HF_TOKEN` as an environment variable. The token needs write access to the
`AllenInstitute` organization. With `--upload-model true`, the run creates or updates the **public** repo
`AllenInstitute/UnitRefine_noise_neural_classifier[_<suffix>]_<YYYY-MM-DD>`, so each run date gets its own repo. It
uploads the whole model folder, including the training metrics and labels. The run stops at the start if
`--upload-model true` is given without `HF_TOKEN`.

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
| `HF_REPO_ID` | `AllenInstitute/UnitRefine_noise_neural_classifier` | Upload target (before `--model-suffix`) |
| `N_CV_FOLDS` | `5` | Folds for session-grouped cross-validation |
| `MIN_LABELS_FRACTION` | `0.1` | Minimum fraction of labeled units for a probe to be used |
| `MAX_ORIGINAL_NOISE_FRACTION` | `0.8` | Probes with at least this fraction of automated `noise` labels are skipped |
| `CURATOR_NAME_MAP` | see code | Curator email (part before `@`) to full name |

## Caveats

- Units without a manual label are treated as `neural`. This is only valid because curators labeled noise units and
  could not see any prefilled automated labels.
- Hyperparameters for UnitRefine are still selected on unit-level splits, so the grouped-CV score is slightly
  optimistic.
- With few curated probes, the tuned Bombcell thresholds can overfit. Check `bombcell_tuned` against
  `bombcell_default` before adopting them.
