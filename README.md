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
   `amplitude_scalings` are also skipped, because `noise_cutoff` cannot be computed for them. Curator emails from old
   data-portal versions are mapped to full names with `CURATOR_NAME_MAP`.
   - **Probe type.** Taken from the analyzer's probe `model_name` (a part number such as `NP2014`). When that is
     empty, which is true for most older runs, it comes from the probe in the DocDB `instrument` whose name matches
     the stream (for example `Neuropixels 2.0 (Multi Shank)`).
   - **Kept probes.** Only `NP1.0` and `NP2.0` probes are kept, where every NP2.0 variant counts as `NP2.0`. Other
     probes (Opto, UHD, NHP) and probes with no known model are skipped.
3. **Gather metrics.** Uses the quality metrics stored on each analyzer. Template metrics are always recomputed with
   the pipeline's parameters, so every probe has the same names and settings. `noise_cutoff` and `noise_ratio` are
   computed when missing. `sd_ratio` needs the recording, so it is not recomputed. Only metrics present for every
   probe are used.
4. **Train UnitRefine.** Calls `spikeinterface.curation.train_model` (random forest, median imputation, standard
   scaling, Bayesian hyperparameter search). The best pipeline is then refit on all units.
5. **Tune Bombcell noise thresholds.** Starting from the SI defaults, adjusts each noise-metric bound (or switches it
   off) to maximize balanced accuracy against the human labels.
6. **Evaluate.** Uses session-grouped cross-validation (`N_CV_FOLDS`, default 5) for both models, so a probe is never
   in both train and test. It compares five labelings against the human labels:

   | Name | Labels |
   |---|---|
   | `unitrefine_default` | Automated labels already on the analyzer (`unitrefine_label` or `decoder_label`) |
   | `unitrefine_tuned` | Retrained UnitRefine model, out-of-fold |
   | `unitrefine_tuned_by_type` | Same folds, but each probe type is predicted by a model trained only on that type. A type with fewer than `MIN_TRAIN_PROBES_PER_TYPE` training probes keeps the `unitrefine_tuned` prediction. Evaluation only: these models are not saved |
   | `bombcell_default` | Bombcell with default noise thresholds |
   | `bombcell_tuned` | Bombcell with tuned noise thresholds, out-of-fold |

7. **Upload** the model folder to Hugging Face with `--upload-model true`.

## Outputs (`results/`)

| File | Content |
|---|---|
| `unitrefine/allen_noise_neural/best_model.skops` | UnitRefine pipeline refit on all units |
| `unitrefine/allen_noise_neural/model_info.json` | Metric parameters, requirements, label conversion |
| `unitrefine/allen_noise_neural/training_data.csv`, `labels.csv` | Training metrics and labels |
| `unitrefine/allen_noise_neural/model_accuracies.csv` | Hyperparameter search results from `train_model` (unit-level split) |
| `unitrefine/allen_noise_neural/cv_results.json` | Unit, probe and curator counts, probes per type, plus grouped-CV accuracy and balanced accuracy for all five labelings |
| `unitrefine/allen_noise_neural/README.md` | Model card (written only when uploading) |
| `bombcell/bombcell_thresholds.json` | Full Bombcell thresholds: tuned `noise` section, default `mua` and `non-somatic` |
| `{unitrefine,bombcell}/<labeling>.pdf` | Confusion matrices vs human labels, one per labeling of that family |
| `{unitrefine,bombcell}/per_curator.pdf` | Per curator: accuracy and balanced accuracy, default (pre) vs tuned (post), and the flipped units (tuned label differs from default) split into fixed (tuned = human) and mismatch (tuned ≠ human). Tick labels show probe and human neural/noise unit counts |
| `{unitrefine,bombcell}/per_probe_type.pdf` | Same per probe type; UnitRefine adds `unitrefine_tuned_by_type` |
| `{unitrefine,bombcell}/units_flipped.json` | Per analyzer S3 path, the units whose tuned (out-of-fold) label differs from the default one, with the human label: `{path: [{unit_id, human, <family>_default, <family>_tuned}, ...]}` |
| `per_curator_results.csv`, `per_probe_type_results.csv` | Per curator or probe type: probe, unit, neural and noise counts, accuracy and balanced accuracy for all five labelings, and flipped / fixed / mismatch counts per family |
| `curation_entries.csv` | Every human curation entry found (curator, date, counts, DocDB probe model) |
| `probes_used.csv` | Every probe used for training after all filters: session, stream, analyzer S3 path, curator, probe model and type, label source, unit/label/noise counts, and flipped / fixed / mismatch counts per family |
| `units.json` | Every unit with its probe, curator, probe type, and the human and five automated labels: the input of `plot_results.py` |

The model folder is `allen_noise_neural[_<suffix>]_<YYYY-MM-DD>/`, with the run date.

The cross-validated scores in `cv_results.json` are the ones to quote. The Bombcell score printed for all units, and
the scores in `model_accuracies.csv`, are optimistic.

## Running

On Code Ocean, use **Reproducible Run**. No data assets need to be attached. Locally:

```bash
cd code
python run_capsule.py [--model-suffix v2] [--upload-model true]
```

`run_capsule.py` ends by calling `plot_results.py`. To redo only the plots and summary tables from an existing
`results/units.json` (no DocDB, S3 or training needed):

```bash
cd code
python plot_results.py [--results-folder ../results]
```

For a run made before `units.json` existed, `rebuild_units.py` rebuilds it from `probes_used.csv`, the model folder
(`training_data.csv`, `labels.csv`, `best_model.skops`) and the analyzers on S3 (lazily loaded, for the
`unitrefine_label` / `decoder_label` default labels), then calls `plot_results.py`. Human, `unitrefine_default` and
Bombcell labels are exact; the out-of-fold UnitRefine predictions are refit, and the model has no fixed seed, so
they can differ slightly from the original run:

```bash
cd code
python rebuild_units.py [--results-folder ../results] [--model-folder ../results/allen_noise_neural_...]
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

### Inspecting flipped units

`code/view_flipped_units.py` opens [spikeinterface-gui](https://github.com/SpikeInterface/spikeinterface-gui) on the
units in `results/unitrefine/units_flipped.json` (or the Bombcell one with `--flipped-file`) (needs `pip install spikeinterface-gui` and access to the AIND S3 buckets):

```bash
cd code
python view_flipped_units.py                       # list probes with flipped units
python view_flipped_units.py --probe 3 --mode web  # open probe 3 (index or S3 path); --mode desktop|web
```

It loads that analyzer, keeps only the flipped units, and adds `human`, `<family>_default` and `<family>_tuned`
as columns in the unit table. A `fixed_by_retrain` column is `True` when the retrained label now matches the
curator, and `False` when the retrain broke a label the old model had right.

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
| `MIN_TRAIN_PROBES_PER_TYPE` | `4` | Minimum training probes of a type to fit a per-type model in a fold |
| `CURATOR_NAME_MAP` | see code | Curator email (part before `@`) to full name |

## Caveats

- Units without a manual label are treated as `neural`. This is only valid because curators labeled noise units and
  could not see any prefilled automated labels.
- Hyperparameters for UnitRefine are still selected on unit-level splits, so the grouped-CV score is slightly
  optimistic.
- With few curated probes, the tuned Bombcell thresholds can overfit. Check `bombcell_tuned` against
  `bombcell_default` before adopting them.
