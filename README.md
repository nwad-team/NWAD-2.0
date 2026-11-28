# NWAD-2.0

An open-set network intrusion detection pipeline based on the UNSW-NB15 dataset. The main workflow prepares reproducible data splits, trains a known-class MLP, calibrates rejection thresholds using validation data, and evaluates the frozen protocol on the held-out test split.

## Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/oscrjz/NWAD-2.0.git
cd NWAD-2.0
python -m venv .venv
```

Activate it:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch is used for model training and inference. For a CUDA-enabled installation, follow the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose the build for your system.

## Dataset and preprocessing

The project uses the UNSW-NB15 dataset, created by Nour Moustafa and collaborators. The dataset files for this project are available from [Nour Moustafa's UNSW-NB15 OneDrive folder](https://unsw-my.sharepoint.com/personal/z5025758_ad_unsw_edu_au/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fz5025758%5Fad_unsw%5Fedu%5Fau%2FDocuments%2FUNSW%2DNB15%20dataset&ga=1). Access to the shared folder may depend on the owner's sharing settings.

After cloning the repository, download the four raw CSV files and place them in `datasets/raw/`, using these exact names:

```text
datasets/raw/
  UNSW-NB15_1.csv
  UNSW-NB15_2.csv
  UNSW-NB15_3.csv
  UNSW-NB15_4.csv
```

If the folder does not exist, create it first (`mkdir datasets/raw`). Then run the repository's preprocessing entry point from the project root:

```bash
python preprocessing_data.py
```

`preprocessing_data.py` loads and cleans the four raw files, normalizes attack-category names, prints the cleaned class counts, and creates `datasets/processed/config_A/` and `datasets/processed/config_C/`. Each configuration has `without_smote/` and `with_smote/` variants, each containing `train.csv`, `validation.csv`, `test.csv`, and `metadata.json`. The metadata records the sample count for every class in every split. SMOTENC is applied to training data only. This is the script that generates the processed datasets and splits used by the training commands below; notebooks are not needed to prepare them.

The split protocol reserves DoS as a pseudo-unknown class: it is excluded from training and appears in validation and test. Other unknown attack categories are held for test. Do not use the test split to select the model or calibrate rejection thresholds.

## Feature sets and configurations

The training and evaluation scripts support four dataset choices:

- `A` and `A-Smote`: Configuration A, with or without SMOTENC training data.
- `C` and `C-Smote`: Configuration C, with or without SMOTENC training data.

The model's known classes are configuration-specific. Available feature sets are:

- `behavioral` (default): selected flow-behavior features.
- `shortcut`: protocol, service, port, and state features for shortcut-learning analysis.
- `combined`: both feature groups.

Use the same dataset configuration and feature set throughout an experiment. Training saves these settings with the checkpoint; downstream scripts load the experiment configuration.

## Workflow

### 1. Train and select a model

For example:

```bash
python train.py --dataset A --feature-set behavioral --loss ce --experiment-name A-CrossEntropy --no-show
```

The default MLP takes 37 behavioral features after preprocessing, passes them through hidden layers of 512, 256, 128, and 64 units, and produces a 32-dimensional embedding followed by a classifier with five outputs. Each hidden layer uses BatchNorm, ReLU, and dropout; the embedding projection uses BatchNorm without affine parameters. Configurations A and C each define five known classes.

The default training objective is Cross-Entropy. The default run uses 250 epochs, batch size 256, AdamW with learning rate `1e-3` and weight decay `1e-4`, and CosineAnnealingLR over the configured epochs with a minimum learning rate of zero. Dropout is `0.05`, label smoothing is `0.1`, the classifier's initial weights and bias are scaled by `0.1`, the random seed is 42, and precision is FP32. Preprocessing is fitted on the training split only. Training runs for the configured number of epochs; `best.pt` is selected by known-class validation Macro-F1, while `last.pt` saves the final epoch. The selected checkpoint may therefore come from before epoch 250.

To change the epoch budget, use `--epochs N`. To use the SMOTENC training variant, choose `--dataset A-Smote` or `C-Smote`. Center Loss is an optional secondary objective (`--loss center`) that adds `--center-lambda` times the Center Loss term to Cross-Entropy; it is not the default. See `python train.py --help` for the available options.

### Classical baselines

Train Random Forest and Logistic Regression on the known classes with the same dataset splits and preprocessing:

```bash
python train_baselines.py --dataset all --feature-set behavioral --output results/baselines_comparison --no-show
```

Choose `A`, `C`, `A-Smote`, or `C-Smote` with `--dataset`; `--model random-forest` or `--model logistic-regression` runs only one baseline. The default runs both with seed 42. Each run reports training and validation Macro-F1 and saves the fitted model, preprocessor, metrics, and validation confusion matrix under `results/baselines_comparison/<dataset>/<feature-set>/<model>/`. A `summary.csv` in the parent directory makes the baseline scores easy to compare.

With `--experiment-name`, artifacts are saved under `checkpoints/<experiment-name>/`:

- `best.pt` and `last.pt`: model and training checkpoints.
- `preprocessor.joblib` and `config.json`: fitted preprocessing and experiment configuration.
- `history.csv` and `confusion_matrix_val.png`: training history and best-model validation results.

### 2. Calibrate open-set rejection on validation

After model selection, calibrate rejection thresholds on known validation samples and DoS pseudo-unknown samples. The default search maximizes DoS rejection subject to a global known-class false rejection rate (FRR) of at most 5%:

```bash
python calibrate.py --experiment checkpoints/A-CrossEntropy --mode unknown --uncertainty confidence --metric euclidean --max-frr 0.05 --no-show
```

`--uncertainty` selects one model-independent probability score: `confidence` is the maximum predicted class probability, and normalized `entropy` is Shannon entropy divided by the logarithm of the number of classes. Confidence is high for decisive predictions; entropy is high for uncertain predictions. Both are computed from classifier probabilities. Random Forest and Logistic Regression support these two scores but do not use MLP centroid distances.

In `--mode unknown`, the geometric reference is the centroid of the classifier's predicted class. A sample is rejected when it fails a selected criterion: confidence-only rejects when confidence is below `tau_c`; entropy-only rejects when normalized entropy is above `tau_h`; distance-only rejects when normalized predicted-class distance is above `tau_d`. The combined rule accepts only if **all** selected criteria pass (for example, confidence `>= tau_c` and distance `<= tau_d`).

In `--mode anomaly`, the geometric reference is always the Benign centroid. The confidence criterion flags confidence below `tau_c`; the entropy criterion flags normalized entropy at or above `tau_h`; the geometric criterion flags Benign-reference distance above `tau_b`. The combined anomaly rule flags only when both the selected uncertainty condition and the Benign-distance condition are met. The uncertainty score and geometric reference are separate criteria.

For MLP centroid methods, centroids and distance normalization scales are computed from training-split embeddings. Each reference class's scale is the 95th percentile of its training distances to its own centroid (`--scale-quantile 0.95` by default). A validation distance is divided by the scale for its reference class. Choose Euclidean or Mahalanobis distance with `--metric`; the default is Euclidean. The calibration threshold search uses known validation samples and DoS as pseudo-unknown, maximizing DoS rejection while keeping global known-class FRR at or below 5%. This is a global known-sample budget, not a Benign false-alarm target. Held-out unknown test categories are excluded from threshold selection. For a combined rule, the uncertainty and distance thresholds are searched jointly.

Each calibration prints validation AUROCs for the available component scores and writes a versioned, timestamped JSON plus trade-off and outcome figures in the experiment directory. The JSON records component AUROCs under `validation_auroc`; a combined two-threshold decision has no single composite AUROC. Keep the exact calibration filename for evaluation. Normal calibration searches for thresholds; `--uncertainty-threshold` and `--distance-threshold` explicitly fix thresholds instead. The deprecated `--anomaly` alias and hidden legacy threshold aliases remain accepted for compatibility.

Random Forest and Logistic Regression support probability-based confidence and entropy, without MLP centroid distances. For example, validation calibration and reporting for Random Forest:

```bash
python baseline_openset.py --dataset A --feature-set behavioral --model random-forest --uncertainty entropy --split validation --root results/baselines_comparison --no-show
```

`baseline_openset.py` calibrates or evaluates probability-based UNKNOWN rejection for a saved Random Forest or Logistic Regression. It does not implement MLP centroid geometry or ANOMALY mode. Its calibration JSON and outcome figure are saved with unique names alongside the baseline model artifacts. Use `python <script>.py --help` to inspect optional arguments for any script.

### Generated files and plot display

The workflow can generate these artifact types:

- `train.py` with `--experiment-name`: `best.pt`, `last.pt`, `preprocessor.joblib`, `config.json`, `history.csv`, and `confusion_matrix_val.png` under `<output>/<experiment-name>/`. Without `--experiment-name`, it trains but does not write a named experiment directory.
- `train_baselines.py`: fitted classifier and preprocessor (`model.joblib`, `preprocessor.joblib`), validation metrics (`metrics.json`), confusion-matrix plot, and a `summary.csv` under the selected output directory.
- `calibrate.py`: a timestamped calibration JSON and trade-off/outcome PNG figures in the MLP experiment directory.
- `baseline_openset.py`: timestamped calibration or evaluation JSON and outcome PNG beside the selected baseline model artifacts.
- `test.py`: a timestamped evaluation JSON and outcome/confusion-matrix PNG figures in the MLP experiment directory.
- `visualize_embeddings.py`: PCA and/or UMAP embedding plots and a summary JSON in the MLP experiment directory.

The plotting scripts save figures by default. `--no-show` prevents plot windows from opening; it does not disable saving. Training weights are saved when an experiment name is supplied, independently of `--no-show`.

### 3. Evaluate

To apply the newest matching calibration to validation, use:

```bash
python test.py --experiment checkpoints/A-CrossEntropy --mode unknown --uncertainty confidence --metric euclidean --split validation --no-show
```

For a reproducible run, pass the exact filename printed by `calibrate.py` with `--calibration-file`. Freeze the model and calibration before evaluating held-out categories. The `--final` flag is required for test evaluation:

```bash
python test.py --experiment checkpoints/A-CrossEntropy --mode unknown --uncertainty confidence --metric euclidean --calibration-file checkpoints/A-CrossEntropy/rejection_v2_unknown_confidence_euclidean_<run-id>.json --split test --final --no-show
```

`test.py` applies frozen thresholds and reports known-class FRR, known-class Macro-F1 after rejection, accuracy on accepted known samples, and unknown rejection/false-acceptance rates by category. Reports include sample, accepted, rejected, and false-acceptance counts alongside rates. Benign false alarms and Benign samples sent to triage are reported separately; the 5% global known FRR budget is not a 5% Benign false-alarm target. Evaluation JSON reports and figures use unique versioned filenames.

### 4. Visualize learned embeddings (optional)

Project training and validation embeddings with PCA:

```bash
python visualize_embeddings.py --experiment checkpoints/A-CrossEntropy --method pca --no-show
```

UMAP is also available with `--method umap` or `--method both`.

### Analyze feature overlap

To inspect per-feature distribution differences for the two attack classes:

```bash
python overlap_analysis.py --dataset A
```

The script checks for identical feature rows that have different labels across
the configuration's train, validation, and test splits. Optionally, use
`--experiment <path>` to also inspect validation samples' nearest-centroid
assignments in the learned embedding. CSV outputs are written beneath the
directory selected by `--out` (default: `results/overlap`). This is an analysis
utility, not a step in training, calibration, or final evaluation.

## Repository overview

- `preprocessing_data.py`: raw-data cleaning, splitting, and optional SMOTENC.
- `overlap_analysis.py`: duplicate-feature and optional embedding-overlap analysis.
- `train.py`, `calibrate.py`, `test.py`: model training, validation calibration, and final evaluation.
- `data/`, `models/`, `utilis/`: data loading, model, loss, evaluation, and open-set utilities.
- `visualize_embeddings.py`: optional embedding visualizations.
- `notebooks/`: exploratory analysis.

### Exploratory notebooks and final pipeline

The Jupyter notebooks were preliminary research and exploration. They include early Random Forest and other model checks, feature-group comparisons, and visual analysis used to understand class separation, overlap, and possible shortcut signals. They document how the project questions were explored; they are not required steps in the final run sequence. The repeatable data-cleaning and split-generation step is `preprocessing_data.py`, and the training, calibration, and evaluation steps are the Python scripts described above. The notebooks and initial data-loading work by Victor Martinez and Oscar are credited as groundwork for this final pipeline; the preprocessing script includes a provenance note, without claiming a direct line-by-line conversion from notebook code.
