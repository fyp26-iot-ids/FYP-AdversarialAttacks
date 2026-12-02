# LightGBM intrusion detection pipeline

This project preprocesses the ToN-IoT network CSV files in `Raw_DATASET`, trains a LightGBM binary classifier, and evaluates a constrained PGD attack on held-out true-positive flows.

## Repository layout

```text
src/Model/                    Detector training, verification and inference
src/pre_processing/           Data cleaning, transformations and splitting
scripts/                      PGD, surrogate and verification scripts
dashboard/                    Local web interface and Python server
tests/                        Pipeline tests
docs/                         Project reports
Raw_DATASET/                  Local raw datasets (not included in Git)
data_split/Raw_DATASET/       Local prepared splits (not included in Git)
model_results/Raw_DATASET/    Saved detector, preprocessing and metrics
falsification_luqman/results/ Saved adversarial experiment artifacts
main.py                       Pipeline entry point
pyproject.toml                Python package metadata
requirements.txt              Python dependencies
```

This is a Python project, so `src`, `scripts`, `tests`, and `docs` serve the usual source, executable-script, test, and documentation roles; empty `bin` or `lib` directories are not needed. Existing data and result paths are retained so previously generated artifacts remain available. The `Model` and `pre_processing` module names are retained for compatibility with saved Python artifacts. The PDFs in `docs/` describe a prior project snapshot and may reference the earlier layout.

Install dependencies with `python -m pip install -r requirements.txt`. For editable package imports outside the provided entry points, run `python -m pip install -e .`. The pipeline and dashboard entry points also add `src` to the import path automatically.

## Data and preprocessing

Place the 23 `Network_dataset_*.csv` files in `Raw_DATASET/`. Their `ts`, `label`, and `type` columns select the Zeek-style preprocessing path. Files are ordered by their numeric suffix and grouped chronologically into training, validation, and test portions, with timestamp boundaries used to keep equal timestamps together. With 23 files the nominal groups are 16, 3, and 4 files; row totals depend on the timestamps and file sizes.

The preprocessor selects numerical, categorical, and Boolean features; IP addresses, timestamps, and target fields are not model features. It learns numeric medians, category mappings, and scaling from the training files. The binary target `label`, attack `type`, and timestamp metadata `__time` are retained in prepared CSVs, which are written to `data_split/Raw_DATASET/{train,validation,test}/`.

## Model training and evaluation

The model compares three LightGBM configurations using five expanding-window chronological folds on the training split. It selects the configuration with the highest mean balanced accuracy, then fits the final model on train plus validation data. The later test split is evaluated once. The model uses class weights to account for class imbalance.

The test metrics include accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, false-negative rate, and a confusion matrix. The matrix is printed in the terminal and stored in `model_results/Raw_DATASET/metrics.json` under `test_confusion_matrix_labels_0_1`. The fitted model is saved as `model_results/Raw_DATASET/lightgbm_model.joblib`. The fitted preprocessing is saved with the prepared split and detector.

## Run

From PowerShell in the project directory, with the virtual environment active:

```powershell
python main.py
```

Or run the virtual environment's interpreter directly:

```powershell
.venv/Scripts/python.exe -B main.py
```

## PGD evaluation

`main.py` uses the existing train, validation and test files in `data_split/Raw_DATASET/` and runs LightGBM training and evaluation, training-only constraint construction, a separately trained MLP surrogate, random selection of 100,000 held-out attack flows that LightGBM correctly classifies, constrained PGD, and a final LightGBM transfer evaluation. Random selection uses seed 42. To attack fewer candidates, use `python main.py --sample-size 100`; the default is 100,000. This option does not reduce preprocessing or model-training data. The default PGD budget is 0.5 in prepared feature units and can be changed with `--epsilon`.

The MLP supplies gradients because LightGBM is not differentiable; the selected flows and final evasion rate are evaluated against LightGBM. Outputs are under `falsification_luqman/results/Raw_DATASET/attack_100k/`, including the original selected samples, generated prepared features, raw before/after changes, and `lightgbm_eps_0p50_results.json` and predictions. Original labels remain attack (1). The script reports how many predictions flip to normal; it does not guarantee that every attack succeeds. Changes are feature-space simulations, not proof of network-level feasibility. The derived `src_ip_bytes` is constrained by the byte/packet rule rather than independently bounded by epsilon.

Preprocessing is disabled in `main.py`. Constrained PGD requires the fitted preprocessing settings that produced the existing split; CSV files alone do not contain the numerical scaler and categorical mappings. The pipeline accepts either the original `data_split/Raw_DATASET/preprocessor.joblib` or a reconstruction at `model_results/Raw_DATASET/preprocessor.joblib`. To reconstruct missing settings without rewriting the split CSVs, run `python scripts/reconstruct_preprocessor.py`; it fits on raw training files and compares samples with the prepared training files before saving. Sample comparisons do not prove equality for every row. The reconstruction manifest records the checked files and artifact hash; changes to those inputs prevent its reuse.

To run the PGD evaluation against an existing saved LightGBM model instead of retraining it, first verify the model and current test split with `python scripts/verify_existing_model.py`, then run `python main.py --reuse-model`. The pipeline checks that the model hash and test-file inventory still match that verified baseline. This does not establish how the saved model was trained. On Windows the reuse mode requires at least 1.5 GiB of available RAM to start; this is not a guarantee that the evaluation will fit.

The comparison report gives accuracy on the selected true-positive attack rows before and after PGD, plus full-test accuracy before and after replacing just those selected rows with their adversarial versions. Other test predictions remain unchanged.

The full pipeline processes millions of rows and can require substantial memory and runtime. On Windows it will refuse to start with less than 2 GiB currently available; this is a minimum guard, not a guarantee that the full run will fit. Training replaces the current model/report. The saved-model PGD evaluation has been run on 100,000 flows; a new full retraining run has not been completed on this machine. The PGD scripts derive from Luqman's `falsification_luqman_pt1` branch at `0929831`; prior branch results are not presented as results for this model.

## GPU support

The MLP surrogate and PGD gradient/scoring stages automatically use CUDA when the installed PyTorch build can access an NVIDIA GPU; otherwise they use the CPU. PGD gradients run in batches to limit GPU memory use. Preprocessing still runs on the CPU and uses system RAM. The installed LightGBM build currently runs on the CPU; GPU-enabled LightGBM on Windows requires an OpenCL-enabled build. GPU memory does not replace system RAM.

To check the PyTorch device, run:

```powershell
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## Dashboard and traffic detection

Run the dashboard locally with the project's Python environment:

```powershell
.venv/Scripts/python.exe dashboard/server.py
```

Open http://127.0.0.1:8765. The dashboard displays previous test metrics when `model_results/Raw_DATASET/metrics.json` exists. Click **Run training** to run model training and PGD evaluation on the existing prepared splits and save `model_results/Raw_DATASET/detector.joblib`. This artifact contains both the trained model and the matching fitted preprocessing settings. A model saved by an earlier version does not contain those settings: run training once before using detection. Training can take a long time and replaces existing outputs. Keep the terminal open.

After training, choose a compatible UTF-8 Zeek-style traffic CSV and click **Analyze traffic**. The file needs the feature columns listed in `FEATURE_COLUMNS` in `pre_processing/preprocess.py`; `label` and `type` are not required for detection and are not used as inputs. The dashboard shows counts and the first 100 predictions, and **Download predictions** saves all predictions and available flow identifiers. The model produces binary normal/attack predictions using a 0.5 probability threshold; it does not identify attack types. A prediction is not proof of an incident. Evaluation metrics describe the held-out test set, not the newly uploaded file.

The local upload limit is 20 MiB and 50,000 rows per file. The existing source CSVs are larger, so divide them into smaller files before uploading. For example, from the project directory, this creates numbered 50,000-row parts in `traffic_chunks/` (use a lower number if any part exceeds 20 MiB):

```powershell
.venv/Scripts/python.exe -c "import pandas as pd; from pathlib import Path; p=Path('traffic_chunks'); p.mkdir(exist_ok=True); [chunk.to_csv(p / ('part_%03d.csv' % i), index=False) for i, chunk in enumerate(pd.read_csv('Raw_DATASET/Network_dataset_1.csv', chunksize=50000), 1)]"
```

Analyze the parts one at a time. Uploaded data and results remain in memory for the active local request/browser session; the download is saved only when selected. The local server binds to 127.0.0.1 and is not a public service.

### Vercel

For a static Vercel deployment, import the repository with `dashboard` as the project root and select the Other framework preset, without a build command. The dashboard can be displayed, but the local Python server, training, and detection are **not available on Vercel** with the current implementation. A separately hosted, authenticated Python backend and appropriate storage still need to be built and connected before online users can run detection. No database is needed for local detection; durable storage and possibly a database are useful for hosted uploads, models, shared runs and history.
