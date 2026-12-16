# ESC-10 Sound Classification Dashboard

An interactive dashboard, built with **Plotly + Dash**, that classifies environmental sounds into 10 classes using a **Random Forest** trained on **MFCC** audio features.

This project was built for a **Data Visualization** course. The focus is on the interactive visual exploration of the data and the model's behavior; the model itself is intentionally simple.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Data Source](#2-data-source)
3. [Project Structure](#3-project-structure)
4. [Pipeline: What Was Done](#4-pipeline-what-was-done)
5. [Model Results](#5-model-results)
6. [Dashboard](#6-dashboard)
7. [Libraries Used](#7-libraries-used)
8. [How to Run](#8-how-to-run)
9. [Limitations](#9-limitations)
10. [Credits and License](#10-credits-and-license)

---

## 1. Project Overview

| Item | Value |
|---|---|
| Task | Multi-class audio classification (10 classes) |
| Input | 5-second environmental sound clips (`.wav`) |
| Features | MFCC (40 coefficients), mean + standard deviation over time = 80 features per clip |
| Model | Random Forest (300 trees) |
| Evaluation | Predefined folds: folds 1-4 train, fold 5 test |
| Visualization | Plotly figures inside a Dash web app |
| Constraint | No Power BI / Tableau; Plotly only |

## 2. Data Source

**Dataset:** [ESC-50: Dataset for Environmental Sound Classification](https://github.com/karolpiczak/ESC-50)
**Author:** Karol J. Piczak
**Original audio:** clips extracted from public recordings on [Freesound.org](https://freesound.org)

### About ESC-50

- 2,000 labeled audio clips, each 5 seconds long
- 50 classes, 40 clips per class
- Split into 5 predefined folds (400 clips each). Clips taken from the same original recording are always in the same fold, which prevents data leakage between train and test.

### What this project uses: the ESC-10 subset

ESC-10 is an official subset of ESC-50, marked by the `esc10 == True` column in `meta/esc50.csv`. It contains **10 classes x 40 clips = 400 clips**.

| target (in ESC-50) | category |
|---|---|
| 0 | dog |
| 1 | rooster |
| 10 | rain |
| 11 | sea_waves |
| 12 | crackling_fire |
| 20 | crying_baby |
| 21 | sneezing |
| 38 | clock_tick |
| 40 | helicopter |
| 41 | chainsaw |

### Which dataset files are used

| File | Purpose | Used |
|---|---|---|
| `audio/*.wav` (400 ESC-10 clips only) | Raw audio | Yes |
| `meta/esc50.csv` | Labels, folds, ESC-10 flag | Yes |
| Other 1,600 clips, `esc50-human.xlsx`, `tests/`, `esc50.gif` | Not needed | No |

### Metadata columns (`meta/esc50.csv`)

| Column | Meaning |
|---|---|
| `filename` | Audio file name inside `audio/` |
| `fold` | Fold number (1-5) |
| `target` | Numeric class id (0-49) |
| `category` | Class name |
| `esc10` | `True` if the clip belongs to ESC-10 |
| `src_file` | Id of the original Freesound recording |
| `take` | Letter distinguishing clips cut from the same recording |

## 3. Project Structure

```
esc10-dashboard/
├── data/
│   ├── ESC-50/
│   │   ├── audio/            # 400 ESC-10 .wav clips
│   │   └── meta/esc50.csv    # labels, folds, esc10 flag
│   ├── features.csv          # output of extract.py (400 x 83)
│   └── test_results.csv      # output of train.py (predictions + probabilities)
├── models/
│   └── model.joblib          # trained Random Forest
├── src/
│   ├── extract.py            # step 1: audio -> MFCC features
│   ├── train.py              # step 2: train + evaluate model
│   └── app.py                # step 3: Dash dashboard
├── requirements.txt
├── README.md
└── .gitignore
```

> Only the 400 ESC-10 clips are stored in the repository (not all 2,000), so the dashboard runs right after cloning.

## 4. Pipeline: What Was Done

### Step 1: Feature extraction (`src/extract.py`)

1. Read `meta/esc50.csv` and keep rows where `esc10 == True` (400 clips).
2. Load each clip with `librosa` at 22,050 Hz.
3. Compute **MFCCs** (40 coefficients per time frame). MFCCs summarize the shape of the sound spectrum in a way that approximates human hearing.
4. Collapse the time axis by taking the **mean** and **standard deviation** of each coefficient, so every clip becomes a fixed-size vector of 80 numbers.
5. Save to `data/features.csv` with shape **(400, 83)**:
   - `filename`, `category`, `fold`
   - `mfcc_mean_0..39`
   - `mfcc_std_0..39`

### Step 2: Training and evaluation (`src/train.py`)

1. Load `data/features.csv`.
2. Split using the predefined folds: **folds 1-4 = train (320 clips)**, **fold 5 = test (80 clips)**.
3. Train `RandomForestClassifier(n_estimators=300, random_state=42)`.
4. Print accuracy and a per-class classification report.
5. Save:
   - `models/model.joblib`: the trained model
   - `data/test_results.csv`: for every test clip, the true label, predicted label, and the probability of each class

### Step 3: Dashboard (`src/app.py`)

Reads the files above and builds an interactive Dash app (see next sections).

## 5. Model Results

**Overall accuracy on the test set (fold 5, 80 clips): 72.5%**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| chainsaw | 0.86 | 0.75 | 0.80 |
| clock_tick | 0.50 | 0.12 | 0.20 |
| crackling_fire | 0.83 | 0.62 | 0.71 |
| crying_baby | 1.00 | 1.00 | 1.00 |
| dog | 0.58 | 0.88 | 0.70 |
| helicopter | 0.80 | 0.50 | 0.62 |
| rain | 0.46 | 0.75 | 0.57 |
| rooster | 0.78 | 0.88 | 0.82 |
| sea_waves | 0.78 | 0.88 | 0.82 |
| sneezing | 0.78 | 0.88 | 0.82 |
| **macro avg** | **0.74** | **0.72** | **0.71** |

**Observations**

- `crying_baby` is classified perfectly; its spectral signature is very distinct.
- `clock_tick` is the weakest class (recall 0.12). Its sound is short and quiet, so averaging MFCCs over 5 seconds loses most of the signal.
- `rain` has low precision because other noise-like classes (e.g. `sea_waves`, `crackling_fire`) are often predicted as rain.

## 6. Dashboard

Run `python src/app.py` and open `http://127.0.0.1:8050`.

**Interaction:** pick a test clip from the dropdown. The audio player, KPI cards, waveform, spectrogram, probability chart, and PCA marker all update. Every chart also supports Plotly's built-in hover, zoom, and pan.

| Panel | Chart type | Plotly function | What it shows |
|---|---|---|---|
| KPI cards | Text cards (not a chart) | Dash HTML components | Overall accuracy, true class, predicted class, confidence, correct/wrong |
| Audio player | Audio element (not a chart) | `html.Audio` | Listen to the selected clip |
| Waveform | Line chart | `go.Scatter` (mode `lines`) | Amplitude over time for the selected clip |
| Mel-spectrogram | Heatmap | `px.imshow` | Time x frequency x intensity (the sound as an image) |
| Class probabilities | Horizontal bar chart | `go.Bar` | Model confidence per class; the true class is shown in green |
| PCA scatter | Scatter plot | `px.scatter` + `go.Scatter` | All 400 clips projected to 2D, colored by class; the selected clip is marked with a star |
| Confusion matrix | Annotated heatmap | `px.imshow` | True vs. predicted labels on the test set |
| F1-score per class | Horizontal bar chart | `px.bar` | Strongest and weakest classes |
| Class balance | Stacked bar chart | `px.bar` | Clips per class, split into train and test |

## 7. Libraries Used

Versions below are the ones the project was built and tested with (Python 3.13).

| Library | Version | Used for |
|---|---|---|
| `librosa` | 1.0.1 | Loading audio, computing MFCCs and mel-spectrograms |
| `soundfile` | 0.14.0 | Audio file backend used by librosa |
| `numpy` | 2.5.5 | Numerical arrays and feature vectors |
| `pandas` | 3.1.2 | Reading/writing CSVs and data manipulation |
| `scikit-learn` | 1.9.1 | Random Forest, PCA, StandardScaler, confusion matrix, classification report |
| `joblib` | 1.6.0 | Saving/loading the trained model |
| `plotly` | 7.2.0 | All charts (bar, heatmap, scatter, line) |
| `dash` | 4.5.2 | Web app framework and callbacks for interactivity |
| `flask` | (installed with Dash) | Serves the audio files to the browser |

## 8. How to Run

### Quick start (repository already contains data, features, and model)

```powershell
git clone https://github.com/osamateama/esc10-dashboard.git
cd esc10-dashboard
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/app.py
```

Then open `http://127.0.0.1:8050`.

### Re-run the full pipeline from scratch (optional)

```powershell
# 1) Download the dataset into data/
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git data/ESC-50

# 2) Extract features (creates data/features.csv)
python src/extract.py

# 3) Train the model (creates models/model.joblib and data/test_results.csv)
python src/train.py

# 4) Launch the dashboard
python src/app.py
```

> Run all commands from the project root (`esc10-dashboard/`), with the virtual environment activated.

**Troubleshooting**

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'librosa'` | The virtual environment is not activated. Run `.\venv\Scripts\Activate.ps1` |
| `Activate.ps1` blocked by execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `FileNotFoundError` for `data/...` | Run the command from the project root, not from inside `src/` |

## 9. Limitations

- **Simple features:** averaging MFCCs over time discards temporal structure, which hurts short or impulsive sounds such as `clock_tick`.
- **Small dataset:** 400 clips total, with only 80 in the test set (8 per class), so per-class metrics are noisy.
- **Single split:** results come from one train/test split (fold 5), not full 5-fold cross-validation.
- **Classical model:** a CNN on mel-spectrograms would likely score higher, but the goal here is visualization, not state-of-the-art accuracy.

## 10. Credits and License

- **Dataset:** K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, Proceedings of the 23rd ACM International Conference on Multimedia, Brisbane, Australia, 2015, pp. 1015-1018. DOI: [10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390)
- **Dataset license:** ESC-50 is released under Creative Commons licenses (primarily CC BY-NC 4.0; some clips carry other CC licenses). See the `LICENSE` file in the [original repository](https://github.com/karolpiczak/ESC-50). The dataset is used here for non-commercial, educational purposes.
- **Original recordings:** [Freesound.org](https://freesound.org) contributors.