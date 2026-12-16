"""
Feature extraction for the ESC-10 sound classification project.

What this script does:
1. Reads meta/esc50.csv and keeps only the 10 ESC-10 classes (400 files).
2. Loads each 5-second .wav file with librosa (resampled to 22,050 Hz).
3. Computes MFCCs (Mel-Frequency Cepstral Coefficients): 40 coefficients
   per time frame. MFCCs summarize the "shape" of the sound spectrum,
   similar to how the human ear perceives sound.
4. Collapses the time axis by taking the mean and standard deviation of
   each coefficient, so every audio file becomes a fixed-size vector
   of 80 numbers (40 means + 40 stds).
5. Saves everything to data/features.csv.

Output: data/features.csv with shape (400, 83)
    - filename : audio file name
    - category : class label (dog, rain, ...)
    - fold     : predefined fold (1-5), used for train/test split
    - mfcc_mean_0..39 : average of each MFCC over time
    - mfcc_std_0..39  : variation of each MFCC over time
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path

ROOT = Path("data/ESC-50")
df = pd.read_csv(ROOT / "meta" / "esc50.csv")
df = df[df["esc10"] == True].reset_index(drop=True)

rows = []
for i, r in df.iterrows():
    y, sr = librosa.load(ROOT / "audio" / r["filename"], sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    feats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    rows.append([r["filename"], r["category"], r["fold"], *feats])
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{len(df)}")

cols = ["filename", "category", "fold"] + [f"mfcc_mean_{i}" for i in range(40)] + [f"mfcc_std_{i}" for i in range(40)]
out = pd.DataFrame(rows, columns=cols)
out.to_csv("data/features.csv", index=False)
print("Saved data/features.csv", out.shape)