"""
Interactive sound-classification dashboard (ESC-10) built with Plotly + Dash.

Panels:
1. KPIs            : overall accuracy + info about the selected file
2. Class balance   : files per class, split into train / test
3. Waveform        : amplitude over time for the selected file
4. Mel-spectrogram : time-frequency view of the selected file
5. Probabilities   : model confidence for every class (selected file)
6. PCA scatter     : all 400 files in 2D, selected file marked with a star
7. Confusion matrix: true vs predicted labels on the test set (fold 5)
8. F1 per class    : performance of each class on the test set

Interaction: pick a test file from the dropdown -> audio player, KPIs,
waveform, spectrogram, probabilities and PCA marker all update.

Run from the project root:  python src/app.py
Then open http://127.0.0.1:8050
"""

import numpy as np
import pandas as pd
import librosa
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from flask import send_from_directory
from dash import Dash, dcc, html, Input, Output
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# ---------- Load data ----------
AUDIO_DIR = Path("data/ESC-50/audio")
features = pd.read_csv("data/features.csv")
results = pd.read_csv("data/test_results.csv")

classes = [c for c in results.columns if c not in ("filename", "true", "pred")]
accuracy = (results["true"] == results["pred"]).mean()

# ---------- PCA on all 400 files ----------
feat_cols = [c for c in features.columns if c.startswith("mfcc_")]
X = StandardScaler().fit_transform(features[feat_cols])
pca = PCA(n_components=2).fit(X)
coords = pca.transform(X)
features["PC1"], features["PC2"] = coords[:, 0], coords[:, 1]
var = pca.explained_variance_ratio_ * 100

# ---------- Static figures (do not depend on the selected file) ----------
dist = (
    features.assign(split=np.where(features["fold"] == 5, "Test (fold 5)", "Train (folds 1-4)"))
    .groupby(["category", "split"]).size().reset_index(name="files")
)
fig_dist = px.bar(dist, x="category", y="files", color="split",
                  title="Class balance (files per class)")

cm = confusion_matrix(results["true"], results["pred"], labels=classes)
fig_cm = px.imshow(cm, x=classes, y=classes, text_auto=True,
                   color_continuous_scale="Blues",
                   labels=dict(x="Predicted", y="True", color="Files"),
                   title="Confusion matrix (test set)")

report = classification_report(results["true"], results["pred"], output_dict=True)
f1 = pd.DataFrame({"class": classes, "f1": [report[c]["f1-score"] for c in classes]}).sort_values("f1")
fig_f1 = px.bar(f1, x="f1", y="class", orientation="h", range_x=[0, 1],
                title="F1-score per class")

for f in (fig_dist, fig_cm, fig_f1):
    f.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))

# ---------- App layout ----------
app = Dash(__name__)
server = app.server   # needed for deployment (gunicorn)


@app.server.route("/audio/<path:name>")
def serve_audio(name):
    """Serve wav files so the browser can play them."""
    return send_from_directory(
        AUDIO_DIR.resolve(), name,
        mimetype="audio/wav",
        as_attachment=False,
    )


def card(children, **style):
    base = {"background": "white", "borderRadius": "10px", "padding": "10px",
            "boxShadow": "0 1px 4px rgba(0,0,0,.12)"}
    return html.Div(children, style={**base, **style})


def graph(id_):
    return card(dcc.Graph(id=id_, style={"height": "340px"}))


options = [{"label": f"{r.filename}  ({r.true})", "value": r.filename}
           for r in results.itertuples()]

app.layout = html.Div(
    style={"background": "#f3f4f6", "padding": "16px", "fontFamily": "Arial, sans-serif"},
    children=[
        html.H2("ESC-10 Sound Classification Dashboard", style={"margin": "0 0 12px"}),

        # Row 1: selector + audio + KPIs
        card([
            html.Div([
                html.Div([
                    html.Label("Select a test file"),
                    dcc.Dropdown(id="file", options=options, value=options[0]["value"], clearable=False),
                    html.Audio(id="audio", controls=True, style={"width": "100%", "marginTop": "10px"}),
                ], style={"flex": "1", "minWidth": "280px"}),
                html.Div(id="kpis", style={"flex": "2", "display": "flex", "gap": "10px",
                                           "flexWrap": "wrap", "alignItems": "stretch"}),
            ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),
        ], marginBottom="12px"),

        # Rows 2-4: charts
        html.Div(style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))",
                        "gap": "12px"},
                 children=[
                     graph("wave"), graph("mel"),
                     graph("proba"), graph("pca"),
                     card(dcc.Graph(figure=fig_cm, style={"height": "340px"})),
                     card(dcc.Graph(figure=fig_f1, style={"height": "340px"})),
                     card(dcc.Graph(figure=fig_dist, style={"height": "340px"})),
                 ]),
    ],
)


def kpi(title, value, color="#111827"):
    return html.Div([
        html.Div(title, style={"fontSize": "12px", "color": "#6b7280"}),
        html.Div(value, style={"fontSize": "22px", "fontWeight": "bold", "color": color}),
    ], style={"background": "#f9fafb", "borderRadius": "8px", "padding": "10px 16px", "minWidth": "130px"})


# ---------- Callback ----------
@app.callback(
    Output("audio", "src"), Output("kpis", "children"),
    Output("wave", "figure"), Output("mel", "figure"),
    Output("proba", "figure"), Output("pca", "figure"),
    Input("file", "value"),
)
def update(filename):
    row = results[results["filename"] == filename].iloc[0]
    probs = row[classes].astype(float)
    correct = row["true"] == row["pred"]

    # KPIs
    kpis = [
        kpi("Model accuracy (test)", f"{accuracy:.1%}"),
        kpi("True class", row["true"]),
        kpi("Predicted", row["pred"], "#16a34a" if correct else "#dc2626"),
        kpi("Confidence", f"{probs.max():.0%}"),
        kpi("Result", "Correct" if correct else "Wrong", "#16a34a" if correct else "#dc2626"),
    ]

    # Audio
    y, sr = librosa.load(AUDIO_DIR / filename, sr=22050)

    # Waveform (downsampled for speed)
    t = np.arange(len(y)) / sr
    fig_wave = go.Figure(go.Scatter(x=t[::10], y=y[::10], mode="lines", line=dict(width=1)))
    fig_wave.update_layout(title="Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude")

    # Mel-spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)
    fig_mel = px.imshow(S_db, origin="lower", aspect="auto", color_continuous_scale="Magma",
                        labels=dict(x="Time frame", y="Mel band", color="dB"),
                        title="Mel-spectrogram")

    # Probabilities (true class in green)
    p = probs.sort_values()
    colors = ["#16a34a" if c == row["true"] else "#3b82f6" for c in p.index]
    fig_proba = go.Figure(go.Bar(x=p.values, y=p.index, orientation="h", marker_color=colors))
    fig_proba.update_layout(title="Class probabilities (green = true class)",
                            xaxis=dict(range=[0, 1], title="Probability"))

    # PCA scatter with selected file highlighted
    fig_pca = px.scatter(features, x="PC1", y="PC2", color="category",
                         hover_name="filename", opacity=0.7,
                         labels={"PC1": f"PC1 ({var[0]:.0f}%)", "PC2": f"PC2 ({var[1]:.0f}%)"},
                         title="PCA of MFCC features (all 400 files)")
    sel = features[features["filename"] == filename]
    fig_pca.add_trace(go.Scatter(x=sel["PC1"], y=sel["PC2"], mode="markers", name="Selected",
                                 marker=dict(symbol="star", size=18, color="black",
                                             line=dict(width=1, color="white")),
                                 hoverinfo="skip"))

    for f in (fig_wave, fig_mel, fig_proba, fig_pca):
        f.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))

        import base64
    with open(AUDIO_DIR / filename, "rb") as f:
        audio_src = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()
    return audio_src, kpis, fig_wave, fig_mel, fig_proba, fig_pca


if __name__ == "__main__":
    app.run(debug=True)