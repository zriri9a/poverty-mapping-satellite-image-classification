# Poverty mapping from satellite images (CNN)

An end-to-end data-mining pipeline that estimates a **wealth level (poor / medium / rich) from
satellite images** of four sub-Saharan countries (Ethiopia, Malawi, Mali, Nigeria). It selects
representative image tiles, builds poverty labels by unsupervised clustering of visual features,
then trains a **CNN** to classify new tiles — reaching **93.4% test accuracy**. Academic
data-mining project (2024–2025).

**Author:** @zriri9a
**Period:** 2024-2025 (academic year)
**Status:** shipped (defended) — proof of concept, not an operational poverty index
**Stack:** Python, OpenCV (cv2), NumPy/pandas, scikit-learn (KMeans, metrics), TensorFlow/Keras
(CNN + data augmentation), matplotlib/seaborn, tqdm

## What's interesting here

- **A full image → label → model chain, built from scratch.** No ready-made labels: the pipeline
  extracts visual features with OpenCV, uses **K-means to both prune redundant tiles and to create
  the poverty classes**, then trains a CNN on the result — a clean worked example of bootstrapping
  labels for an image problem.
- **Modular, class-per-step design.** Each stage (preprocessing, labelling, dataset prep, model,
  evaluation) is its own class, so the steps are readable and reusable.
- **Honest, well-analysed evaluation.** 93.4% accuracy on 1,200 test images, per-class F1 of
  0.92–0.95, a confusion matrix showing errors concentrate between *adjacent* levels, and a
  confidence-score analysis showing the model "hesitates" (conf ≈ 0.6–0.7) exactly on its mistakes.
- **Geo-aware data.** Every tile's filename encodes image and survey-cluster lat/lon, kept through
  the pipeline so predictions can be mapped geographically.

## How to run it

The image dataset is **not** included (see below), so the notebook won't run end-to-end — but it
reads as a complete tutorial. To reproduce, place the country image folders under `data/`
(e.g. `data/ethiopia/images/*.png`; all absolute paths were rewritten to `data/…`), then:

```bash
pip install opencv-python numpy pandas scikit-learn tensorflow matplotlib seaborn tqdm
jupyter lab   # open cnn_poverty_from_satellite_images.ipynb
```

`cnn_poverty_from_satellite_images.ipynb` runs the six steps in order: preprocessing + K-means tile
selection → K-means poverty labels → stratified 128×128 dataset prep → CNN build/train (with
augmentation) → evaluation (report, confusion matrix, confidence distribution) → single-image
prediction.

## What was removed / sanitized

- **Dataset removed** — the satellite PNG tiles for Ethiopia/Malawi/Mali/Nigeria are not included.
  Absolute local paths (e.g. `C:\…\archive (1)\…`) were rewritten to `data/…`.
- **All notebook outputs cleared** — rendered satellite images, maps, plots and the confusion matrix
  were stripped (notebook shrank from ~0.81 MB to ~0.04 MB).
- **The PDF report was intentionally left out**; its methodology and results are summarized here and
  in `LAS9.md`.
- No secrets, credentials, or personal data were present. The lat/lon in filenames are public
  survey-cluster coordinates, not individual data.

## Who to ask

@zriri9a — happy to walk anyone through the K-means labelling step, the CNN architecture, or the
evaluation.
