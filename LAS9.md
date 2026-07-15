# LAS9 — Poverty mapping from satellite images (CNN)

> The shortcuts and the things that really matter. Not achievements — règles de métier,
> best practices, what to pay attention to. If a friend had 10 minutes before starting
> a similar project, this file is what you'd tell them.

## Context in one paragraph

Estimating a wealth level from satellite tiles of four sub-Saharan countries, as a data-mining
project. The catch — and the single most important thing to understand about it — is that there were
**no ground-truth poverty labels**: the "poor/medium/rich" classes were *manufactured* by K-means on
visual features, and the CNN was then trained to reproduce them. So the headline 93.4% accuracy is
real but measures **agreement between the CNN and the K-means clustering**, not correlation with
actual poverty. The real constraint was the absence of socio-economic ground truth; everything
downstream is a competent proof of concept built on top of that limitation.

## The things that really matter (3–7 max)

1. **Know exactly what your labels mean — here they're circular.**
   The labels come from K-means on the same images the CNN then learns from. High accuracy is almost
   guaranteed and does *not* prove the model measures poverty. Always ask "where did the target come
   from?" before trusting a score; if the answer is "clustering of the features," the metric is
   internal consistency, not external validity.

2. **On satellite imagery, curate tiles before you model.**
   Using K-means on visual features to drop redundant/near-duplicate tiles gave a cleaner, more
   balanced training set. Data selection was as important as the network.

3. **Read the confusion matrix and the confidence distribution, not just accuracy.**
   The errors sat almost entirely between *adjacent* levels (poor↔medium, medium↔rich), and the
   model's confidence on wrong predictions was low (~0.6–0.7). That pattern is what tells you the
   model is sane — a model that's confidently wrong is the real red flag.

4. **The path to a real tool is real labels.**
   To move from proof-of-concept to something operational, replace the K-means labels with actual
   wealth indices (e.g. DHS survey data joined on cluster lat/lon) and reframe as regression. Keep
   the geo-coordinates around from day one precisely so this join stays possible.

## Shortcuts

- **K-means for two jobs**: tile de-duplication/selection *and* label creation — one cheap unsupervised
  tool bootstraps the whole supervised problem.
- **Encode metadata in filenames** (image lat/lon + cluster lat/lon). Parsing coordinates straight
  from the filename kept geolocation available for free through every stage.
- **Class-per-step structure** made the pipeline easy to re-run stage by stage and to reuse.
- Standard Keras **data augmentation** was enough to keep a modest CNN from overfitting on ~a few
  thousand tiles.

## Traps — what to pay attention to

- **Circular labels inflate accuracy.** (See point 1.) Don't present K-means-derived accuracy as a
  poverty-measurement result — state clearly it's consistency with the clustering.
- **Imported callbacks that are never wired in.** `EarlyStopping` and `ReduceLROnPlateau` were
  imported but not actually used; the validation curve oscillates as a result. If you import a
  callback, pass it to `fit()` — or drop it.
- **Adjacent-class blur is inherent.** Three ordered levels from a continuous underlying quantity will
  always confuse neighbours; don't chase those errors as if they were bugs.
- **Resolution and country mix matter.** Low tile resolution and pooling four countries together cap
  what the visual signal can carry; be cautious generalizing across regions.

## What I'd do differently

- Replace K-means labels with real DHS wealth indices joined on cluster coordinates, and switch to
  regression — the honest version of the problem.
- Actually use `EarlyStopping` / `ReduceLROnPlateau`, and train longer, to smooth convergence.
- Try transfer learning (ResNet/VGG) and higher-resolution tiles.
- Add cluster_lat/cluster_lon as explicit features rather than metadata only.

## Worth stealing

- `cnn_poverty_from_satellite_images.ipynb` (preprocessing) — OpenCV feature extraction + K-means tile
  selection. Reusable for curating any large, redundant image set before training.
- `cnn_poverty_from_satellite_images.ipynb` (labelling) — the "manufacture labels by clustering, then
  learn them with a CNN" pattern. Portable whenever you have images but no labels — as long as you
  remember what the resulting accuracy does and doesn't mean.
- The evaluation block — per-class report + confusion matrix + confidence-distribution analysis is a
  good, honest template for reporting any image classifier.
