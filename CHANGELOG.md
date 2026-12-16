# Changelog

All notable changes to pywhibo are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is below 1.0, a minor release (0.x.0) may change default behaviour; such changes are
listed under **Changed**.

## [Unreleased]

### Added

- Milan Vukićević as an author (package metadata, `CITATION.cff`, README, documentation and
  slides).

## [0.5.2] - 2026-12-15

### Added

- Miloš Jovanović as an author (package metadata, `CITATION.cff`, README and documentation).

- `CHANGELOG.md`, contributing guidelines, issue and pull request templates, and a test
  workflow that runs on every push and pull request.

- Beamer lecture decks in `slides/`: an overview, plus one deck per family (trees, clustering,
  rules, ensembles, nearest neighbours, Bayesian networks). Each explains the idea, the
  components, the mathematics and worked examples.

### Fixed

- `ComponentSearchCV(WhiBoClustering())` and `search_space_from_catalogue(WhiBoClustering())`
  failed with `AttributeError` when no search space was given.

- Nearest-neighbours guide: corrected the number of metrics and the size of the default search
  space (14 normalizations, 12 distances). Also corrected the description of Samworth's
  weights, which get steeper as the dimension grows; they are not almost uniform.

## [0.5.1] - 2026-12-15

### Added

- `ivanovic_order` parameter for `WhiBoClustering`, `WhiBoKNNClassifier` and
  `WhiBoKNNRegressor`. It sets the order in which features enter the Ivanović distances:
  - `"correlation"` (default) follows Jeremić's procedure. Features are reordered by their
    absolute correlation with the distance to the referent object (the minimum of every
    feature), and the I-distance is recomputed until the order is stable.
  - `"given"` keeps the column order.
  - An array of feature indices sets the order explicitly.
- Fitted attribute `ivanovic_order_`, the order that was used.

### Changed

- By default the I-distances use the correlation order instead of the column order. Use
  `ivanovic_order="given"` to get the 0.5.0 behaviour.

## [0.5.0] - 2026-12-15

### Added

- Ivanović I-distance (`distance="ivanovic"`) and Jeremić's I²-distance
  (`distance="ivanovic_squared"`) for clustering and nearest neighbours. Standard deviations
  and partial correlations are estimated on the training data. As a result, the I-distance
  is a weighted city-block distance and the I²-distance is a weighted squared Euclidean
  distance.

### Fixed

- `merge="ward"` no longer squares a fitted distance that is already squared.

## [0.4.0] - 2026-12-14

### Added

- **Decision trees**
  - Split evaluations `"tsallis"`, `"renyi"` (parameter `entropy_order`), `"grassberger"`,
    `"asymmetric_entropy"`, `"auc"` and `"bayes"`.
  - Categorical split `"pca_ordering"` (Coppersmith, Hong & Hosking).
  - Attribute selections `"guide"` (GUIDE curvature tests) and `"permutation"` (Frank &
    Witten permutation tests, parameter `n_permutations`). `WhiBoTreeRegressor` gains
    `selection_alpha`.
  - Pruning `"mdl"` and `"optimal_size"` (OPT, Bohanec & Bratko; parameter
    `pruning_leaves`).
- **Clustering**
  - Split decisions `"duda_hart"`, `"pseudo_t2"` and `"beale"` (parameter `split_alpha`).
  - Assignments `"entropy"` (parameter `temperature`) and `"noise_cluster"` (parameters
    `noise_distance` and `noise_factor`).
  - Initializations `"greedy_kmeans++"`, `"var_part"`, `"kaufman"` and
    `"anomalous_pattern"`.
  - Evaluations `"generalized_dunn"`, `"cop"`, `"c_index"` and `"simplified_silhouette"`.
  - Merge `"ward"`.
  - Distances `"kl_divergence"` and `"itakura_saito"`.
  - Normalizations `"robust"` and `"yeo_johnson"`.
  - Update `"lp_center"`.
  - Fitted attributes `noise_distance_` and `temperature_`.

### Changed

- `attribute_selection="guide"` is now GUIDE. It was previously an alias of
  `"significance"` (QUEST); use `"significance"` for the old behaviour.

## [0.3.0] - 2026-12-14

### Added

- Oblique (multivariate) splits for `WhiBoTreeClassifier` and `WhiBoTreeRegressor`.
  - New parameters: `oblique_split`, `oblique_trials` and `max_oblique_features`.
  - Components for classification: `"cart_lc"`, `"oc1"`, `"householder"`, `"lda"`,
    `"logistic"` and `"random_projection"`.
  - Components for regression: `"cart_lc"`, `"oc1"`, `"linear"` and `"random_projection"`.
- Presets `"cart_lc"`, `"oc1"` and `"hhcart"`.

### Fixed

- `cv_cost_complexity` pruning no longer prunes a dominant root split to a single leaf.

## [0.2.1] - 2026-12-13

### Added

- Citation information: `CITATION.cff` and a "Citing pywhibo" section in the README.
- GitHub Action that publishes releases to PyPI with trusted publishing.
- Links to the source code, PyPI and the documentation.

## [0.2.0] - 2026-12-13

First public release. It includes:

- White-box, component-based estimators compatible with scikit-learn:
  - decision trees (`WhiBoTreeClassifier`, `WhiBoTreeRegressor`);
  - clustering (`WhiBoClustering`);
  - rule induction (`WhiBoRuleClassifier`);
  - ensembles (`WhiBoEnsembleClassifier`);
  - nearest neighbours (`WhiBoKNNClassifier`, `WhiBoKNNRegressor`);
  - Bayesian network classifiers (`WhiBoBayesClassifier`).
- The component catalogue, automatic algorithm design with `ComponentSearchCV`, and the
  experiments module.

[Unreleased]: https://github.com/sandroradovanovic/pywhibo/compare/v0.5.2...HEAD
[0.5.2]: https://github.com/sandroradovanovic/pywhibo/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/sandroradovanovic/pywhibo/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/sandroradovanovic/pywhibo/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/sandroradovanovic/pywhibo/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sandroradovanovic/pywhibo/releases/tag/v0.2.0
