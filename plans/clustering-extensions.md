# Plan: clustering extensions

Branch: `feature/clustering-extensions`. Each phase ends with passing tests, docs and a local
commit. Parity presets against scikit-learn (idea 9) are out of scope.

## Goal

Extend the clustering family beyond representative-based partitions with spherical clusters:
new sub-problems inside `WhiBoClustering` (phases 1-4), three new component-based estimators
(phases 5-7), and explanations of any partition by threshold trees (phase 8).

## Design

### Per-cluster metrics (phases 1-2)

Feature weighting and cluster shape both make the distance depend on the cluster. They share
one mechanism, an *adaptive metric* with two methods:

* `fit(X, centers, W) -> params`: parameters from the data, the representatives and an
  `(n, k)` membership matrix `W` (one-hot for hard assignments);
* `cross(X, centers, params) -> (n, k)` object-to-representative costs; `params=None` gives
  the starting form (uniform weights, identity covariances).

The refinement loop is stateless with respect to the parameters: every iteration computes the
costs with the parameters of the previous assignment and refits them after the update. This
keeps division, merging and `n_init` unchanged. The final parameters are stored for `predict`
and `transform`. Components that compare objects with objects (evaluations, initializations,
split decisions) use the plain `distance`.

Only one adaptive metric at a time: `feature_weighting` and `cluster_shape` cannot be combined.
Neither works with categorical features, sequential updates or the Ivanovic / Bregman
distances.

**Phase 1, feature weighting** (`feature_weighting`, optional):

* `wkmeans` (Huang, Ng, Rong & Li 2005): one weight per feature, cost
  `sum_j w_j^beta |x_j - c_j|^p`, `w_j = 1 / sum_t (D_j / D_t)^(1 / (beta - 1))`,
  `beta = weight_exponent` (> 1, default 2).
* `ewkm` (Jing, Ng & Huang 2007): one weight per feature and cluster,
  `w_kj = softmax_j(-D_kj / weight_entropy)`, cost `sum_j w_kj |x_j - c_kj|^p`.
* `minkowski_weighted` (de Amorim & Mirkin 2012, MWK-means): weights per feature and cluster,
  exponent `beta = p`, cost `sum_j w_kj^p |x_j - c_kj|^p`.

`D_j`, `D_kj` are within-cluster dispersions `sum_i W_ik |x_ij - c_kj|^p`. `p` comes from the
distance: 2 for `euclidean` / `squared_euclidean`, 1 for `manhattan`, `minkowski_p` for
`minkowski`; other distances are refused. Attribute `feature_weights_`, shape
`(n_clusters_, n_features)`.

**Phase 2, cluster shape** (`cluster_shape`, optional): Gaussian clusters.

* `spherical`, `diagonal`, `full`, `tied` covariances (as `GaussianMixture`), regularised by
  `reg_covar`; cost `c_k(x) = maha_k(x) + log det S_k - 2 log pi_k` (the classification
  likelihood). Hard assignment = CEM (Celeux & Govaert 1992).
* `gustafson_kessel` (Gustafson & Kessel 1979): full covariances normalised to determinant 1
  (shape, not volume), equal proportions; positive costs, so it works with `fuzzy`.
* New assignment `gaussian`: posterior memberships `softmax(-c / 2)`, membership-weighted
  means: EM for Gaussian mixtures (Dempster, Laird & Rubin 1977). Runs are compared by the
  log-likelihood (`log_likelihood_`).
* Attributes `covariances_`, `weights_` (mixing proportions). `predict_proba` for soft
  assignments.

### Phase 3: constraints

`constraints` (optional, not searched), with `fit(X, y=None, must_link=None,
cannot_link=None)`; partial labels `y` (-1 = unlabelled) also give pairwise constraints.

* `cop` (Wagstaff, Cardie, Rogers & Schroedl 2001): each object goes to the nearest cluster
  that violates no constraint; when none exists, the one with the fewest violations
  (documented deviation: COP-k-means fails).
* `pck` (Basu, Banerjee & Mooney 2004): cost + `constraint_weight` per violated constraint,
  greedy in random order.
* `seeded` (Basu, Banerjee & Mooney 2002): labelled objects seed the representatives.
* `seed_constrained`: seeds, and labelled objects keep their labels.

Needs hard assignment and batch updates; not with division or merging.

### Phase 4: representation space

`representation` (optional): the space the representatives live in.

* `kernel`: kernel k-means through a Nystroem feature map with up to `n_components` landmarks
  (exact kernel k-means when all objects are landmarks; Chitta et al. 2011 beyond).
* `spectral` (Ng, Jordan & Weiss 2002): RBF or kNN affinity, top eigenvectors of the normalised
  affinity, row-normalised; new objects by the Nystroem extension (Bengio et al. 2004).

Parameters `kernel`, `kernel_gamma`, `n_components`, `affinity`, `n_neighbors`. Not with
categorical features. `cluster_centers_` live in the representation space.

### Phase 5: `WhiBoHierarchicalClustering` (family `hierarchical`)

* `normalization`, `distance` (cluster registries reused).
* `linkage`: `single`, `complete`, `average` (UPGMA), `weighted` (WPGMA), `centroid` (UPGMC),
  `median` (WPGMC), `ward`, `flexible` (Lance & Williams 1967, `flexible_beta`), or
  Lance-Williams coefficients. Built-in linkages through SciPy, the rest through a generic
  Lance-Williams loop.
* `cut`: `n_clusters`, `distance_threshold`, `largest_gap`, `mojena` (Mojena 1977, `mojena_c`),
  `evaluation` (best `evaluation` index for k in [`min_clusters`, `max_clusters`]),
  `inconsistency`.
* Attributes `labels_`, `linkage_matrix_`, `n_clusters_`, `cluster_centers_` (means);
  presets `single`, `complete`, `upgma`, `wpgma`, `upgmc`, `wpgmc`, `ward`, `flexible`.

### Phase 6: `WhiBoDensityClustering` (family `density`)

Unified by Campello, Moulavi & Sander (2013): density clustering = single linkage on a
transformed distance, then an extraction.

* `density`: `reachability` (mutual reachability with core distance to the `min_samples`-th
  neighbour), `distance` (plain), `snn` (shared nearest neighbours, Jarvis & Patrick 1973;
  Ertoz, Steinbach & Kumar 2003).
* `extraction`: `cut` (flat cut at `eps`: DBSCAN*), `eom` (excess of mass, HDBSCAN), `leaf`.
* `border`: `noise`, `dbscan` (non-core objects within `eps` of a core object join it),
  `nearest`.
* Presets `dbscan`, `dbscan_star`, `hdbscan`, `hdbscan_leaf`, `snn`; `predict` by the nearest
  clustered training object within reach.

### Phase 7: `WhiBoConsensusClustering` (family `consensus`)

* `base_estimator` (default `WhiBoClustering`), `n_estimators`.
* `sampling`: `none`, `subsample`, `bootstrap`; `feature_sampling`: `none`,
  `random_subspace`, `random_projection` (Fern & Brodley 2003); `k_range` varies k per member
  (Fred & Jain 2005).
* `consensus`: `eac` (co-association + hierarchical `linkage`; Fred & Jain 2005), `cspa`
  (co-association graph cut by spectral clustering; Strehl & Ghosh 2002), `mcla`
  (meta-clustering of clusters by Jaccard similarity; Strehl & Ghosh 2002), `voting`
  (Hungarian relabelling and majority vote; Dudoit & Fridlyand 2003).
* `n_clusters` or `"lifetime"` (largest gap in the consensus dendrogram).

### Phase 8: explainable clusters (`WhiBoClusterExplainer`, family `explanation`)

Explains a fitted (or fits a) clusterer with a threshold tree.

* `method`: `imm` (Dasgupta, Frost, Moshkovitz & Rashtchian 2020; k leaves, fewest
  mistakes), `exkmc` (Frost, Moshkovitz & Rashtchian 2020; IMM, then greedy expansion to
  `max_leaves` by surrogate cost), `surrogate` (a `WhiBoTreeClassifier` fitted to the labels,
  any of its components).
* Attributes `labels_`, `price_` (tree cost / clustering cost), `mistakes_`; `predict`,
  `rules()` / `export_text()`.

### Documentation and slides

* Phases 1-4: sections in `docs/user_guide/clustering.rst` and `slides/02_clustering.tex`.
* Phases 5-8: one user guide page each and a new deck `slides/07_clustering_families.tex`.
* README tables, CHANGELOG, API page, catalogue families in `docs/conf.py`.

## Phases

1. Adaptive-metric framework and feature weighting.
2. Cluster shape and the `gaussian` assignment.
3. Constraints.
4. Representation space.
5. Hierarchical clustering.
6. Density-based clustering.
7. Consensus clustering.
8. Explainable clusters; new slide deck; README; merge.

## Decisions taken during implementation

(filled in as phases finish)

## References

* Basu, S., Banerjee, A., Mooney, R. J. (2002). Semi-supervised clustering by seeding. ICML.
* Basu, S., Banerjee, A., Mooney, R. J. (2004). Active semi-supervision for pairwise
  constrained clustering. SDM.
* Bengio, Y., Paiement, J.-F., Vincent, P., et al. (2004). Out-of-sample extensions for LLE,
  Isomap, MDS, eigenmaps, and spectral clustering. NIPS.
* Campello, R. J. G. B., Moulavi, D., Sander, J. (2013). Density-based clustering based on
  hierarchical density estimates. PAKDD.
* Celeux, G., Govaert, G. (1992). A classification EM algorithm for clustering and two
  stochastic versions. Computational Statistics & Data Analysis 14:315-332.
* Chitta, R., Jin, R., Havens, T. C., Jain, A. K. (2011). Approximate kernel k-means. KDD.
* Dasgupta, S., Frost, N., Moshkovitz, M., Rashtchian, C. (2020). Explainable k-means and
  k-medians clustering. ICML.
* de Amorim, R. C., Mirkin, B. (2012). Minkowski metric, feature weighting and anomalous
  cluster initializing in K-Means clustering. Pattern Recognition 45:1061-1075.
* Dudoit, S., Fridlyand, J. (2003). Bagging to improve the accuracy of a clustering procedure.
  Bioinformatics 19:1090-1099.
* Ertoz, L., Steinbach, M., Kumar, V. (2003). Finding clusters of different sizes, shapes, and
  densities in noisy, high dimensional data. SDM.
* Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). A density-based algorithm for
  discovering clusters in large spatial databases with noise. KDD.
* Fern, X. Z., Brodley, C. E. (2003). Random projection for high dimensional data clustering:
  a cluster ensemble approach. ICML.
* Fred, A. L. N., Jain, A. K. (2005). Combining multiple clusterings using evidence
  accumulation. IEEE TPAMI 27:835-850.
* Frost, N., Moshkovitz, M., Rashtchian, C. (2020). ExKMC: expanding explainable k-means
  clustering. arXiv:2006.02399.
* Gustafson, D. E., Kessel, W. C. (1979). Fuzzy clustering with a fuzzy covariance matrix.
  IEEE CDC.
* Huang, J. Z., Ng, M. K., Rong, H., Li, Z. (2005). Automated variable weighting in k-means
  type clustering. IEEE TPAMI 27:657-668.
* Jarvis, R. A., Patrick, E. A. (1973). Clustering using a similarity measure based on shared
  near neighbors. IEEE Trans. Computers C-22:1025-1034.
* Jing, L., Ng, M. K., Huang, J. Z. (2007). An entropy weighting k-means algorithm for subspace
  clustering of high-dimensional sparse data. IEEE TKDE 19:1026-1041.
* Lance, G. N., Williams, W. T. (1967). A general theory of classificatory sorting strategies.
  The Computer Journal 9:373-380.
* Mojena, R. (1977). Hierarchical grouping methods and stopping rules: an evaluation. The
  Computer Journal 20:359-363.
* Ng, A. Y., Jordan, M. I., Weiss, Y. (2002). On spectral clustering: analysis and an
  algorithm. NIPS.
* Strehl, A., Ghosh, J. (2002). Cluster ensembles: a knowledge reuse framework for combining
  multiple partitions. JMLR 3:583-617.
* Wagstaff, K., Cardie, C., Rogers, S., Schroedl, S. (2001). Constrained k-means clustering
  with background knowledge. ICML.
