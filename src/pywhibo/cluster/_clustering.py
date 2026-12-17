"""WhiBo generic representative-based clustering as a scikit-learn clusterer."""

from __future__ import annotations

import functools
import numbers

import numpy as np
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    TransformerMixin,
    clone,
)
from sklearn.utils import check_random_state
from sklearn.utils._available_if import available_if
from sklearn.utils.validation import check_is_fitted, validate_data

from .._registry import normalize_name, registries
from . import _numba
from ._adaptive import (
    CLUSTER_SHAPE,
    FEATURE_WEIGHTING,
    WEIGHTABLE_DISTANCES,
    ClusterShape,
    FeatureWeighting,
    _onehot,
    gaussian_log_likelihood,
    gaussian_memberships,
)
from ._representation import AFFINITIES, KERNELS, REPRESENTATION, KernelMap, SpectralMap
from ._constraints import (
    CONSTRAINTS,
    ConstrainedAssignment,
    Constraints,
    partial_labels,
    seed_centers,
)
from ._components import (
    ASSIGNMENT,
    CATEGORICAL_DISTANCE,
    CLUSTER_SELECTION,
    DETERMINISTIC_INITIALIZATIONS,
    DISTANCE,
    EMPTY_CLUSTER,
    EVALUATION,
    INITIALIZATION,
    MERGE,
    NORMALIZATION,
    REFINEMENT,
    SEQUENTIAL_UPDATES,
    SINGLE_RUN_INITIALIZATIONS,
    SOFT_ASSIGNMENTS,
    SPLIT_DECISION,
    UPDATE,
    IVANOVIC_DISTANCES,
    BregmanMetric,
    IvanovicMetric,
    MixedMetric,
    MixedUpdate,
    ScipyMetric,
    assign_hard,
    bind,
    default_temperature,
    entropy_memberships,
    fuzzy_memberships,
    noise_threshold,
    normalization_fit,
    normalization_transform,
    pairwise,
    pick_medoid,
    resolve_metric,
)


def _kernel_medoid(members, metric, metric_id):
    """``"medoid"`` update with the numba kernel (no m x m distance matrix)."""
    if len(members) == 1:
        return members[0]
    costs = _numba.medoid_costs(np.ascontiguousarray(members, dtype=np.float64), metric_id)
    return members[pick_medoid(costs)]


def _is_missing(value):
    return value is None or (isinstance(value, float) and value != value)


def _canonical(registry, value):
    """Canonical name of a component given by name, or None for callables and None."""
    if value is None or not isinstance(value, str):
        return None
    return registry.canonical(value)


def cluster_component_grid():
    """Parameter grid of the component space of Vukicevic et al. (2012).

    7 initializations x 4 distances x 3 updates x 6 evaluations x 2
    refinements = 1008 divisive algorithms (set ``max_clusters`` to use the
    evaluation and refinement components).
    """
    return {
        "initialization": ["diana", "random", "xmeans", "gmeans", "pca", "kmeans++", "forgy"],
        "distance": ["euclidean", "manhattan", "correlation", "cosine"],
        "update": ["mean", "median", "online"],
        "evaluation": ["aic", "bic", "silhouette", "compact", "xb", "connectivity"],
        "refinement": ["local", "global"],
    }


class WhiBoClustering(ClassNamePrefixFeaturesOutMixin, ClusterMixin, TransformerMixin, BaseEstimator):
    """White-box representative-based clustering built from reusable components.

    Implements the generic clustering (GC) algorithm of the WhiBo framework
    (Delibasic et al., 2012; Vukicevic et al., 2012), extended with the
    sub-problems of later representative-based algorithms:

    1. *Initialization*: ``initialization`` places ``n_clusters``
       representatives.
    2. *Refinement*: objects are assigned to representatives with
       ``assignment`` under ``distance`` and representatives are recomputed
       with ``update`` (batch, one object at a time for ``update="online"``,
       or in random batches for ``update="minibatch"``) until the assignment
       is stable. ``empty_cluster`` decides what happens to representatives
       that lose all their objects.
    3. *Hierarchical division* (only when ``max_clusters > n_clusters``):
       clusters, in the order given by ``cluster_selection``, are split in two
       with ``initialization`` and the two children are refined on the
       cluster's data. With ``refinement="global"`` the whole partition is
       then refined again with all representatives. ``split_decision``
       accepts a split: by default the candidate that most improves
       ``evaluation`` of the whole partition is kept. Division repeats until
       ``max_clusters`` is reached or no split is accepted.
    4. *Merging* (only when ``merge`` is set): close representatives are
       merged, ISODATA style, and the partition is refined once more.

    With the default parameters this is k-means with k-means++ seeding.

    .. note::
       With ``max_clusters`` set, ``n_clusters`` is the *minimum* number of
       clusters, so ``n_clusters_`` can exceed ``n_clusters``. Merging can
       reduce the number of clusters below ``n_clusters``.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of representatives created by the initialization (``minK``);
        the number of clusters when ``max_clusters`` is None.
    max_clusters : int, default=None
        Upper bound for the hierarchical division phase (``maxK``). None
        disables it, giving a partitional algorithm with ``n_clusters``
        clusters.
    normalization : str or transformer, default=None
        Sub-problem *Normalize data* (numerical features only): ``"z"``,
        ``"minmax"``, ``"l1"``, ``"l2"``, ``"linf"``, ``"mean"``,
        ``"decimal_scaling"``, ``"sigmoid"``, ``"softmax"``,
        ``"non_monotonic"``, ``"comprehensive"``, ``"robust"`` (median and
        interquartile range), ``"yeo_johnson"`` (Yeo-Johnson power transform
        with maximum-likelihood lambdas, then z-scores), or any scikit-learn
        transformer.
    initialization : str or callable, default="kmeans++"
        Sub-problem *Initialize representatives*: ``"random"``, ``"forgy"``,
        ``"kmeans++"``, ``"kkz"``, ``"quantile"``, ``"ccia"``, ``"pca"``,
        ``"xmeans"``, ``"gmeans"``, ``"agnes"``, ``"ward"``, ``"diana"``,
        ``"greedy_kmeans++"``, ``"var_part"``, ``"kaufman"`` (PAM BUILD),
        ``"anomalous_pattern"`` (the ``n_clusters`` largest anomalous patterns
        of iK-means), or a callable ``f(X, k, rng, metric)``.
    distance : str or callable, default="euclidean"
        Sub-problem *Measure distance*: ``"euclidean"``,
        ``"squared_euclidean"``, ``"manhattan"``, ``"chebyshev"``,
        ``"canberra"``, ``"cosine"``, ``"correlation"``, ``"sorensen"``,
        ``"minkowski"`` (with ``minkowski_p``), ``"mahalanobis"`` (inverse
        covariance of the training data), ``"jensen_shannon"`` (non-negative
        data), ``"kl_divergence"`` (generalized I-divergence, non-negative
        data), ``"itakura_saito"`` (strictly positive data), ``"ivanovic"``
        (Ivanovic I-distance), ``"ivanovic_squared"`` (Jeremic's
        I2-distance), or a callable ``f(u, v)``. The two Bregman divergences
        are not symmetric: they are computed from the object to the
        representative. The I-distances weight the features by standard
        deviations and partial correlations of the training data, in the
        order set by ``ivanovic_order``.
    update : str or callable, default="mean"
        Sub-problem *Update representatives*: ``"mean"``, ``"median"``,
        ``"medoid"``, ``"trimmed_mean"``, ``"geometric_mean"``,
        ``"harmonic_mean"``, ``"quadratic_mean"``, ``"trimean"``,
        ``"midhinge"``, ``"midrange"``, ``"spherical"``,
        ``"geometric_median"``, ``"lp_center"`` (Minkowski centre for
        ``minkowski_p``), ``"online"`` (MacQueen), ``"minibatch"`` (Sculley,
        with ``batch_size``), or a callable ``f(members, metric)``.
    evaluation : str or callable, default=None
        Sub-problem *Evaluate clusters*: ``"aic"``, ``"bic"``,
        ``"silhouette"``, ``"compact"``, ``"xb"``, ``"connectivity"``,
        ``"calinski_harabasz"``, ``"davies_bouldin"``, ``"gap"`` (with
        ``gap_references``), ``"dunn"``, ``"pbm"``, ``"s_dbw"``,
        ``"stability"``, ``"generalized_dunn"`` (gD33), ``"cop"``,
        ``"c_index"``, ``"simplified_silhouette"``, or a callable ``f(X,
        labels, centers, metric, cache)`` (higher is better; indices where
        smaller is better are negated). It guides the hierarchical division
        and the ``"closest"`` and ``"ward"`` merges and chooses the best of
        the ``n_init`` runs.
        If None, division and merging use ``"bic"`` and runs are compared by
        ``inertia_``.
    refinement : {"local", "global"}, default="local"
        Sub-problem *Refine after a split*: how clusters are refined after a
        binary split in the division phase.
    split_decision : str or callable, default="global"
        Sub-problem *Decide on a split*: ``"global"`` (the split must improve
        ``evaluation`` of the whole partition), ``"xmeans_bic"`` (local BIC of
        parent against children, X-means), ``"gmeans"`` (Anderson-Darling
        test at ``gmeans_alpha``, G-means), ``"duda_hart"`` (Je(2)/Je(1)
        ratio), ``"pseudo_t2"`` (pseudo t^2), ``"beale"`` (Beale's F test), or
        a callable
        ``f(X_cluster, parent_center, child_centers, child_labels, metric) ->
        (accept, priority)``.
    cluster_selection : str or callable, default="all"
        Sub-problem *Choose cluster to split*: ``"all"`` tries every cluster
        and keeps the best accepted split; ``"largest_sse"``,
        ``"largest_size"`` and ``"largest_diameter"`` try clusters in that
        order and take the first accepted split; a callable
        ``f(X, labels, centers, metric)`` returns the order.
    assignment : str or callable, default="hard"
        Sub-problem *Assign objects*: ``"hard"`` (nearest representative),
        ``"fuzzy"`` (fuzzy c-means with ``fuzzifier``; ``update`` must be
        ``"mean"`` or ``"spherical"``), ``"trimmed"`` (the ``trim_fraction``
        farthest objects get label -1), ``"balanced"`` (at most
        ``ceil(n / k)`` objects per cluster), ``"entropy"`` (soft
        memberships proportional to ``exp(-d^2 / temperature)``; ``update``
        must be ``"mean"`` or ``"spherical"``), ``"noise_cluster"`` (objects
        farther than the noise distance from every representative get label
        -1), ``"gaussian"`` (posterior memberships of a Gaussian mixture,
        EM, with the covariances of ``cluster_shape``, ``"full"`` when it is
        None), or a callable ``f(D) -> labels`` on the
        distance matrix. The division and merge phases work
        with hard assignments; the configured assignment is then applied
        once more to the final representatives.
    empty_cluster : {"keep", "farthest", "drop"}, default="keep"
        Sub-problem *Handle empty clusters* during batch refinement: keep the
        old representative, move it to the object farthest from its
        representative, or remove it.
    merge : {"closest", "ward", "threshold"} or None, default=None
        Sub-problem *Merge clusters*: ``"closest"`` merges the two closest
        representatives while ``evaluation`` improves; ``"ward"`` merges the
        pair with the smallest Ward cost ``n_a n_b / (n_a + n_b) d(c_a,
        c_b)^2`` while ``evaluation`` improves; ``"threshold"``
        merges representatives closer than ``merge_threshold`` times the
        mean object-to-representative distance. None disables merging.
    feature_weighting : {"wkmeans", "ewkm", "minkowski_weighted"} or None, default=None
        Sub-problem *Weight features*: weights learned together with the
        representatives, alternating with the assignment and the update.
        ``"wkmeans"`` (Huang et al., 2005) learns one weight per feature with
        exponent ``weight_exponent``; ``"ewkm"`` (Jing et al., 2007) one
        weight per feature and cluster, regularised by ``weight_entropy``;
        ``"minkowski_weighted"`` (MWK-means, de Amorim & Mirkin, 2012) one
        weight per feature and cluster with the Minkowski exponent. The
        per-feature dissimilarity is ``|x_j - c_j|^p`` with ``p`` from
        ``distance``: 2 for ``"euclidean"`` and ``"squared_euclidean"``, 1
        for ``"manhattan"``, ``minkowski_p`` for ``"minkowski"``; other
        distances are refused. The weights are stored in
        ``feature_weights_``. Evaluations, initializations and split decisions
        compare objects with the unweighted ``distance``.
    cluster_shape : {"spherical", "diagonal", "full", "tied", "gustafson_kessel"} or None, default=None
        Sub-problem *Model cluster shape*: Gaussian clusters with their own
        covariance matrices (regularised by ``reg_covar``) and proportions.
        For the first four the cost of an object is the classification
        likelihood ``(x - c_k)' S_k^-1 (x - c_k) + log det S_k - 2 log pi_k``:
        with the ``"hard"`` assignment this is classification EM (Celeux &
        Govaert, 1992) and with ``assignment="gaussian"`` EM for a Gaussian
        mixture. ``"gustafson_kessel"`` scales every covariance to determinant
        1 (Gustafson & Kessel, 1979): a positive Mahalanobis-type distance
        that also works with ``assignment="fuzzy"``. Needs
        ``distance="euclidean"`` or ``"squared_euclidean"`` and
        ``update="mean"``. The fitted shapes are in ``covariances_`` and
        ``weights_``.
    constraints : {"cop", "pck", "seeded", "seed_constrained"} or None, default=None
        Sub-problem *Apply constraints* (semi-supervised clustering), with
        the background knowledge given to ``fit``: ``must_link`` and
        ``cannot_link`` pairs of object indices and/or partial labels ``y``
        (-1 for unlabelled objects; equal labels must-link, different labels
        cannot-link). ``"cop"`` keeps the constraints in every assignment
        (COP-k-means, Wagstaff et al., 2001), ``"pck"`` penalises violations
        by ``constraint_weight`` (PCK-means, Basu et al., 2004),
        ``"seeded"`` starts from one representative per labelled class and
        ``"seed_constrained"`` also keeps the labelled objects in their
        class's cluster (Basu et al., 2002). Must-linked objects are assigned
        together. Needs the hard assignment and a batch update, and does not
        combine with division or merging.
    representation : {"kernel", "spectral"} or None, default=None
        Sub-problem *Choose representation space*: the space in which objects
        are assigned and representatives live, after normalization.
        ``"kernel"`` maps the objects into the feature space of ``kernel``
        (Nystroem map with up to ``n_landmarks`` landmarks): with the
        Euclidean distance and mean update this is kernel k-means, exact
        when every object is a landmark. ``"spectral"`` uses the normalized
        spectral embedding of Ng, Jordan & Weiss (2002) with ``affinity``,
        one dimension per cluster (``max_clusters`` or ``n_clusters``); new
        objects are embedded by the Nystroem extension. ``cluster_centers_``
        are then points of the representation space. Numerical features only.
    categorical_features : "auto", None, array-like of int, str or bool, default="auto"
        Which features are categorical. ``"auto"`` treats object, string,
        category and boolean columns of a pandas DataFrame as categorical.
        Categories are coded as integers (``categories_``); categorical
        representatives are modes (or medoids with ``update="medoid"``).
        Missing values in categorical features are not supported.
    categorical_distance : {"kprototypes", "matching", "gower"}, default="kprototypes"
        Sub-problem *Measure distance (categorical)*, used when there are
        categorical features: numerical ``distance`` plus
        ``categorical_gamma`` x mismatches (Huang's k-prototypes, exact with
        ``distance="squared_euclidean"``), numerical distance plus mismatches,
        or the Gower distance.
    fuzzifier : float, default=2.0
        Fuzzifier ``m > 1`` of the ``"fuzzy"`` assignment.
    trim_fraction : float, default=0.05
        Fraction of objects left unassigned by the ``"trimmed"`` assignment.
    batch_size : int, default=1024
        Batch size of the ``"minibatch"`` update.
    minkowski_p : float, default=2.0
        Order ``p`` of the ``"minkowski"`` distance.
    ivanovic_order : {"correlation", "given"} or array-like, default="correlation"
        Order in which the features enter the ``"ivanovic"`` and
        ``"ivanovic_squared"`` distances. ``"correlation"`` orders them by
        decreasing absolute correlation with the I-distance, repeated until
        the order is stable (Jeremic et al.); ``"given"`` keeps the column
        order; an array gives the feature indices, most important first. The
        order used is stored in ``ivanovic_order_``.
    gmeans_alpha : float, default=1e-4
        Significance level of the ``"gmeans"`` split decision.
    split_alpha : float, default=None
        Significance level of the ``"duda_hart"``, ``"pseudo_t2"`` and
        ``"beale"`` split decisions. None means the classic choices: the
        critical standard score ``z = 3.20`` of Milligan & Cooper (1985) for
        Duda-Hart and pseudo t^2, and 0.1 for Beale (as in NbClust); a value
        sets ``z = Phi^-1(1 - split_alpha)``, respectively Beale's level.
    temperature : float, default=None
        Temperature ``T > 0`` of the ``"entropy"`` assignment, on the scale of
        squared distances. None sets it, at the start of each refinement, to
        the mean squared distance of the objects to their nearest
        representative divided by the number of features (a per-feature
        within-cluster variance). Large values pull all representatives
        together; small values approach hard assignment.
    noise_distance : float, default=None
        Distance ``delta`` of the noise prototype of the ``"noise_cluster"``
        assignment. None derives it from the data with ``noise_factor``.
    noise_factor : float, default=3.0
        With ``noise_distance=None``, ``delta`` is ``noise_factor`` (>= 1)
        times the mean distance of the non-noise objects to their nearest
        representative, recomputed at every assignment.
    merge_threshold : float, default=1.0
        Relative distance threshold of the ``"threshold"`` merge.
    gap_references : int, default=10
        Number of reference data sets of the ``"gap"`` evaluation.
    categorical_gamma : float, default=None
        Weight of categorical mismatches in the ``"kprototypes"`` distance;
        None means half the mean standard deviation of the (normalized)
        numerical features.
    weight_exponent : float, default=2.0
        Exponent ``beta > 1`` of the ``"wkmeans"`` feature weights.
    weight_entropy : float, default=0.1
        Entropy regularisation ``gamma > 0`` of the ``"ewkm"`` weights, on the
        scale of a feature's within-cluster variance (the dispersions are
        averaged over the cluster; with z-normalized data 0.05-0.3 works
        well): small values concentrate a cluster's weight on few features,
        large values spread it evenly.
    reg_covar : float, default=1e-6
        Added to the diagonal of every covariance matrix of ``cluster_shape``.
    constraint_weight : float, default=1.0
        Penalty of a violated constraint in ``"pck"``, in units of the mean
        distance of the objects to their nearest representative.
    kernel : str, default="rbf"
        Kernel of ``representation="kernel"``: a scikit-learn pairwise kernel
        (``"rbf"``, ``"laplacian"``, ``"polynomial"``, ``"sigmoid"``,
        ``"chi2"``, ``"additive_chi2"``, ``"cosine"``, ``"linear"``).
    kernel_gamma : float, default=None
        ``gamma`` of the kernel and of the ``"rbf"`` affinity; None means
        ``1 / (n_features * var(X))``.
    n_landmarks : int, default=300
        Maximal number of landmarks of the kernel feature map.
    affinity : {"nearest_neighbors", "rbf"}, default="nearest_neighbors"
        Affinity of ``representation="spectral"``: the symmetrised
        ``n_neighbors`` nearest-neighbour graph, or the RBF kernel.
    n_neighbors : int, default=10
        Neighbours of the ``"nearest_neighbors"`` affinity.
    n_init : "auto" or int, default="auto"
        Number of runs with different random seeds. ``"auto"`` means 1 for
        deterministic initializations and ``"kmeans++"``, and 10 otherwise.
    max_iter : int, default=300
        Maximal number of refinement iterations (epochs for ``"online"`` and
        ``"minibatch"``).
    tol : float, default=1e-6
        Refinement stops when no representative moves more than ``tol``.
    engine : {"auto", "numpy", "numba"}, default="auto"
        Implementation of the sequential ``"online"`` update and of the
        ``"medoid"`` update. ``"numba"`` uses compiled kernels (requires
        ``numba``, e.g. ``pip install pywhibo[fast]``) for the built-in
        distances; ``"auto"`` uses them when numba is installed. Custom
        distance callables, parametrised distances and categorical data
        always use NumPy/SciPy.
    random_state : int, RandomState instance or None, default=None

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters_, n_features)
        Representatives, in the normalized space (categorical features hold
        category codes, see ``categories_``).
    labels_ : ndarray of shape (n_samples,)
        Cluster of each training sample (-1 for objects left out by the
        ``"trimmed"`` assignment and for noise of the ``"noise_cluster"``
        assignment).
    n_clusters_ : int
        Number of clusters found.
    inertia_ : float
        Sum of distances of the assigned samples to their representative.
    n_iter_ : int
        Refinement iterations of the initial refinement of the best run.
    evaluation_history_ : list of (int, float)
        ``(number of clusters, evaluation)`` after each step of the division
        and merge phases of the best run (empty when no evaluation is used).
    membership_ : ndarray of shape (n_samples, n_clusters_)
        Soft memberships; only with ``assignment="fuzzy"``, ``"entropy"`` or
        ``"gaussian"``.
    feature_weights_ : ndarray of shape (n_clusters_, n_features)
        Feature weights of each cluster (equal rows for ``"wkmeans"``); only
        with ``feature_weighting``.
    covariances_ : ndarray
        Covariances of ``cluster_shape``, shaped as in scikit-learn's
        ``GaussianMixture``: ``(n_clusters_,)`` spherical,
        ``(n_clusters_, n_features)`` diagonal, ``(n_features, n_features)``
        tied, ``(n_clusters_, n_features, n_features)`` full and
        Gustafson-Kessel.
    weights_ : ndarray of shape (n_clusters_,)
        Cluster proportions; only with ``cluster_shape``.
    log_likelihood_ : float
        Log-likelihood of the Gaussian mixture; only with
        ``assignment="gaussian"``.
    n_violations_ : int
        Violated constraints of the final partition (split must-link groups
        plus violated cannot-links); only with ``constraints``.
    classes_ : ndarray
        Classes of the partial labels; with ``"seeded"`` and
        ``"seed_constrained"`` cluster ``i`` was seeded by ``classes_[i]``.
    temperature_ : float
        Temperature used in the last refinement; only with
        ``assignment="entropy"``.
    noise_distance_ : float
        Noise distance of the final assignment; ``predict`` gives -1 to
        samples farther than it from every representative. Only with
        ``assignment="noise_cluster"``.
    trim_radius_ : float
        Largest distance of an assigned object to its representative;
        ``predict`` gives -1 beyond it. Only with ``assignment="trimmed"``.
    categorical_features_ : ndarray of bool of shape (n_features_in_,)
    categories_ : list of ndarray or None
        Categories of each categorical feature (None for numerical ones).
    n_features_in_ : int
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Defined only when ``X`` has string feature names.

    Examples
    --------
    >>> from sklearn.datasets import make_blobs
    >>> from pywhibo import WhiBoClustering
    >>> X, _ = make_blobs(n_samples=400, centers=5, random_state=1)
    >>> model = WhiBoClustering(n_clusters=2, max_clusters=10, initialization="gmeans",
    ...                         evaluation="bic", random_state=0).fit(X)
    >>> model.n_clusters_
    5
    """

    def __init__(
        self,
        n_clusters=3,
        max_clusters=None,
        normalization=None,
        initialization="kmeans++",
        distance="euclidean",
        update="mean",
        evaluation=None,
        refinement="local",
        split_decision="global",
        cluster_selection="all",
        assignment="hard",
        empty_cluster="keep",
        merge=None,
        feature_weighting=None,
        cluster_shape=None,
        constraints=None,
        representation=None,
        categorical_features="auto",
        categorical_distance="kprototypes",
        fuzzifier=2.0,
        trim_fraction=0.05,
        batch_size=1024,
        minkowski_p=2.0,
        ivanovic_order="correlation",
        gmeans_alpha=1e-4,
        split_alpha=None,
        temperature=None,
        noise_distance=None,
        noise_factor=3.0,
        merge_threshold=1.0,
        gap_references=10,
        categorical_gamma=None,
        weight_exponent=2.0,
        weight_entropy=0.1,
        reg_covar=1e-6,
        constraint_weight=1.0,
        kernel="rbf",
        kernel_gamma=None,
        n_landmarks=300,
        affinity="nearest_neighbors",
        n_neighbors=10,
        n_init="auto",
        max_iter=300,
        tol=1e-6,
        engine="auto",
        random_state=None,
    ):
        self.n_clusters = n_clusters
        self.max_clusters = max_clusters
        self.normalization = normalization
        self.initialization = initialization
        self.distance = distance
        self.update = update
        self.evaluation = evaluation
        self.refinement = refinement
        self.split_decision = split_decision
        self.cluster_selection = cluster_selection
        self.assignment = assignment
        self.empty_cluster = empty_cluster
        self.merge = merge
        self.feature_weighting = feature_weighting
        self.cluster_shape = cluster_shape
        self.constraints = constraints
        self.representation = representation
        self.categorical_features = categorical_features
        self.categorical_distance = categorical_distance
        self.fuzzifier = fuzzifier
        self.trim_fraction = trim_fraction
        self.batch_size = batch_size
        self.minkowski_p = minkowski_p
        self.ivanovic_order = ivanovic_order
        self.gmeans_alpha = gmeans_alpha
        self.split_alpha = split_alpha
        self.temperature = temperature
        self.noise_distance = noise_distance
        self.noise_factor = noise_factor
        self.merge_threshold = merge_threshold
        self.gap_references = gap_references
        self.categorical_gamma = categorical_gamma
        self.weight_exponent = weight_exponent
        self.weight_entropy = weight_entropy
        self.reg_covar = reg_covar
        self.constraint_weight = constraint_weight
        self.kernel = kernel
        self.kernel_gamma = kernel_gamma
        self.n_landmarks = n_landmarks
        self.affinity = affinity
        self.n_neighbors = n_neighbors
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.engine = engine
        self.random_state = random_state

    @classmethod
    def _search_parameters(cls):
        """Default component search space: parameter -> candidate values.

        One entry per catalogued sub-problem (``None`` included for optional
        ones) plus the parameters that only matter with a particular
        component (from the catalogue's ``search`` field).
        """
        space = {}
        for registry in registries("cluster"):
            if not registry.searchable or registry.parameter is None:
                continue
            names = [c.name for c in registry if normalize_name(c.name) != "none"]
            space[registry.parameter] = ([None] if registry.optional else []) + names
            for component in registry:
                for param, values in component.search.items():
                    space.setdefault(param, list(values))
        return space

    # ------------------------------------------------------------------
    # Parameters, input and normalization
    # ------------------------------------------------------------------

    def _check_params(self, n_samples):
        def int_at_least(name, value, low):
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        def real_in(name, value, low, high, low_open=False, high_open=True):
            ok = isinstance(value, numbers.Real) and not isinstance(value, bool)
            if ok:
                ok = (value > low if low_open else value >= low) and (
                    value < high if high_open else value <= high)
            if not ok:
                raise ValueError(f"{name} must be a number in "
                                 f"{'(' if low_open else '['}{low}, {high}"
                                 f"{')' if high_open else ']'}, got {value!r}.")

        int_at_least("n_clusters", self.n_clusters, 1)
        int_at_least("max_iter", self.max_iter, 1)
        int_at_least("batch_size", self.batch_size, 1)
        int_at_least("gap_references", self.gap_references, 1)
        if self.max_clusters is not None:
            int_at_least("max_clusters", self.max_clusters, self.n_clusters)
        if self.n_init != "auto":
            int_at_least("n_init", self.n_init, 1)
        if self.refinement not in ("local", "global"):
            raise ValueError("refinement must be 'local' or 'global'.")
        if self.tol < 0:
            raise ValueError("tol must be >= 0.")
        if self.engine not in ("auto", "numpy", "numba"):
            raise ValueError("engine must be 'auto', 'numpy' or 'numba'.")
        if self.engine == "numba" and not _numba.AVAILABLE:
            raise ImportError("engine='numba' requires numba: pip install numba")
        real_in("fuzzifier", self.fuzzifier, 1, np.inf, low_open=True)
        real_in("trim_fraction", self.trim_fraction, 0, 1)
        real_in("minkowski_p", self.minkowski_p, 0, np.inf, low_open=True)
        real_in("gmeans_alpha", self.gmeans_alpha, 0, 1, low_open=True)
        if self.split_alpha is not None:
            real_in("split_alpha", self.split_alpha, 0, 1, low_open=True)
        if self.temperature is not None:
            real_in("temperature", self.temperature, 0, np.inf, low_open=True)
        if self.noise_distance is not None:
            real_in("noise_distance", self.noise_distance, 0, np.inf, low_open=True)
        real_in("noise_factor", self.noise_factor, 1, np.inf)
        real_in("merge_threshold", self.merge_threshold, 0, np.inf, low_open=True)
        if self.categorical_gamma is not None:
            real_in("categorical_gamma", self.categorical_gamma, 0, np.inf)
        real_in("weight_exponent", self.weight_exponent, 1, np.inf, low_open=True)
        real_in("weight_entropy", self.weight_entropy, 0, np.inf, low_open=True)
        real_in("reg_covar", self.reg_covar, 0, np.inf)
        real_in("constraint_weight", self.constraint_weight, 0, np.inf)
        int_at_least("n_landmarks", self.n_landmarks, 1)
        int_at_least("n_neighbors", self.n_neighbors, 1)
        if self.kernel_gamma is not None:
            real_in("kernel_gamma", self.kernel_gamma, 0, np.inf, low_open=True)
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {', '.join(KERNELS)}, got {self.kernel!r}.")
        if self.affinity not in AFFINITIES:
            raise ValueError(f"affinity must be one of {', '.join(AFFINITIES)}, "
                             f"got {self.affinity!r}.")
        for registry, value in ((EMPTY_CLUSTER, self.empty_cluster), (MERGE, self.merge),
                                (CATEGORICAL_DISTANCE, self.categorical_distance)):
            if value is None and registry.optional:
                continue
            if not isinstance(value, str):
                raise ValueError(f"{registry.parameter} must be one of "
                                 f"{', '.join(registry.names())}, got {value!r}.")
            registry.canonical(value)
        if n_samples < self.n_clusters:
            raise ValueError(f"n_samples={n_samples} should be >= n_clusters={self.n_clusters}.")

    def _auto_categorical(self, X):
        dtypes = getattr(X, "dtypes", None)
        if dtypes is None or not hasattr(X, "columns"):
            return None
        return np.array([getattr(dt, "kind", "O") in "OSUb" for dt in dtypes], dtype=bool)

    def _resolve_categorical(self, spec, n_features):
        if spec is None:
            return np.zeros(n_features, dtype=bool)
        spec = np.asarray(spec)
        if spec.dtype == bool:
            if spec.shape != (n_features,):
                raise ValueError(
                    f"categorical_features mask has shape {spec.shape}, expected ({n_features},)."
                )
            return spec.copy()
        mask = np.zeros(n_features, dtype=bool)
        for item in spec.ravel():
            if isinstance(item, str):
                names = getattr(self, "feature_names_in_", None)
                if names is None or item not in list(names):
                    raise ValueError(f"categorical feature {item!r} is not a column name of X.")
                mask[list(names).index(item)] = True
            elif isinstance(item, numbers.Integral):
                if not -n_features <= item < n_features:
                    raise ValueError(f"categorical feature index {item} is out of range.")
                mask[item] = True
            else:
                raise ValueError(f"Invalid categorical feature specification {item!r}.")
        return mask

    def _encode(self, X_obj, reset):
        """Turn validated input into a float matrix with category codes."""
        n, d = X_obj.shape
        out = np.empty((n, d), dtype=np.float64)
        if reset:
            self._category_maps = [None] * d
            self.categories_ = [None] * d
        for j in range(d):
            col = X_obj[:, j]
            if self.categorical_features_[j]:
                if reset:
                    if any(_is_missing(v) for v in col):
                        raise ValueError(
                            f"Categorical feature {j} contains missing values; "
                            "impute them or encode them as their own category."
                        )
                    values = list(dict.fromkeys(col.tolist()))
                    try:
                        values = sorted(values)
                    except TypeError:
                        values = sorted(values, key=str)
                    self.categories_[j] = np.array(values, dtype=object)
                    self._category_maps[j] = {v: i for i, v in enumerate(values)}
                mapping = self._category_maps[j]
                out[:, j] = [-1 if _is_missing(v) else mapping.get(v, -1) for v in col.tolist()]
            else:
                try:
                    out[:, j] = col.astype(np.float64)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Feature {j} is not numerical; declare it in categorical_features. ({exc})"
                    ) from None
                if not np.isfinite(out[:, j]).all():
                    raise ValueError(f"Input X contains NaN or infinity in feature {j}.")
        return out

    def _validate_X(self, X, reset=True):
        if reset:
            auto = None
            if isinstance(self.categorical_features, str):
                if self.categorical_features != "auto":
                    raise ValueError("categorical_features must be 'auto', None, or a list/mask.")
                auto = self._auto_categorical(X)
                any_cat = auto is not None and bool(auto.any())
            else:
                any_cat = self.categorical_features is not None
        else:
            any_cat = bool(self.categorical_features_.any())

        kwargs = dict(dtype=None, ensure_all_finite=False) if any_cat else dict(dtype=np.float64)
        X_val = validate_data(self, X, reset=reset, **kwargs)

        if reset:
            if isinstance(self.categorical_features, str):
                self.categorical_features_ = (
                    auto if auto is not None else np.zeros(X_val.shape[1], dtype=bool)
                )
            else:
                self.categorical_features_ = self._resolve_categorical(
                    self.categorical_features, X_val.shape[1]
                )
        if self.categorical_features_.any():
            X_val = self._encode(np.asarray(X_val, dtype=object), reset)
        elif reset:
            self.categories_ = [None] * X_val.shape[1]
        return X_val

    def _fit_normalization(self, X):
        spec = self.normalization
        if spec is None or (isinstance(spec, str) and normalize_name(spec) in ("none", "no")):
            self._norm = None
        elif isinstance(spec, str):
            NORMALIZATION.canonical(spec)  # raises a helpful error for unknown names
            self._norm = normalization_fit(spec, X)
        elif hasattr(spec, "fit") and hasattr(spec, "transform"):
            self._norm = clone(spec).fit(X)
        else:
            raise TypeError("normalization must be None, a name, or a scikit-learn transformer.")

    def _normalize_numeric(self, X):
        if self._norm is None:
            return X
        if isinstance(self._norm, dict):
            return normalization_transform(X, self._norm)
        return np.asarray(self._norm.transform(X), dtype=np.float64)

    def _normalize(self, X):
        cat = self.categorical_features_
        if not cat.any():
            return self._normalize_numeric(X)
        X = X.copy()
        if (~cat).any():
            X[:, ~cat] = self._normalize_numeric(X[:, ~cat])
        return X

    def _resolved_n_init(self):
        if self.n_init != "auto":
            return int(self.n_init)
        if callable(self.initialization):
            return 1
        name = INITIALIZATION.canonical(self.initialization)
        return 1 if name in DETERMINISTIC_INITIALIZATIONS | SINGLE_RUN_INITIALIZATIONS else 10

    def _fit_metric(self, X):
        """Distance component, with parameters estimated from the normalized data."""
        metric = resolve_metric(self.distance)
        cat = self._space_cat
        Xnum = X[:, ~cat]
        if isinstance(metric, str) and metric == "minkowski":
            metric = ScipyMetric("minkowski", p=float(self.minkowski_p))
        elif isinstance(metric, str) and metric == "mahalanobis":
            if len(Xnum) > 1 and Xnum.shape[1]:
                VI = np.linalg.pinv(np.atleast_2d(np.cov(Xnum, rowvar=False)))
            else:
                VI = np.eye(Xnum.shape[1])
            metric = ScipyMetric("mahalanobis", VI=VI)
        elif isinstance(metric, str) and metric in IVANOVIC_DISTANCES:
            metric = IvanovicMetric.fit(Xnum, squared=IVANOVIC_DISTANCES[metric],
                                        order=self.ivanovic_order)
            numeric = np.flatnonzero(~cat)
            self.ivanovic_order_ = numeric[metric.order]
        elif isinstance(metric, str) and metric == "jensenshannon" and np.any(Xnum < 0):
            raise ValueError(
                "The 'jensen_shannon' distance needs non-negative data; use a normalization "
                "such as 'minmax' or 'softmax'."
            )
        elif isinstance(metric, BregmanMetric):
            metric.check(Xnum)
        if not cat.any():
            return metric
        kind = CATEGORICAL_DISTANCE.canonical(self.categorical_distance)
        gamma = self.categorical_gamma
        if gamma is None:
            sd = Xnum.std(axis=0) if Xnum.shape[1] else np.ones(1)
            gamma = 0.5 * float(sd.mean()) if sd.mean() > 0 else 1.0
        ranges = None
        if kind == "gower":
            ranges = np.ptp(Xnum, axis=0) if Xnum.shape[1] else np.ones(0)
            ranges = np.where(ranges > 0, ranges, 1.0)
        return MixedMetric(metric, np.flatnonzero(~cat), np.flatnonzero(cat), kind=kind,
                           gamma=gamma, ranges=ranges)

    # ------------------------------------------------------------------
    # Generic clustering algorithm
    # ------------------------------------------------------------------

    def _refine(self, X, centers, rng, metric, update, assignment=None):
        """Assign objects to representatives and update them until stable."""
        assignment = self._assignment if assignment is None else assignment
        if isinstance(update, str) and update == "online":
            return self._refine_online(X, centers, rng, metric)
        if isinstance(update, str) and update == "minibatch":
            return self._refine_minibatch(X, centers, rng, metric)
        if isinstance(assignment, str) and assignment in SOFT_ASSIGNMENTS:
            return self._refine_soft(X, centers, metric, assignment)
        centers = np.array(centers, dtype=np.float64)
        labels = None
        params = None
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            D = self._cost(X, centers, metric, params)
            new_labels = assignment(D)
            new_centers = centers.copy()
            empty = []
            for j in range(len(centers)):
                members = X[new_labels == j]
                if len(members):
                    new_centers[j] = update(members, metric)
                else:
                    empty.append(j)
            if empty and self._empty != "keep":
                new_centers = self._handle_empty(X, D, new_centers, empty)
            if new_centers.shape == centers.shape:
                shift = np.max(np.abs(new_centers - centers)) if centers.size else 0.0
                stable = labels is not None and np.array_equal(new_labels, labels)
            else:
                shift, stable = np.inf, False
            centers, labels = new_centers, new_labels
            if self._adaptive is not None and len(centers):
                params = self._adaptive.fit(X, centers, _onehot(labels, len(centers)))
            if stable or shift <= self.tol:
                break
        labels = assignment(self._cost(X, centers, metric, params))
        self._params = params
        return centers, labels, n_iter

    def _cost(self, X, centers, metric, params):
        """Object-to-representative costs: the distance, or the adaptive per-cluster cost."""
        if self._adaptive is None:
            return pairwise(X, centers, metric)
        return self._adaptive.cross(X, centers, params)

    def _handle_empty(self, X, D, centers, empty):
        if self._empty == "drop":
            return np.delete(centers, empty, axis=0)
        # "farthest": relocate to the objects farthest from their representatives
        nearest = np.min(D, axis=1)
        nearest = np.where(np.isfinite(nearest), nearest, -np.inf)
        for j, i in zip(empty, np.argsort(-nearest, kind="stable")):
            centers[j] = X[i]
        return centers

    def _memberships(self, D, kind):
        """Soft memberships of a soft assignment for the distance matrix ``D``."""
        if kind == "entropy":
            return entropy_memberships(D, self._temperature)
        if kind == "gaussian":
            return gaussian_memberships(D)
        return fuzzy_memberships(D, self.fuzzifier)

    def _refine_soft(self, X, centers, metric, kind):
        """Fuzzy c-means (membership^m weighted means; Bezdek) or the maximum-entropy
        assignment at a fixed temperature (membership weighted means; Rose et al.)."""
        centers = np.array(centers, dtype=np.float64)
        params = None
        n_iter = 0
        if kind == "entropy":
            if self.temperature is not None:
                self._temperature = float(self.temperature)
            else:
                T = default_temperature(self._cost(X, centers, metric, None)) / max(X.shape[1], 1)
                self._temperature = T if T > 0 else 1.0
        power = self.fuzzifier if kind == "fuzzy" else 1.0
        for n_iter in range(1, self.max_iter + 1):
            W = self._memberships(self._cost(X, centers, metric, params), kind) ** power
            new_centers = (W.T @ X) / np.maximum(W.sum(axis=0), 1e-300)[:, None]
            if self._spherical:
                norms = np.linalg.norm(new_centers, axis=1, keepdims=True)
                new_centers = np.where(norms > 0, new_centers / np.where(norms > 0, norms, 1), 0)
            shift = np.max(np.abs(new_centers - centers)) if centers.size else 0.0
            old = params
            centers = new_centers
            if self._adaptive is not None:
                params = self._adaptive.fit(X, centers, W)
            if shift <= self.tol and (old is not None or self._adaptive is None):
                break
        self._params = params
        return centers, assign_hard(self._cost(X, centers, metric, params)), n_iter

    def _refine_online(self, X, centers, rng, metric):
        """MacQueen's sequential k-means: representatives move after every object."""
        centers = np.array(centers, dtype=np.float64)
        labels = np.full(len(X), -1, dtype=np.intp)
        counts = np.zeros(len(centers))
        n_iter = 0
        if self._kernel_metric is not None:
            X = np.ascontiguousarray(X, dtype=np.float64)
            for n_iter in range(1, self.max_iter + 1):
                order = rng.permutation(len(X)).astype(np.intp)
                if _numba.online_epoch(X, centers, labels, counts, order, self._kernel_metric) == 0:
                    break
            labels = np.argmin(pairwise(X, centers, metric), axis=1)
            return centers, labels, n_iter
        for n_iter in range(1, self.max_iter + 1):
            moved = 0
            for i in rng.permutation(len(X)):
                x = X[i]
                j = int(np.argmin(pairwise(x[None, :], centers, metric)[0]))
                old = labels[i]
                if j == old:
                    continue
                if old >= 0:
                    counts[old] -= 1
                    if counts[old] > 0:
                        centers[old] += (centers[old] - x) / counts[old]
                counts[j] += 1
                centers[j] += (x - centers[j]) / counts[j]
                labels[i] = j
                moved += 1
            if moved == 0:
                break
        labels = np.argmin(pairwise(X, centers, metric), axis=1)
        return centers, labels, n_iter

    def _refine_minibatch(self, X, centers, rng, metric):
        """Mini-batch k-means (Sculley, 2010) with per-representative learning rates."""
        centers = np.array(centers, dtype=np.float64)
        counts = np.zeros(len(centers))
        n = len(X)
        size = min(self.batch_size, n)
        steps = -(-n // size)
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            previous = centers.copy()
            for _ in range(steps):
                idx = rng.choice(n, size=size, replace=False)
                batch_labels = np.argmin(pairwise(X[idx], centers, metric), axis=1)
                for j in np.unique(batch_labels):
                    points = X[idx[batch_labels == j]]
                    counts[j] += len(points)
                    eta = len(points) / counts[j]
                    centers[j] = (1 - eta) * centers[j] + eta * points.mean(axis=0)
            if np.max(np.abs(centers - previous)) <= self.tol:
                break
        return centers, np.argmin(pairwise(X, centers, metric), axis=1), n_iter

    def _initialize(self, X, k, rng, metric, init):
        centers = np.asarray(init(X, k, rng, metric), dtype=np.float64)
        if centers.shape != (k, X.shape[1]):
            raise ValueError(
                f"Initialization returned shape {centers.shape}, expected {(k, X.shape[1])}."
            )
        cat = self._space_cat
        if cat.any():  # categorical coordinates of the nearest object
            nearest = np.argmin(pairwise(X, centers, metric), axis=0)
            centers[:, cat] = X[nearest][:, cat]
        return centers

    def _initial_centers(self, X, rng, metric, init, update):
        if self._constraint_kind not in ("seeded", "seed_constrained"):
            return self._initialize(X, self.n_clusters, rng, metric, init)
        m = len(self.classes_)
        seeds = seed_centers(X, self._seed_codes, m, update, metric)
        if self.n_clusters == m:
            return seeds
        return np.vstack([seeds, self._initialize(X, self.n_clusters - m, rng, metric, init)])

    def _divide(self, X, centers, labels, rng, metric, init, update, evaluate, cache):
        """Hierarchical division phase: accept the best (or first) accepted binary split."""
        history = [(len(centers), evaluate(X, labels, centers, metric, cache))]
        decide, order_fn = self._decide, self._order
        while len(centers) < self.max_clusters:
            base = history[-1][1]
            best = None
            order = range(len(centers)) if order_fn is None else order_fn(X, labels, centers, metric)
            for j in order:
                idx = np.flatnonzero(labels == j)
                if len(idx) < 2 or np.all(X[idx] == X[idx[0]]):
                    continue
                Xj = X[idx]
                seeds = self._initialize(Xj, 2, rng, metric, init)
                child_centers, child_labels, _ = self._refine(Xj, seeds, rng, metric, update,
                                                              assign_hard)
                if len(np.unique(child_labels)) < 2:
                    continue
                new_centers = np.vstack([centers, child_centers[1:2]])
                new_centers[j] = child_centers[0]
                new_labels = labels.copy()
                new_labels[idx[child_labels == 1]] = len(centers)
                if self.refinement == "global":
                    new_centers, new_labels, _ = self._refine(X, new_centers, rng, metric, update,
                                                              assign_hard)
                if decide is None:
                    score = evaluate(X, new_labels, new_centers, metric, cache)
                    accept, priority = score > base, score
                else:
                    accept, priority = decide(Xj, centers[j], child_centers, child_labels, metric)
                    score = None
                if accept and (best is None or priority > best[0]):
                    best = (priority, new_centers, new_labels, score)
                if accept and order_fn is not None:
                    break
            if best is None:
                break
            _, centers, labels, score = best
            if score is None:
                score = evaluate(X, labels, centers, metric, cache)
            history.append((len(centers), float(score)))
        return centers, labels, history

    def _merge_pair(self, X, centers, labels, a, b, metric, update):
        labels = labels.copy()
        labels[labels == b] = a
        centers = centers.copy()
        members = X[labels == a]
        merge_update = update if callable(update) else UPDATE.get("mean")
        if len(members):
            centers[a] = merge_update(members, metric)
        centers = np.delete(centers, b, axis=0)
        labels[labels > b] -= 1
        return centers, labels

    def _merge(self, X, centers, labels, metric, update, evaluate, cache):
        """ISODATA-style lumping of close representatives."""
        history = []
        kind = MERGE.canonical(self.merge)
        guided = kind in ("closest", "ward")
        score = evaluate(X, labels, centers, metric, cache) if guided else None
        if kind == "threshold":
            radius = float(np.mean(pairwise(X, centers, metric)[np.arange(len(X)), labels]))
        while len(centers) > 1:
            C = pairwise(centers, centers, metric)
            if kind == "ward":  # increase of the within-cluster sum of squares
                sizes = np.bincount(labels[labels >= 0], minlength=len(centers)).astype(float)
                pair = np.add.outer(sizes, sizes)
                already = (isinstance(metric, str) and metric == "sqeuclidean") or getattr(
                    metric, "squared", False)
                squared = C if already else C**2
                C = np.outer(sizes, sizes) / np.where(pair > 0, pair, 1.0) * squared
            np.fill_diagonal(C, np.inf)
            a, b = sorted(np.unravel_index(int(np.argmin(C)), C.shape))
            if kind == "threshold" and not C[a, b] < self.merge_threshold * radius:
                break
            new_centers, new_labels = self._merge_pair(X, centers, labels, a, b, metric, update)
            if guided:
                new_score = evaluate(X, new_labels, new_centers, metric, cache)
                if not new_score > score:
                    break
                score = new_score
                history.append((len(new_centers), float(new_score)))
            centers, labels = new_centers, new_labels
        return centers, labels, history

    def _run(self, X, rng, metric, init, update, evaluate, cache):
        if self._constraint_kind is not None:
            fixed = None
            if self._constraint_kind == "seed_constrained":
                fixed = (np.flatnonzero(self._seed_codes >= 0),
                         self._seed_codes[self._seed_codes >= 0])
            self._assignment = ConstrainedAssignment(
                self._constraint_set, self._constraint_kind, rng,
                weight=self.constraint_weight, fixed=fixed)
        centers = self._initial_centers(X, rng, metric, init, update)
        centers, labels, n_iter = self._refine(X, centers, rng, metric, update)
        history = []
        divisive = self.max_clusters is not None and self.max_clusters > self.n_clusters
        hard = self._assignment is assign_hard
        if divisive or self.merge is not None:
            if not hard:
                labels = assign_hard(pairwise(X, centers, metric))
            if divisive:
                centers, labels, history = self._divide(
                    X, centers, labels, rng, metric, init, update, evaluate, cache
                )
            if self.merge is not None:
                centers, labels, merged = self._merge(X, centers, labels, metric, update,
                                                      evaluate, cache)
                history = history + merged
                centers, labels, _ = self._refine(X, centers, rng, metric, update)
            elif not hard or self._adaptive is not None:
                centers, labels, _ = self._refine(X, centers, rng, metric, update)

        params = self._params if self._adaptive is not None else None
        distances = self._cost(X, centers, metric, params)
        soft = isinstance(self._assignment, str)
        labels = assign_hard(distances) if soft else np.asarray(self._assignment(distances))
        assigned = labels >= 0
        used = np.unique(labels[assigned])
        inertia = float(distances[np.flatnonzero(assigned), labels[assigned]].sum())
        run = dict(n_iter=n_iter, history=history, inertia=inertia)
        if soft:
            if self._assignment == "entropy":
                run["temperature"] = self._temperature
            membership = self._memberships(distances, self._assignment)[:, used]
            run["membership"] = membership / np.maximum(membership.sum(axis=1, keepdims=True),
                                                        1e-300)
        if self._noise:
            if assigned.all():  # no object is noise (or the all-noise fallback was used)
                run["noise_distance"] = max(
                    noise_threshold(distances, self.noise_distance, self.noise_factor),
                    float(distances[np.arange(len(X)), labels].max()))
            else:
                run["noise_distance"] = noise_threshold(distances, self.noise_distance,
                                                        self.noise_factor)
        if self._trimmed:
            run["trim_radius"] = float(distances[np.flatnonzero(assigned),
                                                 labels[assigned]].max())
        run["hard_labels"] = np.searchsorted(used, assign_hard(distances[:, used])).astype(np.intp)
        run["centers"] = centers[used]
        if self._adaptive is not None:
            run["params"] = None if params is None else self._adaptive.subset(params, used)
            if self._assignment == "gaussian":
                run["log_likelihood"] = gaussian_log_likelihood(distances[:, used], X.shape[1])
        new_labels = np.full(len(X), -1, dtype=np.intp)
        new_labels[assigned] = np.searchsorted(used, labels[assigned])
        run["labels"] = new_labels
        return run

    def _resolve_components(self, X):
        """Resolve component names to callables for one fit."""
        cat = self._space_cat
        update_name = _canonical(UPDATE, self.update)
        update = bind(UPDATE.get(self.update), "update", update_name, self)

        assignment_name = _canonical(ASSIGNMENT, self.assignment)
        assignment = bind(ASSIGNMENT.get(self.assignment), "assignment", assignment_name, self)
        self._assignment = assignment
        self._trimmed = assignment_name == "trimmed"
        self._noise = assignment_name == "noise_cluster"
        self._spherical = update_name == "spherical"
        if assignment_name in SOFT_ASSIGNMENTS and update_name not in ("mean", "spherical"):
            raise ValueError(f"assignment={assignment_name!r} requires update='mean' or "
                             "'spherical'.")
        if update_name in SEQUENTIAL_UPDATES and assignment is not assign_hard:
            raise ValueError(f"update={self.update!r} supports only assignment='hard'.")
        if cat.any():
            if update_name in SEQUENTIAL_UPDATES or assignment_name in SOFT_ASSIGNMENTS:
                raise ValueError(
                    "Categorical features are not supported with update='online', "
                    "update='minibatch' or assignment='fuzzy' / 'entropy'."
                )
            if update_name != "medoid":
                update = MixedUpdate(update, np.flatnonzero(~cat), np.flatnonzero(cat),
                                     self._metric.numeric)
        elif self._kernel_metric is not None and update_name == "medoid":
            update = functools.partial(_kernel_medoid, metric_id=self._kernel_metric)

        self._adaptive = self._resolve_adaptive(assignment_name, update_name)
        if self._constraint_kind is not None:
            if assignment_name != "hard":
                raise ValueError("constraints replace the assignment: use assignment='hard'.")
            if update_name in SEQUENTIAL_UPDATES:
                raise ValueError(f"constraints need a batch update, not update={self.update!r}.")
            divisive = self.max_clusters is not None and self.max_clusters > self.n_clusters
            if divisive or self.merge is not None:
                raise ValueError("constraints cannot be combined with division (max_clusters) "
                                 "or merging.")
        self._empty = EMPTY_CLUSTER.canonical(self.empty_cluster)
        decision_name = _canonical(SPLIT_DECISION, self.split_decision)
        decide = SPLIT_DECISION.get(self.split_decision)
        self._decide = None if decision_name == "global" else bind(
            decide, "split_decision", decision_name, self)
        self._order = None if _canonical(CLUSTER_SELECTION, self.cluster_selection) == "all" \
            else CLUSTER_SELECTION.get(self.cluster_selection)

        evaluate = None
        divisive = self.max_clusters is not None and self.max_clusters > self.n_clusters
        if self.evaluation is not None:
            evaluate = bind(EVALUATION.get(self.evaluation), "evaluation",
                            _canonical(EVALUATION, self.evaluation), self)
        elif divisive or self.merge is not None:
            evaluate = EVALUATION.get("bic")
        return update, evaluate

    def _resolve_adaptive(self, assignment_name, update_name):
        """The per-cluster metric of ``feature_weighting`` or ``cluster_shape`` (or None)."""
        weighting = _canonical(FEATURE_WEIGHTING, self.feature_weighting)
        shape = _canonical(CLUSTER_SHAPE, self.cluster_shape)
        for registry, value in ((FEATURE_WEIGHTING, self.feature_weighting),
                                (CLUSTER_SHAPE, self.cluster_shape)):
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{registry.parameter} must be None or one of "
                                 f"{', '.join(registry.names())}, got {value!r}.")
        if assignment_name == "gaussian":
            if shape == "gustafson_kessel":
                raise ValueError("assignment='gaussian' needs cluster_shape='spherical', "
                                 "'diagonal', 'full' or 'tied'.")
            shape = "full" if shape is None and weighting is None else shape
            if shape is None:
                raise ValueError("assignment='gaussian' cannot be combined with "
                                 "feature_weighting.")
        if weighting is None and shape is None:
            return None
        if weighting is not None and shape is not None:
            raise ValueError("feature_weighting and cluster_shape cannot be combined.")
        name = "feature_weighting" if weighting is not None else "cluster_shape"
        if self.categorical_features_.any():
            raise ValueError(f"{name} supports numerical features only.")
        if update_name in SEQUENTIAL_UPDATES:
            raise ValueError(f"{name} needs a batch update, not update={self.update!r}.")
        distance = _canonical(DISTANCE, self.distance) if isinstance(self.distance, str) else None
        if weighting is not None:
            if distance not in WEIGHTABLE_DISTANCES:
                raise ValueError("feature_weighting needs distance='euclidean', "
                                 "'squared_euclidean', 'manhattan' or 'minkowski'.")
            p, root = WEIGHTABLE_DISTANCES[distance]
            p = float(self.minkowski_p) if p is None else p
            if weighting == "minkowski_weighted" and p <= 1:
                raise ValueError("feature_weighting='minkowski_weighted' needs a Minkowski "
                                 "exponent p > 1 (distance 'euclidean' or 'minkowski').")
            return FeatureWeighting(weighting, p, root, beta=self.weight_exponent,
                                    gamma=self.weight_entropy)
        if distance not in ("euclidean", "squared_euclidean"):
            raise ValueError("cluster_shape needs distance='euclidean' or 'squared_euclidean'.")
        if update_name != "mean":
            raise ValueError("cluster_shape needs update='mean'.")
        adaptive = ClusterShape(shape, reg_covar=self.reg_covar, root=distance == "euclidean")
        if adaptive.likelihood and assignment_name in ("fuzzy", "entropy"):
            raise ValueError(f"assignment={assignment_name!r} needs positive distances: use "
                             "cluster_shape='gustafson_kessel'.")
        return adaptive

    def _represent(self, X, fit=False):
        """Map normalized objects into the representation space."""
        if fit:
            if self.representation is not None and not isinstance(self.representation, str):
                raise ValueError(f"representation must be None or one of "
                                 f"{', '.join(REPRESENTATION.names())}, "
                                 f"got {self.representation!r}.")
            kind = _canonical(REPRESENTATION, self.representation)
            self._space_cat = self.categorical_features_
            if kind is None:
                self._repr = None
                return X
            if self.categorical_features_.any():
                raise ValueError("representation supports numerical features only.")
            if kind == "kernel":
                seed = check_random_state(self.random_state).randint(np.iinfo(np.int32).max)
                self._repr = KernelMap(self.kernel, self.kernel_gamma, self.n_landmarks, seed)
            else:
                dims = self.max_clusters if self.max_clusters is not None else self.n_clusters
                self._repr = SpectralMap(dims, self.affinity, self.n_neighbors,
                                         self.kernel_gamma)
            Z = self._repr.fit_transform(X)
            self._space_cat = np.zeros(Z.shape[1], dtype=bool)
            return Z
        return X if self._repr is None else self._repr.transform(X)

    def _prepare_constraints(self, n, y, must_link, cannot_link):
        if self.constraints is not None and not isinstance(self.constraints, str):
            raise ValueError(f"constraints must be None or one of "
                             f"{', '.join(CONSTRAINTS.names())}, got {self.constraints!r}.")
        kind = _canonical(CONSTRAINTS, self.constraints)
        self._constraint_kind = kind
        for name in ("n_violations_", "classes_"):
            if hasattr(self, name):
                delattr(self, name)
        if kind is None:
            if must_link is not None or cannot_link is not None:
                raise ValueError("must_link and cannot_link need a constraints component.")
            return
        labelled, codes, classes = partial_labels(y, n)
        self.classes_ = classes
        if kind in ("seeded", "seed_constrained"):
            if not labelled.any():
                raise ValueError(f"constraints={kind!r} needs partial labels y with at least "
                                 "one labelled object.")
            if len(classes) > self.n_clusters:
                raise ValueError(f"y has {len(classes)} classes, more than "
                                 f"n_clusters={self.n_clusters}.")
            self._seed_codes = codes
        self._constraint_set = Constraints(n, must_link, cannot_link,
                                           codes if labelled.any() else None)

    def fit(self, X, y=None, must_link=None, cannot_link=None):
        """Cluster ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,), default=None
            Ignored unless ``constraints`` is set: partial labels, -1 (or
            NaN) for unlabelled objects.
        must_link, cannot_link : array-like of shape (n_pairs, 2), default=None
            Pairs of object indices that must (must not) share a cluster;
            used by ``constraints``.
        """
        X = self._validate_X(X, reset=True)
        self._check_params(X.shape[0])
        self._prepare_constraints(X.shape[0], y, must_link, cannot_link)
        cat = self.categorical_features_
        if cat.all():
            self._norm = None
        else:
            self._fit_normalization(X[:, ~cat] if cat.any() else X)
        Xn = self._represent(self._normalize(X), fit=True)

        self._metric = metric = self._fit_metric(Xn)
        init = INITIALIZATION.get(self.initialization)
        self._kernel_metric = None if self.engine == "numpy" else _numba.metric_id(metric)
        update, evaluate = self._resolve_components(Xn)

        seeds = check_random_state(self.random_state).randint(np.iinfo(np.int32).max,
                                                              size=self._resolved_n_init())
        cache = {}
        best, best_key = None, None
        for seed in seeds:
            run = self._run(Xn, np.random.default_rng(seed), metric, init, update, evaluate, cache)
            if evaluate is not None:
                key = evaluate(Xn, run["hard_labels"], run["centers"], metric, cache)
            elif "log_likelihood" in run:
                key = run["log_likelihood"]
            else:
                key = -run["inertia"]
            if best is None or key > best_key:
                best, best_key = run, key

        self.cluster_centers_ = best["centers"]
        self.labels_ = best["labels"]
        self.n_clusters_ = len(best["centers"])
        self.inertia_ = best["inertia"]
        self.n_iter_ = best["n_iter"]
        self.evaluation_history_ = best["history"]
        if self._constraint_kind is not None:
            self.n_violations_ = self._constraint_set.violations(self.labels_)
        fitted = {name: best[name] for name in ("membership", "trim_radius", "noise_distance",
                                                "temperature", "log_likelihood") if name in best}
        self._fitted_params = best.get("params")
        if self._adaptive is not None:
            params = self._fitted_params
            if params is None:  # one refinement step never ran: refit on the final partition
                params = self._adaptive.fit(Xn, self.cluster_centers_,
                                            _onehot(best["hard_labels"], self.n_clusters_))
                self._fitted_params = params
            fitted.update(self._adaptive.attributes(params))
        for name in ("membership", "trim_radius", "noise_distance", "temperature",
                     "log_likelihood", "feature_weights", "covariances", "weights"):
            if name in fitted:
                setattr(self, name + "_", fitted[name])
            elif hasattr(self, name + "_"):
                delattr(self, name + "_")
        return self

    # ------------------------------------------------------------------
    # Using the model
    # ------------------------------------------------------------------

    def _distances(self, X):
        check_is_fitted(self)
        X = self._validate_X(X, reset=False)
        Xn = self._represent(self._normalize(X))
        if self._adaptive is not None:
            return self._adaptive.cross(Xn, self.cluster_centers_, self._fitted_params)
        return pairwise(Xn, self.cluster_centers_, self._metric)

    def predict(self, X):
        """Index of the nearest representative for each sample.

        With ``assignment="trimmed"``, samples farther than ``trim_radius_``
        from every representative get -1; with ``assignment="noise_cluster"``,
        samples farther than ``noise_distance_``.
        """
        D = self._distances(X)
        labels = np.argmin(D, axis=1).astype(np.intp)
        nearest = D[np.arange(len(D)), labels]
        if getattr(self, "trim_radius_", None) is not None:
            labels[nearest > self.trim_radius_] = -1
        if getattr(self, "noise_distance_", None) is not None:
            labels[~(nearest <= self.noise_distance_)] = -1
        return labels

    def transform(self, X):
        """Distance of each sample to every representative.

        With ``feature_weighting`` the weighted distance; with ``cluster_shape``
        the per-cluster cost (the classification likelihood cost can be
        negative).
        """
        return self._distances(X)

    def _soft(self):
        return _canonical(ASSIGNMENT, self.assignment) in SOFT_ASSIGNMENTS

    @available_if(_soft)
    def predict_proba(self, X):
        """Soft memberships of ``X`` (fuzzy, entropy or Gaussian posterior)."""
        D = self._distances(X)
        kind = _canonical(ASSIGNMENT, self.assignment)
        if kind == "entropy":
            return entropy_memberships(D, self.temperature_)
        if kind == "gaussian":
            return gaussian_memberships(D)
        return fuzzy_memberships(D, self.fuzzifier)

    def score(self, X, y=None):
        """Opposite of the sum of distances of ``X`` to their nearest representative."""
        return -float(self._distances(X).min(axis=1).sum())

    @property
    def _n_features_out(self):
        return self.cluster_centers_.shape[0]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.categorical = True
        return tags
