"""scikit-learn API conformance (``sklearn.utils.estimator_checks``)."""

from sklearn.utils.estimator_checks import parametrize_with_checks

from pywhibo import WhiBoClustering, WhiBoTreeClassifier, WhiBoTreeRegressor
from pywhibo.tree import _numba

ESTIMATORS = [
    WhiBoTreeClassifier(),
    WhiBoTreeClassifier.from_preset("c45"),
    WhiBoTreeClassifier.from_code("C-S-D-P"),
    WhiBoTreeClassifier(split_evaluation="chi_square", pruning="reduced_error", random_state=0),
    WhiBoTreeClassifier(engine="numpy"),
    WhiBoTreeClassifier(missing_values="c45", numerical_split="multiway_mdl",
                        leaf_label="laplace"),
    WhiBoTreeClassifier(missing_values="surrogate", attribute_selection="significance",
                        pruning="cv_cost_complexity", random_state=0),
    WhiBoTreeClassifier(split_evaluation="ccp", pruning="fisher", max_leaf_nodes=8),
    WhiBoTreeClassifier(leaf_label="naive_bayes", max_depth=3),
    WhiBoTreeClassifier(oblique_split="oc1", random_state=0),
    WhiBoTreeClassifier(oblique_split="lda", missing_values="surrogate"),
    WhiBoTreeClassifier(oblique_split="random_projection", max_oblique_features=2,
                        random_state=0),
    WhiBoTreeRegressor(),
    WhiBoTreeRegressor(missing_values="surrogate", pruning="cv_cost_complexity", random_state=0),
    WhiBoTreeRegressor(criterion="friedman_mse", leaf_prediction="median", max_leaf_nodes=10),
    WhiBoTreeRegressor(oblique_split="linear"),
    WhiBoTreeRegressor(oblique_split="cart_lc", missing_values="c45"),
    WhiBoClustering(),
    WhiBoClustering(initialization="pca", distance="manhattan", update="median"),
    WhiBoClustering(n_clusters=2, max_clusters=5, initialization="gmeans", update="online"),
]

if _numba.AVAILABLE:
    ESTIMATORS += [
        WhiBoTreeClassifier(engine="numba", split_evaluation="gain_ratio"),
        WhiBoClustering(engine="numba", update="online", distance="cosine"),
        WhiBoClustering(engine="numba", update="medoid", distance="manhattan"),
    ]


def expected_failures(estimator):
    if isinstance(estimator, WhiBoTreeClassifier):
        failures = {
            # Fully grown trees have pure leaves whatever the class weights; scikit-learn's
            # own trees pass this check only through min_weight_fraction_leaf.
            "check_class_weight_classifiers": "pure leaves ignore class weights",
        }
        params = estimator.get_params()
        if (params["pruning"] is not None or params["remove_insignificant"] is not None
                or params["min_samples_leaf"] > 1 or params["attribute_selection"] is not None
                or params["max_leaf_nodes"] is not None or params["leaf_label"] != "majority"):
            # Significance tests, hold-out sets, case-count stops and leaf models count
            # cases, so weighting a case is not the same as repeating it.
            failures["check_sample_weight_equivalence_on_dense_data"] = (
                "case counts are not weights in this configuration")
        return failures
    if isinstance(estimator, WhiBoTreeRegressor):
        params = estimator.get_params()
        if params["pruning"] is not None or params["max_leaf_nodes"] is not None:
            return {"check_sample_weight_equivalence_on_dense_data":
                    "case counts are not weights in this configuration"}
        return {}
    if isinstance(estimator, WhiBoClustering) and estimator.max_clusters is not None:
        # The divisive phase may produce more than n_clusters (= minK) clusters by design.
        return {"check_clustering": "n_clusters is a lower bound when max_clusters is set"}
    return {}


@parametrize_with_checks(ESTIMATORS, expected_failed_checks=expected_failures)
def test_sklearn_compatible(estimator, check):
    check(estimator)
