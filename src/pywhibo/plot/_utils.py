"""Shared helpers of :mod:`pywhibo.plot`: the lazy matplotlib import, axes and colours."""

from __future__ import annotations

import numpy as np
from sklearn.exceptions import NotFittedError

NOISE_COLOR = "#9e9e9e"


def plt():
    """``matplotlib.pyplot``, imported on first use."""
    try:
        from matplotlib import pyplot
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "pywhibo.plot needs matplotlib; install it with "
            "`pip install \"pywhibo[plot]\"` or `pip install matplotlib`."
        ) from exc
    return pyplot


def get_ax(ax, figsize=None):
    """``ax``, or the axes of a new figure."""
    if ax is not None:
        return ax
    _, new = plt().subplots(figsize=figsize, layout="constrained")
    return new


def palette(n):
    """``n`` categorical colours (tab10, then tab20 for more than ten)."""
    cmap = plt().get_cmap("tab10" if n <= 10 else "tab20")
    size = 10 if n <= 10 else 20
    return [cmap(i % size) for i in range(n)]


def color_of(label, n):
    """Colour of cluster/class ``label`` (grey for noise, -1)."""
    if label < 0:
        return NOISE_COLOR
    return palette(max(n, label + 1))[label]


def lighten(color, amount):
    """Blend ``color`` with white: ``amount`` 0 gives white, 1 the colour itself."""
    from matplotlib.colors import to_rgb

    rgb = np.asarray(to_rgb(color))
    amount = float(np.clip(amount, 0.0, 1.0))
    return tuple(1.0 - amount * (1.0 - rgb))


def require(estimator, attribute, what):
    """Raise a clear error unless ``estimator`` is fitted and has ``attribute``."""
    if not hasattr(estimator, attribute):
        fitted = any(k.endswith("_") and not k.startswith("_") for k in vars(estimator))
        if not fitted:
            raise NotFittedError(f"This {type(estimator).__name__} instance is not fitted yet; "
                                 "call 'fit' before plotting it.")
        raise TypeError(f"{what} needs an estimator with `{attribute}`; "
                        f"{type(estimator).__name__} has none.")
    return getattr(estimator, attribute)


def feature_names_of(estimator, feature_names, n_features, prefix="x"):
    """Given names, else the estimator's ``feature_names_in_``, else ``x0, x1, ...``."""
    if feature_names is not None:
        names = list(map(str, feature_names))
        if len(names) != n_features:
            raise ValueError(f"feature_names has {len(names)} names; expected {n_features}.")
        return names
    names = getattr(estimator, "feature_names_in_", None)
    if names is not None:
        return [str(n) for n in names]
    return [f"{prefix}{j}" for j in range(n_features)]
