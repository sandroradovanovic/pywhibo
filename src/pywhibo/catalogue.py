"""Component catalogue: what every reusable component is and where it comes from.

>>> from pywhibo import WhiBoTreeClassifier
>>> from pywhibo.catalogue import catalogue, describe
>>> any(c.name == "gain_ratio" and c.source == "C4.5" for c in catalogue("tree"))
True
>>> print(describe(WhiBoTreeClassifier.from_preset("c45")).splitlines()[0])
WhiBoTreeClassifier assembled from reusable components:
"""

from __future__ import annotations

from ._registry import ComponentInfo, registries


def _load_families():
    # Importing the subpackages registers their components.
    from . import bayes, cluster, ensemble, neighbors, rules, tree  # noqa: F401


def catalogue(family: str | None = None, sub_problem: str | None = None) -> list[ComponentInfo]:
    """All catalogued components, optionally filtered by family and sub-problem."""
    _load_families()
    out = []
    for registry in registries(family):
        if sub_problem is not None and registry.sub_problem != sub_problem:
            continue
        out.extend(registry)
    return out


def catalogue_frame(family: str | None = None):
    """The catalogue as a pandas DataFrame (requires pandas)."""
    import pandas as pd

    rows = [
        dict(family=c.family, sub_problem=c.sub_problem, parameter=c.parameter, name=c.name,
             aliases=", ".join(c.aliases), source=c.source, description=c.description,
             reference=c.reference, search=c.search)
        for c in catalogue(family)
    ]
    return pd.DataFrame(rows)


def _family_of(estimator) -> str:
    from .cluster import WhiBoClustering
    from .tree import WhiBoTreeClassifier

    if isinstance(estimator, WhiBoTreeClassifier):
        return "tree"
    if isinstance(estimator, WhiBoClustering):
        return "cluster"
    family = getattr(estimator, "_whibo_family", None)
    if family is None:
        raise TypeError(f"{type(estimator).__name__} is not a WhiBo estimator.")
    return family


def _value_entries(registry, value):
    """Catalogue entries (or custom descriptions) for an estimator parameter value."""
    if value is None:
        return [None]
    if isinstance(value, (list, tuple)):
        return [e for v in value for e in _value_entries(registry, v)]
    if isinstance(value, str):
        if value.strip().lower() in ("all", "a") and registry.sub_problem.startswith("create split"):
            return list(registry)
        try:
            return [registry.info(value)]
        except ValueError:
            if value.strip().lower() == "auto":
                return ["auto (chosen from the other components)"]
            return [f"{value} (unknown)"]
    return [f"custom component {getattr(value, '__name__', type(value).__name__)}"]


def describe(estimator, format: str = "text") -> str:
    """Describe a WhiBo estimator component by component.

    Parameters
    ----------
    estimator : WhiBoTreeClassifier or WhiBoClustering
        A configured (not necessarily fitted) estimator.
    format : {"text", "markdown"}
        ``"markdown"`` gives a table suitable for reports and papers.
    """
    _load_families()
    family = _family_of(estimator)
    params = estimator.get_params(deep=False)
    rows = []
    covered = set()
    for registry in registries(family):
        if registry.parameter is None or registry.parameter not in params:
            continue
        covered.add(registry.parameter)
        for entry in _value_entries(registry, params[registry.parameter]):
            if entry is None:
                rows.append((registry.sub_problem, "none", "", "not used"))
            elif isinstance(entry, str):
                rows.append((registry.sub_problem, entry, "", ""))
            else:
                details = ", ".join(f"{p}={params[p]!r}" for p in entry.search if p in params)
                text = entry.description + (f" [{details}]" if details else "")
                rows.append((registry.sub_problem, entry.name, entry.source, text))
    defaults = type(estimator)().get_params(deep=False)
    others = [f"{k}={v!r}" for k, v in params.items()
              if k not in covered and k in defaults and v != defaults[k]
              and not any(k in c.search for r in registries(family) for c in r)]

    name = type(estimator).__name__
    if format == "markdown":
        lines = [f"**{name}**", "", "| Sub-problem | Component | Source | Description |",
                 "|---|---|---|---|"]
        lines += [f"| {s} | `{c}` | {src} | {d} |" for s, c, src, d in rows]
        if others:
            lines += ["", "Other settings: " + ", ".join(others)]
        return "\n".join(lines)
    if format != "text":
        raise ValueError("format must be 'text' or 'markdown'.")
    lines = [f"{name} assembled from reusable components:"]
    for s, c, src, d in rows:
        origin = f" (from {src})" if src else ""
        lines.append(f"  - {s}: {c}{origin}" + (f" - {d}" if d else ""))
    if others:
        lines.append("  - other settings: " + ", ".join(others))
    return "\n".join(lines)


class _CallableModule(__import__("types").ModuleType):
    """Lets ``pywhibo.catalogue(...)`` call :func:`catalogue` while staying a module."""

    def __call__(self, family=None, sub_problem=None):
        return catalogue(family, sub_problem)


__import__("sys").modules[__name__].__class__ = _CallableModule
