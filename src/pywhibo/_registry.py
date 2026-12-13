"""Registries and catalogue of reusable components.

Every WhiBo sub-problem (e.g. "evaluate split", "initialize representatives")
has a :class:`Registry` that maps component names, plus short aliases taken
from the WhiBo papers, to implementations. Each component also carries
catalogue information: a description, the algorithm it comes from, a
reference, and the search range of the estimator parameters that only matter
when it is selected (used by :class:`~pywhibo.ComponentSearchCV`).

Users can always pass a callable instead of a name to plug in their own
component.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def normalize_name(name: str) -> str:
    """Canonical form of a component name: lower case, ``_`` as separator."""
    out = name.strip().lower()
    for ch in (" ", "-", "/"):
        out = out.replace(ch, "_")
    return out


@dataclass(frozen=True)
class ComponentInfo:
    """Catalogue entry of one reusable component.

    Attributes
    ----------
    family : str
        ``"tree"`` or ``"cluster"``.
    sub_problem : str
        Sub-problem the component solves, e.g. ``"evaluate split"``.
    parameter : str or None
        Estimator parameter that selects components of this sub-problem.
    name : str
        Canonical component name (the value to pass to ``parameter``).
    aliases : tuple of str
        Other accepted names, including the codes of the WhiBo papers.
    description : str
        One-sentence description of what the component does.
    source : str
        Algorithm (or paper) the component comes from, e.g. ``"C4.5"``.
    reference : str
        Bibliographic reference.
    search : dict
        Estimator parameters that only matter with this component, mapped to
        the list of values a component search should try.
    """

    family: str
    sub_problem: str
    parameter: str | None
    name: str
    aliases: tuple = ()
    description: str = ""
    source: str = ""
    reference: str = ""
    search: dict = field(default_factory=dict)


#: Every registry that belongs to an estimator family, in creation order.
REGISTRIES: list["Registry"] = []


class Registry:
    """A named collection of reusable components for one sub-problem.

    Parameters
    ----------
    sub_problem : str
        Human-readable name of the sub-problem.
    family : {"tree", "cluster"}, optional
        Estimator family; registries with a family appear in the catalogue.
    parameter : str, optional
        Estimator parameter that selects the component.
    searchable : bool, default=True
        Whether :class:`~pywhibo.ComponentSearchCV` should treat the
        sub-problem as a gene by default.
    optional : bool, default=False
        Whether the sub-problem can be switched off by passing ``None``
        (the "!" component of the WhiBo papers).
    """

    def __init__(self, sub_problem: str, family: str | None = None,
                 parameter: str | None = None, searchable: bool = True, optional: bool = False):
        self.sub_problem = sub_problem
        self.family = family
        self.parameter = parameter
        self.searchable = searchable
        self.optional = optional
        self._items: dict[str, object] = {}
        self._aliases: dict[str, str] = {}
        self._info: dict[str, ComponentInfo] = {}
        if family is not None:
            REGISTRIES.append(self)

    def add(self, name: str, component, aliases: tuple[str, ...] = (), *, description: str = "",
            source: str = "", reference: str = "", search: dict | None = None) -> None:
        key = normalize_name(name)
        self._items[key] = component
        self._aliases[key] = key
        for alias in aliases:
            self._aliases[normalize_name(alias)] = key
        self._info[key] = ComponentInfo(
            family=self.family or "",
            sub_problem=self.sub_problem,
            parameter=self.parameter,
            name=name,
            aliases=tuple(aliases),
            description=description,
            source=source,
            reference=reference,
            search=dict(search or {}),
        )

    def canonical(self, name: str) -> str:
        key = normalize_name(name)
        if key not in self._aliases:
            raise ValueError(
                f"Unknown component {name!r} for sub-problem '{self.sub_problem}'. "
                f"Available: {', '.join(self.names())}."
            )
        return self._aliases[key]

    def get(self, name_or_callable):
        if callable(name_or_callable) and not isinstance(name_or_callable, str):
            return name_or_callable
        if not isinstance(name_or_callable, str):
            raise TypeError(
                f"Component for '{self.sub_problem}' must be a name or a callable, "
                f"got {type(name_or_callable).__name__}."
            )
        return self._items[self.canonical(name_or_callable)]

    def info(self, name: str) -> ComponentInfo:
        """Catalogue entry of a component."""
        return self._info[self.canonical(name)]

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return normalize_name(name) in self._aliases

    def __iter__(self):
        return iter(self._info.values())

    def __repr__(self):
        return f"Registry({self.sub_problem!r}, {len(self._items)} components)"


def registries(family: str | None = None) -> list[Registry]:
    """Catalogued registries, optionally of one family (``"tree"`` or ``"cluster"``)."""
    return [r for r in REGISTRIES if family is None or r.family == family]
