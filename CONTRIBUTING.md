# Contributing to pywhibo

Thank you for your interest in pywhibo! Bug reports, new components, documentation fixes and
examples are all welcome.

## Reporting bugs and requesting components

Please open an [issue](https://github.com/sandroradovanovic/pywhibo/issues) and choose a
template:

- **Bug report.** Include a minimal script that reproduces the problem, what you expected,
  and the versions of pywhibo, scikit-learn, NumPy and Python.
- **New component.** Name the family (trees, clustering, rules, ensembles, kNN or Bayes), the
  sub-problem it solves (e.g. *split evaluation*, *distance*, *pruning*), and a reference to
  the paper or algorithm it comes from.

## Development setup

```bash
git clone https://github.com/sandroradovanovic/pywhibo.git
cd pywhibo
python -m pip install -e ".[test,docs]"   # add "fast" for the numba kernels
```

Run the test suite, including the doctests in `src/`:

```bash
python -m pytest tests src -q
```

Build the documentation (HTML in `docs/_build/html`):

```bash
make -C docs html            # or: python -m sphinx -b html docs docs/_build/html
```

## Adding a component

In pywhibo an algorithm is an assembly of reusable components, one per sub-problem. Each
sub-problem has a registry, for example `SPLIT_EVALUATION` in
`src/pywhibo/tree/_components.py` or `DISTANCE` in `src/pywhibo/cluster/_components.py`.

To add a component:

1. Implement it with the signature documented at the top of the family's `_components.py`.
2. Register it with `REGISTRY.add(name, function, aliases, description=..., source=...,
   reference=..., search=...)`.
   - `description` says what the component does.
   - `source` names the algorithm it comes from.
   - `reference` is the full citation.
   - `search` lists the values of the component's parameters that `ComponentSearchCV` should
     try.
3. Add tests:
   - check the component against a known result (a textbook formula, a reference
     implementation or a hand-computed example);
   - add an estimator using it to `tests/test_sklearn_compat.py` (or to the family's
     `parametrize_with_checks` list), so that scikit-learn's estimator checks run on it.
4. Document it in the family's user guide (`docs/user_guide/<family>.rst`): the formula, when
   to use it, and the reference.
5. Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).

Please verify citations against the original papers. When you cannot, say so in the pull
request.

## Pull requests

- Keep each pull request focused on one change.
- Make sure the tests pass. The **Tests** workflow runs on every pull request, on Python
  3.10 to 3.12.
- Follow the style of the surrounding code: NumPy-style docstrings and lines of about 100
  characters.
- New behaviour needs tests and documentation. Changes to default behaviour go under
  **Changed** in the changelog.

## Releasing (maintainers)

1. Move the `[Unreleased]` entries in `CHANGELOG.md` under a new version heading.
2. Bump the version in `pyproject.toml`, `src/pywhibo/__init__.py`, `CITATION.cff` and the
   "Citing pywhibo" section of the README. Then commit and push.
3. On GitHub, create a release with the tag `v<version>`. The **Publish to PyPI** workflow
   tests, builds and uploads the release. It fails if the tag and the package version
   differ.

## License

By contributing, you agree that your contributions are licensed under the
[GNU General Public License v3.0 or later](LICENSE), the license of the project.
