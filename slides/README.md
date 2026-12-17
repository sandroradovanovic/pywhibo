# Slides

Beamer decks that explain the WhiBo framework and each family of component-based algorithms in
pywhibo. Each deck covers the idea, the generic algorithm, every sub-problem and its components,
with the mathematics, figures and references. The decks contain no code and are meant for
researchers and users of the library.

| Deck | PDF |
|---|---|
| 0. Overview: white-box, component-based machine learning | [00_overview.pdf](00_overview.pdf) |
| 1. Decision trees | [01_trees.pdf](01_trees.pdf) |
| 2. Clustering | [02_clustering.pdf](02_clustering.pdf) |
| 3. Rule induction | [03_rules.pdf](03_rules.pdf) |
| 4. Ensembles | [04_ensembles.pdf](04_ensembles.pdf) |
| 5. Nearest neighbours | [05_neighbors.pdf](05_neighbors.pdf) |
| 6. Bayesian network classifiers | [06_bayes.pdf](06_bayes.pdf) |
| 7. Beyond representatives: hierarchical, density-based, consensus and explainable clustering | [07_clustering_families.pdf](07_clustering_families.pdf) |

## Building

All decks share the style file `whibo-slides.sty` (the metropolis theme, 16:9) and reuse the
figures of the documentation (`docs/_static/figures/`). Build a deck from this folder with:

```bash
latexmk -pdf 01_trees.tex
```

Building needs a TeX distribution with the metropolis theme, the Fira Sans fonts, TikZ,
pgfplots and tcolorbox (TeX Live or MiKTeX).
