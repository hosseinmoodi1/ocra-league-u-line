# Metaheuristics in two leagues under one shared infrastructure

Reproducibility package for the manuscript *Metaheuristics in two leagues under
one shared infrastructure: a controlled comparison for mixed-model U-shaped
assembly line balancing with OCRA ergonomic constraints* by Hossein Moodi and
Seyed Mahmood Kazemi.

The study compares twelve optimizers on a mixed-model U-shaped line-balancing
problem with OCRA ergonomic constraints. All arms share one random-key decoder,
one Deb feasibility-first penalty, one central evaluation counter, a common
MATLAB-compatible random-number stream per seed, and a common evaluation budget
of `100 * D`, where `D = n * m` is the number of task-model pairs.

## Package contents

| Path | Description |
|---|---|
| `ocra/` | Problem model, shared decoder and penalty, and the four instance families. `ocra/data19.py`, `data22.py`, `data61.py`, `data111.py` contain the complete task data and the deterministic synthetic OCRA profiles. |
| `eda_algorithms.py`, `new_algorithms.py`, `kdo.py`, `league.py` | Algorithm implementations, registry, league membership and RNG helpers. KDO is the published external arm from Moodi et al. (2026); GA is the baseline solver of the source formulation. |
| `run_experiments.py` | Main benchmark driver. Writes the resumable raw result file `results/raw.pkl`. |
| `calibrate_budget.py` | Reports budget-sensitivity diagnostics from stored 200-point best-so-far curves. |
| `results/raw.pkl` | Final benchmark data: 12 instances x 12 arms x 30 seeds = 4,320 runs (101,952,000 counted evaluations). Every run ends feasible. |
| `results/raw_calib.pkl`, `results/raw_calib2.pkl` | Budget-calibration pilot data (3 seeds per arm). |
| `analysis_ocra.py` | Regenerates statistical tests, tables, and figures from `results/raw.pkl`. |
| `paper/build_numbers.py`, `paper/build_calibration.py` | Rebuild the generated LaTeX macros and tables from the raw result files. |
| `paper/audit_paper.py` | Independent audit that recomputes quoted values from the raw data and checks generated tables and manuscript macros. |
| `paper/main.tex`, `paper/supplementary.tex`, `paper/main.pdf`, `paper/supplementary.pdf` | Manuscript source and compiled PDFs. |
| `paper/generated/` | Generated `.tex` files included by the manuscript. |
| `tables/`, `figures/` | Generated tables and figures. |

## Deterministic OCRA inputs

The OCRA inputs `(a_ijr, b_ijr)` are **synthetic**, not field measurements, and
are **deterministic**: no random number generator or seed enters their
construction. Each of the four task families has one fixed profile, used at all
three thresholds `OCRA_max in {1.5, 2.0, 3.0}`; the three instances of a family
differ only in the threshold.

For an active pair with `d = t` (minutes), baseline technical action rates are
`rate_R = 24 + 3 * ((i + j) mod 4)` and `rate_L = 18 + 3 * ((2i + j) mod 4)`.
The default modifiers are one, except `Ff = 0.85` for left-limb tasks whose
index is a multiple of three and `Fp = 0.70` for right-limb tasks whose index is
a multiple of four. Selected elevated-exposure tasks are then overridden:
`t19` right `{7}`, left `{11}`; `t22` right `{2}` with `Ff = 0.50`, `Fp = 0.70`;
`t61` right `{5, 24, 39}`, left `{16, 31, 59}`; `t111` right
`{8, 23, 41, 65, 88}`, left `{15, 32, 51, 75, 96}`. For overridden tasks the
rate is 38 (right) or 36 (left), with `Ff = 0.60`, `Fp = 0.75`. For active pairs
`a = max(1, floor(rate * d + 0.5))` and `b = 30 * Ff * Fp * Fa * d` with `Fa = 1`;
absent pairs have `a = b = 0`. Every station has recovery factor `Fr = 0.90`.
The exact code is in `ocra/data19.py`, `data22.py`, `data61.py` and
`data111.py`; the manuscript gives the same formulas and the source-instance
citation.

## Environment

Tested with Python 3.14.6 and:

```
numpy
scipy
matplotlib
```

A LaTeX installation with `pdflatex`, `booktabs`, `longtable`, `float`,
`rotating`, `caption`, `hyperref` and `amsmath` is needed only to rebuild the
PDFs.

## Regenerating tables, figures and PDFs

Run from the repository root:

```
python analysis_ocra.py
python paper/build_numbers.py
python paper/build_calibration.py
python paper/audit_paper.py
```

The audit recomputes the quoted statistics from `results/raw.pkl` and
`results/raw_calib*.pkl` and exits with `ALL CHECKS PASSED` when every generated
macro, table cell, header and consistency check matches. Then build the
manuscript and supplement from `paper/` (two passes each, so cross-references
resolve):

```
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
```

The build was verified with no LaTeX warnings, overfull boxes, undefined
references or missing glyphs.

## Rerunning the benchmark

The stored results were produced with seeds `1..30` and budget
`100 * D` counted evaluations per run. The full benchmark took roughly 460 CPU
hours, dominated by the 61- and 111-task families; the driver is resumable and
skips completed `(instance, algorithm, seed)` triples. To run the main benchmark
with `W` worker processes (use a fresh `results/raw.pkl` or a `--tag` suffix if
you do not want to resume the stored file):

```
python run_experiments.py --seeds 30 --budget 100 --workers W
```

Use `python run_experiments.py --help` for instance, algorithm and tag options.
Budget-pilot diagnostics can be produced from the stored pilot files with:

```
python calibrate_budget.py results/raw_calib.pkl results/raw_calib2.pkl
```

## Related work by the authors

- KDO: Moodi, H., Razavi, S. M., Hajiaghaei-Keshteli, M., Hadavandi, E. (2026).
  A memory-adaptive Karma-Dharma optimizer for global optimization and VLSI
  design. *Scientific Reports*, 16, 35014.
  https://doi.org/10.1038/s41598-026-74031-3
- Companion EDA benchmark: Moodi, H., Razavi, S. M., Hadavandi, E. (2026).
  Beyond the universal optimizer: Benchmarking thirteen metaheuristics on
  closed-form analog and mixed-signal design problems.
  https://github.com/hosseinmoodi1/beyond-universal-optimizer

## License

MIT; see `LICENSE`.
