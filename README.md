# SBM clustering

## About the project

Khabou & Cohen (2026) build a mean-field approximation for inference in
network Poisson count processes on a stochastic block model (SBM). It assumes
the community labels are **known**. This project asks what inference is still
possible when they are not: first estimate the communities, then plug them
into the mean-field estimator.

The first step is a benchmark of clustering methods for this setting:
graph-based (spectral and SBM variational EM), count-based (clustering the
node time series) and joint methods that use both. They are compared across
graph density, assortativity, network size, number of communities and length
of the time series. The second step will measure how clustering error carries
over into the mean-field parameter estimates.

The scope is still open. More broadly, the repo is a collection of algorithms
for clustering network time series, and the methods here are not tied to the
mean-field use case.

## Model

Testbed for comparing community-detection algorithms on simulated networks
with count dynamics. The data are a directed stochastic block model (SBM) with
a network Poisson autoregression (PAR) running on it:

```
lambda_t^i = psi( mu^{C(i)} + (1/N) sum_j xi^{j->i} sum_u phi_u^{C(j)->C(i)} Y_{t-u}^j ),   Y_t^i ~ Poisson(lambda_t^i)
```

The task is to recover the communities `C(i)` from the graph, from the
counts, or from both. Later, the estimated communities will be plugged into
the mean-field estimator to see how clustering error propagates.

## Layout

| file | contents |
|---|---|
| `src/sbm_clustering/SBM.py` | directed SBM generator (`adj[j, i] = 1` means edge j -> i) |
| `src/sbm_clustering/kernels.py` | kernel shapes, link functions, branching-matrix stability check |
| `src/sbm_clustering/PAR.py` | `CountSeries`: simulates the PAR on an SBM graph |
| `src/sbm_clustering/config.py` | `Scenario` (one data-generating process) and the experiment grids |
| `src/sbm_clustering/data.py` | scenario -> `Observation` (graph, counts, true labels), reproducible seeding |
| `src/sbm_clustering/clustering.py` | the algorithms, a common interface and a registry |
| `src/sbm_clustering/metrics.py` | notions of error |
| `src/sbm_clustering/experiments.py` | parallel/sharded/resumable grid runner -> CSV |
| `src/sbm_clustering/results.py` | CSV reading and group-by summaries (numpy only) |
| `src/sbm_clustering/plotting.py` | **publication style helper**: sizes, fonts, colours, save |
| `src/sbm_clustering/figures.py` | the standard figures for each phase |
| `tests/` | `pytest` suite |

## Scenarios

`Scenario` (in `config.py`) fixes N, K, the block matrix and the PAR
parameters. The block matrix for K balanced communities is

```
P_in = p_bar (1 + (K-1) a),    P_out = p_bar (1 - a)
```

so the **assortativity** `a` changes the structure while the mean density
`p_bar` (and so the mean degree) stays fixed. `a = 0` is Erdos-Renyi
(undetectable) and `a = 1` gives disconnected blocks. Spectral methods on the
graph can only detect the communities above

```
a*(N, p_bar) = sqrt((1 - p_bar) / (2 N p_bar))      (independent of K)
```

which is drawn on the figures as a reference line.

PAR defaults: exponential kernel (beta = 0.5, L = 20), identity link, and
kernel masses scaled so that the branching ratio is 0.5 in every scenario
(this keeps the process equally stable across the grid). Baselines are
`mu_b = mu0 (1 + mu_spread z_b)` with `z_b` spread evenly over [-1, 1].

> **Where the count signal comes from.** With balanced communities and uniform
> kernel masses, all communities have the *same* mean-field rate unless the
> baselines differ. `mu_spread` is therefore the knob for how much the counts
> reveal: with `mu_spread = 0`, count-only methods can use only the O(1/N)
> co-fluctuations between nodes. The default is 0.5.

## Methods

Every method sees only the data it is entitled to: `run_method` hides the
counts from graph-only methods, the graph from count-only methods, and the
true labels from everything except the oracle. All methods are told the true K.

| name | data | what it is |
|---|---|---|
| `spectral_adj` | graph | regularised spectral clustering on A + A^T (Qin & Rohe 2013) |
| `bethe_hessian` | graph | Bethe-Hessian spectral clustering (Saade, Krzakala & Zdeborova 2014) |
| `sbm_vem` | graph | variational EM for the directed SBM (Daudin, Picard & Robin 2008), spectral init |
| `spectral_counts` | counts | spectral embedding of the node x node count second-moment matrix |
| `poisson_em` | counts | EM for a mixture of time-varying Poisson processes (the mean-field rate paths) |
| `joint_vem` | both | variational EM with SBM-edge x Poisson-count likelihood |
| `oracle` | truth | true labels: a sanity check and the floor for downstream errors |

The three EM methods share one engine (`clustering._vem`), so "graph vs counts
vs both" differs only in which likelihood terms are switched on. To add a
variant, call `register(Method(...))` (see the docstring) and add a style
entry in `plotting.METHOD_STYLES`.

## Notions of error (`metrics.py`)

Labels are identified only up to permutation, so metrics are either
permutation-invariant or are computed after an optimal (Hungarian) matching.

* **error**: misclassification rate after optimal matching. 0 means exact
  recovery; chance is about 1 - 1/K.
* **overlap**: (accuracy - f_max) / (1 - f_max). 0 is no better than guessing
  the largest community; comparable across K.
* **ari**: adjusted Rand index. Pair-counting agreement, 0 in expectation for
  random labels.
* **nmi**: normalised mutual information.
* **block_err**, **prop_err**: *downstream* errors. These are the errors in the
  block matrix and in the community proportions estimated with the predicted
  labels, i.e. how clustering error propagates into the parameters a plug-in
  estimator would use. The oracle row gives the finite-sample floor.
* **time_s**: wall-clock time of the method call, including the spectral
  initialisation inside the EM methods.

## The experiment grid

| phase | varies | fixed | T values | reps |
|---|---|---|---|---|
| `phase_a` | a in {0, ..., 0.7} | N = 100, K = 2 | 25, 50, 100, 200, 500, 1000 | 50 |
| `phase_b` | a, N in {100, 200, 500, 1000} | K = 2 | 100, 500 | 30 |
| `phase_c` | a, K in {2, 3, 4, 6, 8} | N = 500 | 100, 500 | 30 |

For each (scenario, replicate) one graph and one series of length max(T) are
simulated, and methods are run on the prefixes `Y[:T]`. The T axis therefore
means "the same process, observed for longer".

## Running

```bash
uv run python -m sbm_clustering.experiments smoke                  # few seconds
uv run python -m sbm_clustering.experiments phase_a --workers 8    # ~1 min
uv run python -m sbm_clustering.experiments phase_b --workers 8
uv run python -m sbm_clustering.experiments phase_c --workers 8
uv run python -m sbm_clustering.figures all                        # -> figures/
uv run python -m sbm_clustering.figures phase_c --metric overlap
uv run pytest
```

* Results are written to `results/<phase>.csv`, one row per
  (scenario, replicate, T, method), with all scenario parameters and every
  metric. Rows are appended as tasks finish, and `--resume` skips tasks that
  are already in the file.
* For PBS array jobs, use `--shard $PBS_ARRAY_INDEX --n-shards <n>`. Each shard
  writes `results/<phase>_shard<i>.csv`, and `figures.py` merges all
  `<phase>*.csv` files.
* Any single row can be regenerated exactly with
  `data.simulate_rep(scenario, rep, T, base_seed)`.

## Figures

`plotting.py` is the single place that defines the figure style. Figures are
drawn at their final printed size (3.5 in single column, 7.2 in double
column), with 8 pt serif text and STIX maths. Each method has a fixed colour
from a colour-blind-safe palette plus its own marker, and the line style
encodes the data source (solid = graph, dashed = counts, dash-dot = both).
Output is PDF with embedded TrueType fonts plus a 300 dpi PNG. Curves are means
over replicates with 95% t-intervals.
