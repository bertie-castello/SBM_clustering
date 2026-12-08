# SBM clustering

## About the project

Khabou & Cohen (2026) build a mean-field approximation for inference in
network Poisson count processes on a stochastic block model (SBM). It assumes
the community labels are **known**. This project asks what inference is still
possible when they are not: first estimate the communities, then plug them
into the mean-field estimator.

The first step is to find clustering methods that work in this setting: ones
that use the graph, the count time series, or both. The second step will
measure how clustering error carries over into the mean-field parameter
estimates.

The scope is still open. More broadly, the repo is a collection of algorithms
for clustering network time series, and the methods here are not tied to the
mean-field use case.

## Model

A directed SBM with a network Poisson autoregression (PAR) running on it:

```
lambda_t^i = psi( mu^{C(i)} + (1/N) sum_j xi^{j->i} sum_{l=1}^{L} phi_l^{C(j)->C(i)} Y_{t-l}^j )
Y_t^i | past ~ Poisson(lambda_t^i)
```

Conventions used throughout:

* `xi[j, i] = 1` means an edge j -> i.
* K x K arrays are indexed `[a, b]` = a -> b (row = sender community, column = receiver community).
* `kernel.table(L)[l-1, a, b]` is phi_l^{a->b}, the kernel at lag l.

## Layout

| file | contents |
|---|---|
| `src/sbm_clustering/simulation.py` | data generation: link functions, `SBM` (labels and directed adjacency), `ExponentialKernel`, stability check (`spectral_radius`, `scaling_factor`) and `PAR` (simulates counts and intensities) |
| `src/sbm_clustering/vem.py` | variational EM for the labels when the graph is known: `VEMParams`, E-step `compute_resp_VEM` (with an optional sender-term expansion), M-step `m_step_VEM` (closed form for pi and P, L-BFGS-B with exact gradients for the kernel), loop `em_VEM` |
| `src/sbm_clustering/evaluation.py` | `best_accuracy`: accuracy under the best relabelling of the clusters |
| `two_community_example.ipynb` | worked examples, the methods still being developed, and the derivations |
| `src/old_structure/` | earlier version of the package (benchmark grid, metrics, figures); kept for reference while the repo is rebuilt |

## Methods so far

Packaged in `src/sbm_clustering`:

* **Graph-known VEM** (`vem.py`). Mean-field EM over the community labels.
  It combines the graph likelihood with the Poisson count likelihood of each
  node as a receiver. An optional sender term (first- or second-order
  expansion) also uses the evidence from a node's out-neighbours. This helps
  when the kernels depend on the sender's community.

Still in the notebook:

* k-means on the mean counts
* spectral clustering on the symmetrised adjacency
* Poisson-mixture EM without the graph
* kernel-shape features (lagged correlations with in-neighbours) -> k-means, used to initialise the EM

The notebook also builds failure cases for each method: similar rates with
strong community structure, an Erdos-Renyi graph with different baselines,
and the same means with different memory lengths.

## Setup

```bash
uv sync      # creates .venv; select it as the notebook kernel
```
