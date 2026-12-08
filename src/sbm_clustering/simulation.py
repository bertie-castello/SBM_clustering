'''
simulation.py -- data-generating side: a directed SBM and a network Poisson autoregression (PAR) on it.

    lambda_t^i = psi( mu^{C(i)} + (1/N) sum_j xi^{j->i} sum_{l=1}^{L} phi_l^{C(j)->C(i)} Y_{t-l}^j )
    Y_t^i | past ~ Poisson(lambda_t^i)

Conventions (used everywhere in the package)
    xi[j, i] = 1                means an edge j -> i
    K x K arrays [a, b]         mean a -> b  (row = sender community, column = receiver community)
    kernel.table(L)[l-1, a, b]  is phi_l^{a->b}, the kernel at lag l

Contents
    link functions  identity, LINKS
    graph           sample_labels, sample_adjacency, SBM
    kernel          ExponentialKernel
    stability       spectral_radius, scaling_factor
    counts          PAR
'''

import numpy as np


# ---------------------------------------------------------------- link functions

def identity(x):
    '''Identity link psi(x) = x.'''
    return x


LINKS = {"identity": identity,      # link functions psi, chosen by name in PAR
         "exponential": np.exp}


# ---------------------------------------------------------------- graph

def sample_labels(N, alpha, rng):
    '''
    (N, alpha, rng) -> labels (N,): community of each node, drawn independently with probabilities alpha

    N     = number of nodes
    alpha = community probabilities (K,), summing to 1
    rng   = numpy Generator
    '''
    K = len(alpha)
    labels = rng.choice(a = K, size = N, replace = True, p = alpha)
    return labels


def sample_adjacency(labels, P, rng):
    '''
    (labels, P, rng) -> xi (N x N): directed adjacency matrix, xi[j, i] = 1 if edge j -> i, zero diagonal

    each edge j -> i is an independent Bernoulli(P[labels[j], labels[i]])
    labels = community of each node (N,)
    P      = edge probabilities (K x K), P[a, b] = prob of an edge a -> b
    rng    = numpy Generator
    '''
    xi = P[labels][:, labels]   # (N, N) edge probabilities
    xi = rng.binomial(1, xi)    # one Bernoulli draw per entry
    np.fill_diagonal(xi, 0)     # no self-loops
    return xi


class SBM:
    '''
    Directed stochastic block model: community labels and one sampled adjacency matrix.

    SBM(alpha, P, rng, N=...)       samples the labels from alpha, then the edges
    SBM(alpha, P, rng, labels=...)  uses the given labels (e.g. fixed equal community sizes), then samples the edges
    (giving both is allowed only if len(labels) == N)

    alpha  = community probabilities (K,)
    P      = edge probabilities (K x K), P[a, b] = prob of an edge a -> b
    rng    = numpy Generator, used for the labels (if sampled) and the edges

    attributes: alpha, P, K, N, labels (N,), xi (N x N) with xi[j, i] = 1 if edge j -> i
    '''
    def __init__(self, alpha, P, rng, N=None, labels=None):
        self.K = len(alpha)
        self.alpha = np.asarray(alpha)
        self.P = np.asarray(P)
        if (labels is not None) and (N is not None):
            if len(labels) != N:
                raise ValueError("N must equal len labels. Choose one")
            else:
                self.N = N
                self.labels = np.asarray(labels)
        elif (labels is not None) and (N is None):
            self.N = len(labels)
            self.labels = np.asarray(labels)
        elif (labels is None) and (N is not None):
            self.N = N
            self.labels = sample_labels(self.N, self.alpha, rng)
        else:
            raise ValueError("Please provide either N or labels")
        self.xi = sample_adjacency(self.labels, self.P, rng)


# ---------------------------------------------------------------- kernel

class ExponentialKernel:
    '''
    Exponential kernel phi_l^{a->b} = excitation[a, b] * exp(-decay[a, b] * l), l = 1, 2, ...

    excitation = (K x K), [a, b] = a -> b
    decay      = (K x K), same layout

    Any other kernel class only needs the same two methods (table, scaled) to work with PAR and spectral_radius.
    '''
    def __init__(self, excitation, decay):
        self.excitation = np.asarray(excitation, dtype=float)
        self.decay = np.asarray(decay, dtype=float)

    def table(self, max_lag):
        '''(max_lag) -> table (max_lag x K x K), table[l-1, a, b] = phi_l^{a->b}'''
        lags = np.arange(1, max_lag + 1)
        table = self.excitation * np.exp(- self.decay * lags[:, None, None])
        return table

    def scaled(self, factor):
        '''Return a NEW kernel with excitation multiplied by factor (this kernel is left unchanged).'''
        return ExponentialKernel(self.excitation * factor, self.decay)


# ---------------------------------------------------------------- stability

def spectral_radius(kernel, graph, max_lag):
    '''
    Spectral radius of the mean-field branching matrix. The process is stable iff this is < 1.

    kernel  : any kernel object with a .table(max_lag) method -> (max_lag, K, K), [l-1, a, b] = a -> b
    graph   : SBM object (uses graph.alpha and graph.P, with P[a, b] = prob of edge a -> b)
    max_lag : truncation of the kernel
    '''
    mass = kernel.table(max_lag).sum(axis=0)        # (K, K): total excitation a -> b, summed over lags
    G = graph.alpha[:, None] * graph.P * mass       # G[a, b] = alpha_a * P[a, b] * mass[a, b]
    return np.abs(np.linalg.eigvals(G)).max()


def scaling_factor(kernel, graph, max_lag, target):
    '''
    (kernel, graph, max_lag, target) -> factor such that kernel.scaled(factor) has spectral radius = target

    the spectral radius is linear in the excitation, so factor = target / current radius
    '''
    rho = spectral_radius(kernel, graph, max_lag)
    factor = target / rho
    return factor


# ---------------------------------------------------------------- counts

class PAR:
    '''
    Network Poisson autoregression on an SBM graph (model at the top of this file).

    graph   = SBM object (labels and adjacency)
    max_lag = kernel truncation L
    mu      = baselines (K,), one per community
    kernel  = kernel object with .table(max_lag), e.g. ExponentialKernel; [l-1, a, b] = a -> b
    link    = name of the link function psi in LINKS ("identity" or "exponential")

    Raises ValueError if the spectral radius is >= 1 (the counts would explode):
    rescale the kernel first, e.g. kernel.scaled(scaling_factor(kernel, graph, max_lag, target=0.9)).
    '''
    def __init__(self, graph, max_lag, mu, kernel, link = "identity"):
        self.graph = graph
        self.max_lag = max_lag
        self.mu = np.asarray(mu, dtype=float)
        self.kernel = kernel
        if link not in LINKS:
            raise ValueError("Link is not in LINKS dictionary")
        else:
            self.link = LINKS[link]

        if spectral_radius(kernel, graph, max_lag) >= 1:
            raise ValueError("Must scale kernel; spectral radius >=1, process will explode.")

    def simulate(self, T, rng):
        '''
        (T, rng) -> Y, Lambda: counts and intensities, both (T x N), starting from no past events

        T   = number of time steps (no burn-in is removed here)
        rng = numpy Generator for the Poisson draws
        '''
        n = self.graph.N
        L = self.max_lag
        labs = self.graph.labels
        xi = self.graph.xi

        Y = np.zeros((T, n))
        Lambda = Y.copy()
        baseline = self.mu[self.graph.labels]

        # weights W[l-1, i, j] = phi_l^{C(j)->C(i)} xi[j, i] / N: what node i receives from node j at lag l
        kernel_table = self.kernel.table(L)
        W = kernel_table[:, labs][:, :, labs] * xi * 1/n   # [l-1, j, i]: sender j, receiver i
        W = np.ascontiguousarray(W.transpose(0, 2, 1))     # [l-1, i, j]: row i = incoming weights of node i
        # ascontiguousarray stores the transposed array contiguously in memory, so W[l-1] @ Y[t-l] uses fast BLAS
        # (on the transposed view, the matrix product jumps around in memory and is ~100x slower)

        for t in range(T):
            rates = baseline.copy()
            for l in range(1, min(t, self.max_lag) + 1):
                rates = rates + W[l-1] @ Y[t-l, :]
            rates = self.link(rates)
            Lambda[t, :] = rates
            Y[t, :] = rng.poisson(rates)

        return Y, Lambda
