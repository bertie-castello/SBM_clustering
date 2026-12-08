import numpy as np
from dataclasses import dataclass

# link functions psi, chosen by name in PAR
def identity(x):
    return x

LINKS = {"identity": identity,
         "exponential": np.exp}

def sample_labels(N, alpha, rng):
    K = len(alpha)
    labels = rng.choice(a = K, size = N, replace = True, p = alpha)
    return labels


def sample_adjacency(labels, P, rng):
    n = len(labels)
    xi = P[labels][:, labels] # probability matrix
    xi = rng.binomial(1, xi) # draw the array one bernoulli per entry
    np.fill_diagonal(xi, 0)
    return xi

# SBM CLASS 

class SBM:
    '''Directed SBM. Create object with ...'''
    def __init__(self, alpha, P, rng, N=None, labels=None):
        self.K = len(alpha)
        self.alpha = np.asarray(alpha)
        self.P = np.asarray(P)
        if (labels is not None) and (N is not None):
            if len(labels) != N:
                raise ValueError("N must equal len labels. Choose one")
            else: 
                self.N = N
                self.labels = labels
        elif (labels is not None) and (N is None):
            self.N = len(labels)
            self.labels = np.asarray(labels)
        elif (labels is None) and (N is not None):
            self.N = N
            self.labels = sample_labels(self.N, self.alpha, rng)
        else:
            raise ValueError("Please provide either N or labels")
        self.xi = sample_adjacency(self.labels, self.P, rng)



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
    rho = spectral_radius(kernel, graph, max_lag)
    factor = target / rho
    return factor 


# kernel class - for now just exponential but this way PAR extendable to other cases
class ExponentialKernel:
    '''table method returns kernel table L x K x K (lags by comms by comms)'''
    def __init__(self, excitation, decay):
        self.excitation = np.asarray(excitation, dtype=float)
        self.decay = np.asarray(decay, dtype=float)

    def table(self, max_lag):
        lags = np.arange(1, max_lag + 1)
        table = self.excitation * np.exp(- self.decay * lags [:, None, None])
        return table
    
    def scaled(self, factor):
        return ExponentialKernel(self.excitation * factor, self.decay)
              

# PAR CLASS
class PAR:
    '''PAR class'''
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
        # relabellings
        n = self.graph.N
        L = self.max_lag
        labs = self.graph.labels
        xi = self.graph.xi

        # initialise, calculate weight matrix (sum part of the )
        Y = np.zeros((T, n))
        Lambda = Y.copy()
        baseline = self.mu[self.graph.labels]
        kernel_table = self.kernel.table(L)
        W = kernel_table[:, labs][:, :, labs] * xi * 1/n
        W = np.ascontiguousarray(W.transpose(0, 2, 1)) # transposition so the weight matrix has the incoming weights. lambda_i uses the incoming weights for all j =/= i 
        # ascontiguousarray stores it contiguously in memory so that optimised numpy multiplication can run much faster. otherwise the multiplier jumps around

        for t in range(T):
            rates = baseline.copy()
            for l in range(1, min(t, self.max_lag) + 1):
                rates = rates + W[l-1] @ Y[t-l, :]
            rates = self.link(rates)
            Lambda[t, :] = rates
            Y[t, :] = rng.poisson(rates)

        return Y, Lambda
