'''
vem.py -- inference side: variational EM for the community labels when the graph is known.

Model: the SBM + PAR of simulation.py. Latent: the community z_i of each node.
Mean-field approximation q(z) = prod_i r_i, with responsibilities r_ih = q(z_i = h).

Conventions (as in simulation.py)
    xi[j, i] = 1                          means an edge j -> i
    K x K arrays (excitation, decay, P)   are [l, h] = l -> h, so column h = into community h
    Y                                     counts with the burn-in already removed (T x N)
    rates are only computed for t >= max_lag, so time sums run over the last T - max_lag steps

Contents
    parameters   VEMParams
    helpers      compute_U_matrix, community_rate_VEM
    E-step       sender_term, compute_resp_VEM
    M-step       Q_h_VEM, neg_Q_h_VEM, m_step_VEM
    EM loop      em_VEM

Public interface (what the notebook uses): VEMParams, compute_resp_VEM, m_step_VEM, em_VEM.
'''

import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize
from scipy.special import logsumexp

from .simulation import LINKS, ExponentialKernel
from .evaluation import best_accuracy


# ---------------------------------------------------------------- parameters

@dataclass
class VEMParams:
    '''
    Parameters of the graph-known VEM. All K x K arrays in [l, h] = l -> h layout.

    mu     = baselines (K,)
    kernel = ExponentialKernel(excitation, decay), both (K x K)
    P      = edge probabilities (K x K)
    pi     = community proportions (K,)
    '''
    mu: np.ndarray      # np.ndarray is the type of an array; np.array is the function that creates one
    kernel: ExponentialKernel
    P: np.ndarray
    pi: np.ndarray

    @classmethod
    def from_process(cls, par):
        '''True parameters of a simulated PAR object, in VEMParams form (pi = the graph's alpha).'''
        return cls(mu = par.mu, kernel = par.kernel, P = par.graph.P, pi = par.graph.alpha)


# ---------------------------------------------------------------- helpers shared by the E- and M-step

def compute_U_matrix(Y, xi, r):
    '''
    (Y, xi, r) -> U (T x N x K): counts of each node's in-neighbours, weighted by their responsibilities

    U_til = Sum_j y_tj xi_ji r_jl   (what node i receives from community l at time t, in the mean-field sense)

    Y  = counts (T x N)
    xi = adjacency (N x N), xi[j, i] = 1 if edge j -> i
    r  = responsibilities (N x K)
    '''
    U = np.einsum('tj,ji,jl -> til', Y, xi, r, optimize=True)
    return U


def community_rate_VEM(mu_h, excitation_h, decay_h, U, max_lag, N, link="identity"):
    '''
    (mu_h, excitation_h, decay_h, U, N) -> rate ((T - max_lag) x n_nodes)

    rate[s, i] = lambda_{t,i} if node i were in community h, with t = s + max_lag

    mu_h         = baseline of community h (scalar)
    excitation_h = excitation into h from each community (K,)   i.e. excitation[:, h]
    decay_h      = decay into h from each community (K,)        i.e. decay[:, h]
    U            = weighted neighbour counts (T x n_nodes x K), possibly a subset of nodes
    N            = total number of nodes in the network (for the 1/N factor), NOT U.shape[1]
    link         = name of the link function in LINKS
    '''
    T, n_nodes, K = U.shape
    kernel_table = excitation_h[:, None] * np.exp(-decay_h[:, None] * np.arange(1, max_lag + 1)[None, :])  # (K, max_lag)
    rate = np.full((T - max_lag, n_nodes), mu_h)
    for l in range(1, max_lag + 1):
        rate += 1/N * U[max_lag - l: T - l] @ kernel_table[:, l-1]
    return LINKS[link](rate)


# ---------------------------------------------------------------- E-step

def sender_term(Y, r, xi, excitation, decay, lam, max_lag, order=2):
    '''
    (Y, r, xi, excitation, decay, lam) -> S (N x K): evidence about z_i from node i's out-neighbours

    S_ih ~ Sum_l Sum_t [ V^l_ti delta^{h->l}_ti - 1/2 W^l_ti (delta^{h->l}_ti - dbar^l_ti)^2 ]
    delta^{h->l}_ti = (1/N) Sum_k phi_k^{h->l} y_{t-k,i}   node i's contribution to a community-l out-neighbour, if i in h
    dbar^l_ti       = Sum_a r_ia delta^{a->l}_ti            its current mean-field contribution
    V^l_ti = Sum_m xi_im r_ml (y_tm / lam^l_tm - 1)         out-neighbours' residuals
    W^l_ti = Sum_m xi_im r_ml y_tm / (lam^l_tm)^2

    Y          = counts, burn-in removed (T x N)
    r          = responsibilities (N x K)
    xi         = adjacency (N x N), xi[i, m] = 1 if edge i -> m
    excitation = (K x K), excitation[a, b] = a -> b; decay same layout
    lam        = list of K arrays, lam[l] = rate of every node if it were in l ((T - max_lag) x N)
    order      = 2 (default) or 1 (linear term only, for comparison: loses the signal when r is confident)

    Called by compute_resp_VEM when sender_order is not None. Derivation: markdown section
    "Adding sender terms to the likelihood" in two_community_example.ipynb.
    '''
    T, N = Y.shape
    K = r.shape[1]
    Y_cut = Y[max_lag:]

    # delta[h, l, t, i]: node i's counts passed through kernel h -> l, divided by N
    delta = np.zeros((K, K, T - max_lag, N))
    for k in range(1, max_lag + 1):
        phi_k = excitation * np.exp(-decay * k)                  # phi_k[a, b] = kernel a -> b at lag k
        delta += phi_k[:, :, None, None] * Y[max_lag - k: T - k][None, None]
    delta /= N

    # V^l: residuals of out-neighbours, aggregated along outgoing edges (like U, but i -> m instead of j -> i)
    V = np.stack([(r[:, l][None, :] * (Y_cut / lam[l] - 1)) @ xi.T for l in range(K)])   # (K, T', N)
    S = np.einsum('lti,hlti->ih', V, delta)                       # linear term

    if order == 2:
        W = np.stack([(r[:, l][None, :] * Y_cut / lam[l]**2) @ xi.T for l in range(K)])  # (K, T', N)
        dbar = np.einsum('ia,alti->lti', r, delta)                # (K, T', N)
        S -= 0.5 * np.einsum('lti,hlti->ih', W, (delta - dbar[None])**2)
    return S


def compute_resp_VEM(Y, r, xi, params : VEMParams, max_lag, sender_order=None):
    '''
    (Y, r, xi, params) -> new r (N x K), total log-likelihood (scalar)

    E-step: log r_ih = log pi_h + graph terms (receiver + sender edges)
                       + receiver counts term  Sum_t [y_ti log lambda_ti^(h) - lambda_ti^(h)]
                       + sender counts term S_ih (only if sender_order is not None, see sender_term)

    The returned "log-likelihood" is Sum_i log Sum_h exp(log r_ih), the sum of the E-step normalisers.
    It is a convenient monitor, NOT the ELBO: it counts the graph terms of each pair twice and is not
    guaranteed to increase from one EM iteration to the next.

    Y            = counts, burn-in removed (T x N)
    r            = current responsibilities (N x K)
    xi           = adjacency (N x N), xi[j, i] = 1 if edge j -> i, zero diagonal
    params       = VEMParams (mu, kernel, P, pi); kernel and P in [l, h] = l -> h layout
    max_lag      = kernel truncation
    sender_order = None (default): no sender counts term, receiver evidence only
                   1: linear term only (for comparison: loses the signal when r is confident)
                   2: second-order expansion (recommended when kernels depend on the sender's community)
    '''
    mu = params.mu
    excitation = params.kernel.excitation
    decay = params.kernel.decay
    P = params.P
    pi = params.pi
    N, K = r.shape
    U = compute_U_matrix(Y, xi, r)

    # graph terms
    non_xi = 1 - xi
    np.fill_diagonal(non_xi, 0)           # j != i: a node is not its own non-edge
    log_P, log_1mP = np.log(P), np.log(1 - P)
    receiver = np.einsum('jl,ji,lh -> ih', r, xi, log_P) + np.einsum('jl,ji,lh -> ih', r, non_xi, log_1mP)
    sender   = np.einsum('jl,ij,hl -> ih', r, xi, log_P) + np.einsum('jl,ij,hl -> ih', r, non_xi, log_1mP)
    graph_terms = receiver + sender       # (N, K)

    # receiver counts terms; the rates of each community are kept for the sender term
    log_r = np.zeros((N, K))
    lam = []
    for h in range(K):
        lambda_h = community_rate_VEM(mu[h], excitation[:, h], decay[:, h], U, max_lag, N)   # (T - max_lag, N)
        lam.append(lambda_h)
        counts_term = np.sum(Y[max_lag:] * np.log(lambda_h) - lambda_h, axis=0)      # (N,)
        log_r[:, h] = np.log(pi[h]) + graph_terms[:, h] + counts_term

    # sender counts terms (optional)
    if sender_order is not None:
        log_r += sender_term(Y, r, xi, excitation, decay, lam, max_lag, sender_order)

    # normalise each row with log-sum-exp
    log_norm = logsumexp(log_r, axis=1, keepdims=True)   # (N, 1)
    r_new = np.exp(log_r - log_norm)
    total_loglik = log_norm.sum()
    return r_new, total_loglik


# ---------------------------------------------------------------- M-step

def Q_h_VEM(mu_h, excitation_h, decay_h, Y, U, r, h, max_lag, N, link="identity"):
    '''
    (mu_h, excitation_h, decay_h, Y, U, r, h, N) -> Q_h (scalar)

    Reference version, not used by the fitting code: neg_Q_h_VEM computes the same quantity (scaled and
    negated) together with its gradient. Kept because it is easy to read, and useful to check neg_Q_h_VEM.

    Q_h = Sum_i r_ih Sum_t [y_ti log lambda_ti^(h) - lambda_ti^(h)]
    counts part of the Q function for community h; excludes the pi and graph (P) terms,
    which have closed-form updates in m_step_VEM

    mu_h         = baseline of community h (scalar)
    excitation_h = excitation into h from each community (K,)   i.e. excitation[:, h]
    decay_h      = decay into h from each community (K,)        i.e. decay[:, h]
    Y            = counts, burn-in removed (T x n_nodes)
    U            = weighted neighbour counts (T x n_nodes x K), from compute_U_matrix
    r            = responsibilities (n_nodes x K)
    h            = community index
    N            = total number of nodes in the network
    '''
    rate_h = community_rate_VEM(mu_h, excitation_h, decay_h, U, max_lag, N, link)
    time_sum = np.sum(Y[max_lag:] * np.log(rate_h) - rate_h, axis=0)
    return r[:, h] @ time_sum


def neg_Q_h_VEM(theta_h, Y, U, r, h, max_lag, N):
    '''
    (theta_h, Y, U, r, h, N) -> (f, grad): f = -Q_h / (n_h T) and its exact gradient, for minimize(..., jac=True)

    theta_h = [mu_h, excitation_h (K,), decay_h (K,)], length 1 + 2K
    scaled by 1 / (n_h T), with n_h = Sum_i r_ih, so the optimiser sees values of order 1
    other arguments as in Q_h_VEM (Y, U, r may be a subset of nodes; N is the full network size)

    lambda = mu_h + A @ excitation_h,   A_l[t,i] = (1/N) Sum_k e^{-decay_l k} U^l_{t-k,i}
    dlambda/dmu = 1,  dlambda/dexcitation_l = A_l,  dlambda/ddecay_l = -excitation_l B_l,
    B_l[t,i] = (1/N) Sum_k k e^{-decay_l k} U^l_{t-k,i}
    dQ_h/dtheta = Sum_i r_ih Sum_t (y_ti / lambda_ti - 1) dlambda_ti/dtheta
    '''
    T, n_nodes, K = U.shape
    mu_h, excitation_h, decay_h = theta_h[0], theta_h[1:K+1], theta_h[K+1:]
    E = np.exp(-decay_h[:, None] * np.arange(1, max_lag + 1)[None, :])   # (K, max_lag): e^{-decay_l k}
    A = np.zeros((T - max_lag, n_nodes, K))
    B = np.zeros_like(A)
    for k in range(1, max_lag + 1):
        U_k = U[max_lag - k: T - k]                  # (T - max_lag, n_nodes, K): neighbour counts k steps back
        A += U_k * E[:, k-1]
        B += U_k * (k * E[:, k-1])
    A /= N
    B /= N

    rate = mu_h + A @ excitation_h                   # (T - max_lag, n_nodes), same as community_rate_VEM
    Y_cut = Y[max_lag:]
    w = r[:, h][None, :]                             # weight of each node
    Q = np.sum(w * (Y_cut * np.log(rate) - rate))

    G = w * (Y_cut / rate - 1)                       # dQ/dlambda for each (t, i)
    grad = np.concatenate([[G.sum()],
                           np.einsum('ti,til->l', G, A),
                           -excitation_h * np.einsum('ti,til->l', G, B)])
    scale = -1 / (np.sum(r[:, h]) * T)
    return scale * Q, scale * grad


def m_step_VEM(r, Y, max_lag, xi, theta_prev=None, decay_starts=(1.0,)):
    '''
    (r, Y, xi) -> VEMParams (mu, kernel = ExponentialKernel(excitation, decay), P, pi)

    M-step: maximise Q over all parameters given responsibilities r
    pi_h   = n_h / N,  n_h = Sum_i r_ih                                (closed form)
    P_l->h = Sum_{i!=j} xi_ij r_il r_jh / Sum_{i!=j} r_il r_jh         (closed form, clipped away from 0 and 1)
    mu, excitation, decay: L-BFGS-B on neg_Q_h_VEM for each h, with the exact gradient (jac=True)

    r            = responsibilities (N x K)
    Y            = counts, burn-in removed (T x N)
    max_lag      = kernel truncation
    xi           = adjacency (N x N), xi[i, j] = 1 if edge i -> j
    theta_prev   = VEMParams from the previous EM iteration -> warm start from its mu and kernel (much faster);
                   if None, cold start from mu = excitation = 1, trying each decay in decay_starts
    decay_starts = starting decays for a cold start; the best fit over them is kept
    returns a VEMParams; excitation, decay, P in [l, h] layout: column h = into community h
    '''
    U = compute_U_matrix(Y, xi, r)
    T, N, K = U.shape
    n = np.sum(r, axis=0)        # n_h = expected number of nodes in h
    pi = n / N

    P_numerator = np.einsum('ij,il,jh->lh', xi, r, r)
    P_denominator = np.outer(n, n) - np.einsum('il,ih->lh', r, r)
    P = P_numerator / P_denominator
    P = np.clip(P, 1e-10, 1-1e-10)   # protect in case P approaches 0 or 1

    mu = np.ones(K)
    excitation = np.zeros((K, K))
    decay = excitation.copy()
    bounds = [(1e-3, None)] + [(0, None)] * K + [(1e-3, None)] * K

    for h in range(K):          # one optimisation problem per community
        if n[h] < 1e-6:             # empty community: nothing to fit, keep defaults
            continue
        mask = r[:, h] >= 1e-8      # node skipping: nodes with r_ih ~ 0 contribute nothing to Q_h
        Y_h, U_h, r_h = Y[:, mask], U[:, mask, :], r[mask, :]

        if theta_prev is None:      # cold start: one start per decay value
            starts = [np.concatenate([[1.0], np.full(K, 1.0), np.full(K, b0)]) for b0 in decay_starts]
        else:                       # warm start: previous iteration's parameters for community h
            mu_prev, exc_prev, dec_prev = theta_prev.mu, theta_prev.kernel.excitation, theta_prev.kernel.decay
            starts = [np.concatenate([[mu_prev[h]], exc_prev[:, h], dec_prev[:, h]])]

        best = None
        for theta_0 in starts:
            # tight tolerances: the objective is very flat (good vs bad kernels differ by ~1e-3 out of ~40)
            res = minimize(neg_Q_h_VEM, theta_0, args=(Y_h, U_h, r_h, h, max_lag, N), jac=True,
                           method="L-BFGS-B", bounds=bounds,
                           options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000})
            if best is None or res.fun < best.fun:
                best = res
        mu[h] = best.x[0]
        excitation[:, h] = best.x[1:K+1]
        decay[:, h] = best.x[K+1:]
    params = VEMParams(mu, ExponentialKernel(excitation, decay), P, pi)
    return params


# ---------------------------------------------------------------- EM loop

def em_VEM(Y, xi, r_init, max_lag, max_iter=20, tol=1.0, labels=None, decay_starts=(1.0,), sender_order=None):
    '''
    (Y, xi, r_init) -> r (N x K), params (VEMParams from the last M-step), log-likelihood history

    alternates M-step (parameters from r) and E-step (r from parameters) until the
    absolute change in log-likelihood is below tol, or max_iter is reached.
    (absolute, not relative: log y! is dropped, so the log-likelihood is ~1e7 and a relative tol stops too early)
    Note: the monitored quantity is not the ELBO and can go down (see compute_resp_VEM), so this rule can
    stop early or run to max_iter.

    Y            = counts, burn-in removed (T x N)
    xi           = adjacency (N x N), xi[j, i] = 1 if edge j -> i
    r_init       = starting responsibilities (N x K), e.g. one-hot from k-means
    max_lag      = kernel truncation
    labels       = (optional) true labels, only used to print accuracy for monitoring, never for fitting
    decay_starts = starting decays for the first (cold-start) M-step
    sender_order = passed to compute_resp_VEM: None (receiver evidence only), 1 or 2 (add the sender term)
    '''
    r = r_init.copy()
    ll_hist = []
    theta_prev = None                # first M-step starts cold, later ones start from the previous parameters
    for it in range(max_iter):
        params = m_step_VEM(r, Y, max_lag, xi, theta_prev=theta_prev, decay_starts=decay_starts)
        theta_prev = params          # the next M-step warm-starts from these parameters
        r, ll = compute_resp_VEM(Y, r, xi, params, max_lag, sender_order)
        ll_hist.append(ll)
        msg = f"iter {it}: log-lik {ll:.1f}"
        if labels is not None:
            msg += f", accuracy {best_accuracy(r.argmax(axis=1), labels)[1]}/{len(labels)}"
        print(msg)
        if it > 0 and abs(ll_hist[-1] - ll_hist[-2]) < tol:
            break
    return r, params, ll_hist
