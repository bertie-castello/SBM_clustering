import numpy as np
import matplotlib.pyplot as plt

class SBM:
    def __init__(self, v, comm_prob, block_mat):
        self.v = v
        self.comm_prob = comm_prob
        self.n_comm = len(comm_prob)
        self.comm = np.random.choice(self.n_comm, size = self.v, p = comm_prob)
        self.block_mat = block_mat

    def generate_graph(self):
        # Community assignment 
        # Adjacency matrix 
        adj = np.zeros((self.v, self.v))
        for i in range(self.v):
            for j in range(self.v):
                p = self.block_mat(self.comm[i], self.comm[j])
                adj[i, j] = np.random.binomial(1, p)
        return adj

def sbm_hyperprior(self,l_v = 30, l_c = 2, alpha = 1):
    v = np.random.poisson(l_v)
    c = np.random.poisson(l_c)
    comm_prob = np.random.dirichlet(alpha * np.ones(c))
    block_mat = np.random.uniform(0, 1, size = (c, c))
    return v, comm_prob, block_mat
