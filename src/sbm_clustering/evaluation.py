'''
evaluation.py -- scoring a clustering against the true labels.

Used only to measure performance: no fitting code may use the true labels.
'''

import numpy as np
from itertools import permutations


def best_accuracy(assignments, labels):
    '''
    (assignments, labels) -> best_assignment (N,), best_score (int)

    Cluster numbers are arbitrary (a method may call community 0 "2"), so try every relabelling of the
    clusters and keep the one that matches the true labels best.

    assignments    = estimated cluster of each node (N,), integers 0..K-1
    labels         = true community of each node (N,), integers 0..K-1
    best_assignment = assignments after the best relabelling
    best_score      = number of correctly labelled nodes under that relabelling

    Tries all K! permutations: fine for small K (K = 10 is already ~3.6 million).
    '''
    clusters = max(assignments.max(), labels.max()) + 1   # robust to empty clusters (np.unique would undercount)
    perms = np.array(list(permutations(range(clusters))))
    score = np.array([(p[assignments] == labels).sum() for p in perms])
    best_assignment = perms[score.argmax()][assignments]
    best_score = max(score)
    return best_assignment, best_score
