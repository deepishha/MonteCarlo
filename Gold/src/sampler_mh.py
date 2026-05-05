import numpy as np
from scipy.stats import norm


def log_likelihood(data, break_point):
    s1, s2 = data[:break_point], data[break_point:]
    if len(s1) < 2 or len(s2) < 2: return -np.inf

    # Fitness: Piecewise Gaussian mean model
    ll = np.sum(norm.logpdf(s1, np.mean(s1), np.std(s1) + 1e-6))
    ll += np.sum(norm.logpdf(s2, np.mean(s2), np.std(s2) + 1e-6))
    return ll


def run_mh_sampler(data, iterations=10000):
    n = len(data)
    curr_break = n // 2
    curr_ll = log_likelihood(data, curr_break)
    samples = []

    for _ in range(iterations):
        # Proposal: Shift break point index
        prop = int(curr_break + np.random.normal(0, 15))
        if 2 <= prop < n - 2:
            prop_ll = log_likelihood(data, prop)
            # Acceptance logic
            if np.log(np.random.rand()) < (prop_ll - curr_ll):
                curr_break, curr_ll = prop, prop_ll
        samples.append(curr_break)
    return np.array(samples)