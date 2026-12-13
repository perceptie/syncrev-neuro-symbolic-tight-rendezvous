"""Survival-conditioned travel delays and one-shot query values in cost units."""
import numpy as np


def _remaining_floor(age, delta_min):
    age = np.asarray(age, dtype=float)
    if not 0 <= delta_min < np.inf or np.any(age < 0) or not np.all(np.isfinite(age)):
        raise ValueError("age and delay floor must be finite and nonnegative")
    return np.maximum(0., delta_min-age)


def survival_posterior(delta, rho=.35, mu_s=1/2.5, mu_l=1/20., delta_min=25.):
    """Severe posterior, mean and variance given a disrupted leg still outstanding."""
    if not (0 < rho < 1 and 0 < mu_l < mu_s < np.inf):
        raise ValueError("require 0 < rho < 1 and 0 < mu_l < mu_s")
    age = np.asarray(delta, dtype=float)
    floor = _remaining_floor(age, delta_min)
    log_ratio = -(mu_s-mu_l)*age - mu_l*np.minimum(age, delta_min)
    p = 1/(1+((1-rho)/rho)*np.exp(log_ratio))
    short, long = 1/mu_s, floor+1/mu_l
    mean = (1-p)*short + p*long
    variance = (1-p)*short**2 + p/mu_l**2 + p*(1-p)*(long-short)**2
    return p, mean, variance


def decision_flipping_voi(p, c0=None, c1=None, cr=8., latency=1.,
                          mu_s=1/2.5, mu_l=1/20., *, delta_min=25., age=0., exact_eta=False):
    """Gain over the best immediate commitment. Costs c0/c1 refer to request age.

    Omitting costs gives unit waiting cost per second. An exact ETA enables a
    choice conditional on the realized residual duration after message delivery.
    """
    floor = _remaining_floor(age, delta_min)
    if not (0 <= cr < np.inf and 0 <= latency < np.inf and 0 < mu_l < mu_s < np.inf):
        raise ValueError("invalid revision cost, latency or exponential rates")
    p = np.asarray(p, dtype=float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("posterior must be in [0,1]")
    a0, a1 = 1/mu_s, floor+1/mu_l
    c0 = np.asarray(a0 if c0 is None else c0)
    c1 = np.asarray(a1 if c1 is None else c1)
    if not np.all((0 < c0) & (c0 <= c1) & (c1 < np.inf)):
        raise ValueError("require finite positive ordered retaining costs")

    def wait_prefix(u, r, mu):
        return np.minimum(u,r) - np.expm1(-mu*np.maximum(0.,u-r))/mu

    def query_cost(r, mu, rate):
        if exact_eta:
            return rate*wait_prefix(latency+cr/rate, r, mu)
        survival = np.exp(-mu*np.maximum(0.,latency-r))
        after = np.maximum(0.,r-latency)+1/mu
        return rate*wait_prefix(latency,r,mu) + survival*np.minimum(rate*after,cr)

    base = np.minimum((1-p)*c0+p*c1, cr)
    queried = (1-p)*query_cost(0.,mu_s,c0/a0) + p*query_cost(floor,mu_l,c1/a1)
    return np.maximum(0.,base-queried)


def passive_adjusted_voi(p, c0, c1, cr, latency, mu_s, mu_l, delta_min=25.,
                         age=0., passive_wait=2.5):
    """Value of a delayed regime label against immediate or passive decisions.

    None for either retain cost denotes unit waiting cost in that regime.
    After passive waiting, only arrival or survival is observable.
    """
    floor = _remaining_floor(age, delta_min)
    if not (0 <= cr < np.inf and 0 <= latency < np.inf and 0 <= passive_wait < np.inf
            and 0 < mu_l < mu_s < np.inf):
        raise ValueError("invalid revision cost, deadline or exponential rates")
    p = np.asarray(p, dtype=float)
    c0 = np.asarray(1/mu_s if c0 is None else c0, dtype=float)
    c1 = np.asarray(floor+1/mu_l if c1 is None else c1, dtype=float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("posterior must be in [0,1]")
    if not np.all((0 < c0) & (c0 <= c1) & (c1 < np.inf)):
        raise ValueError("require finite positive ordered retaining costs")

    def revise_if_outstanding(deadline, offset, rate, retain):
        tail = -rate*np.maximum(0., deadline-offset)
        prefix = np.minimum(deadline, offset) - np.expm1(tail)/rate
        return retain/(offset+1/rate)*prefix + cr*np.exp(tail)

    # A regime label permits a separate continuation decision in each regime.
    query = ((1-p)*np.minimum(c0, revise_if_outstanding(latency, 0., mu_s, c0))
             + p*np.minimum(c1, revise_if_outstanding(latency, floor, mu_l, c1)))
    # Without a label, all survivors must share the same continuation decision.
    passive_revision = ((1-p)*revise_if_outstanding(passive_wait, 0., mu_s, c0)
                        + p*revise_if_outstanding(passive_wait, floor, mu_l, c1))
    immediate = np.minimum((1-p)*c0+p*c1, cr)
    return np.maximum(0., np.minimum(immediate, passive_revision)-query)
