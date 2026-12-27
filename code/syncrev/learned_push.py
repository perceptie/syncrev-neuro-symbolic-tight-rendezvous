"""Public contact features, paired channel draws, and a NumPy broadcast gate."""

from dataclasses import dataclass
import numpy as np


def prior_expected_stall(z_obs):
    return 13.5 if z_obs else 0.75


def contact_features(
    budget, capacity, penalty, observed, coalition, traffic, gate, pre_overdue
):
    return np.asarray(
        [
            budget / max(1, capacity),
            np.clip(penalty / 10, 0, 4),
            observed,
            bool(coalition),
            min(1, traffic / 4),
            gate >= 0,
            bool(pre_overdue),
        ],
        dtype=float,
    )


def keyed_event(probability, seed, agent, leg, gate, serial, salt):
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0,1]")
    if not probability:
        return False
    rng = np.random.default_rng(
        [int(seed), int(agent), int(leg), int(gate) + 1, int(serial) + 1, salt]
    )
    return rng.random() < probability


@dataclass
class LearnedPushGate:
    """7 -> 32 tanh -> 1 sigmoid, trained with paired mission returns."""

    weights: np.ndarray
    size = 7 * 32 + 32 + 32 + 1

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=float)
        if self.weights.shape != (self.size,) or not np.isfinite(self.weights).all():
            raise ValueError("invalid learned gate weights")

    @classmethod
    def random(cls, seed):
        return cls(np.random.default_rng(seed).normal(0, 0.2, cls.size))

    def probability(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape[-1] != 7:
            raise ValueError("expected seven public features")
        w = self.weights
        h = np.tanh(x @ w[:224].reshape(7, 32) + w[224:256])
        return 1 / (1 + np.exp(-np.clip(h @ w[256:288] + w[-1], -500, 500)))

    def __call__(self, x):
        return bool(self.probability(x) >= 0.5)

    def save(self, path):
        np.savez_compressed(path, weights=self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["weights"])
