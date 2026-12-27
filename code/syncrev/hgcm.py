"""Commitment ledger masks. A True entry is a legal action."""
from dataclasses import InitVar, dataclass
import numpy as np


@dataclass(frozen=True)
class HGCM:
    allow_voluntary_idle: bool = False
    allow_revision: bool = True
    use_hgcm_hysteresis: bool = True
    use_open_cap: bool = True
    use_bayesian_belief: bool = True
    oracle_full_info: bool = False
    k_open: int | None = None
    tau_dwell: float = 5.
    tau_lock: float = 1.
    epsilon: float = 1.
    recovery_after: float = 20.
    allow_substitution: bool = True
    n_agents: InitVar[int] = 15

    def __post_init__(self, n_agents):
        if self.k_open is None:
            object.__setattr__(self, "k_open", max(3, round(n_agents / 2.5)))
        if self.k_open < 1 or self.tau_dwell <= 0 or self.recovery_after <= 0:
            raise ValueError("positive k_open, tau_dwell and recovery_after required")
        if min(self.tau_lock,self.epsilon) < 0:
            raise ValueError("negative time threshold")

    def can_leave(self, status, remaining, since_check, fresh):
        if status in ("executing","returning","home"):
            return False
        if status == "idle":
            return True
        if not self.allow_revision:
            return False
        if not self.use_hgcm_hysteresis:
            return True
        if status == "travel" and 0 < remaining <= self.tau_lock:
            return False
        return since_check >= self.tau_dwell or fresh

    def task_mask(self, skill, req, reserved, count, current, can_leave, focus=-1):
        """Rows are active unfinished tasks. current/focus are local row IDs."""
        valid = np.zeros(len(req)+1, bool)
        valid[0] = True                    # a locked agent can always retain its current state
        if current >= 0:
            valid[current+1] = True
        if not can_leave:
            return valid
        candidates = np.any((req>reserved) & (skill>0),axis=1)
        if focus >= 0:
            candidates &= np.arange(len(req)) == focus
        elif (self.use_open_cap and np.count_nonzero(count) >= self.k_open
              and not (current >= 0 and count[current] == 1)):
            candidates &= count>0
        valid[0] = (self.allow_voluntary_idle and focus < 0) or current >= 0 or not candidates.any()
        valid[1:] |= candidates
        return valid


def progress(requirements, reserved):
    covered = np.minimum(requirements,reserved).sum(axis=1)
    return covered / requirements.sum(axis=1)


def recovery_target(active, requirements, reserved, count):
    """Keep the most advanced unfinished coalition; ties use stable task ID."""
    if not len(active):
        return -1
    score = progress(requirements[active],reserved[active])
    return int(active[np.lexsort((active,-(count[active]>0).astype(int),-score))[0]])


def release_order(agents, commitment, scores):
    """Idle robots first, then members of least-progress donor task, then ID."""
    task = commitment[agents]
    ranking = np.where(task<0,-1.,scores[np.maximum(task,0)])
    return agents[np.lexsort((agents,ranking))]

