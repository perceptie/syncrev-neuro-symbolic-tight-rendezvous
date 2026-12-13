"""Direct permanent-drive and radio fault injection under the bounded-leg hypothesis."""

from itertools import combinations
import numpy as np
from .env import SyncRevEnv


class PermanentFaultEnv(SyncRevEnv):
    def inject(self, count):
        if self.t or self.mode != "makespan" or self.p_disrupt:
            raise ValueError("inject at launch on deterministic, pre-released missions")
        ids = np.random.default_rng([self._seed_base, 812]).permutation(self.n_agents)
        for group in combinations(ids, count):
            healthy = np.ones(self.n_agents, bool)
            healthy[list(group)] = False
            if np.all(self.skills[healthy].sum(0) >= self.requirements):
                break
        else:
            raise ValueError(
                "no redundant fleet subset satisfies healthy skill coverage"
            )
        self.faulted = set(map(int, group))
        self.evicted = set()
        self.healthy = healthy
        # Shortest paths start and end at tasks or depots in this static recovery run.
        # For mid-leg revisions use the full graph diameter plus endpoint connectors.
        from scipy.sparse import csr_matrix

        graph = self.world._graph()
        triples = [
            (i, j, w * self.world.grid) for i, row in enumerate(graph) for j, w in row
        ]
        src, dst, cost = zip(*triples)
        diameter = _diameter(
            self.world, csr_matrix((cost, (src, dst)), shape=(len(graph), len(graph)))
        )
        self.nominal_max = float((diameter + 4 * self.world.grid) / self.speeds.min())
        self.leg_max = self.nominal_max
        self.evict_after = self.leg_max + self.dt
        self.frozen_positions = {}
        self.eviction_log = []
        self.reservation_due = {}
        for i in sorted(self.faulted):
            j = int(np.argmax((self.requirements * self.skills[i]).sum(1)))
            super()._travel(i, j)
            self.frozen_positions[i] = self.position[i].copy()
            self._arm_watchdog(i)
        return self

    def bound(self):
        travel, execution = self.leg_max, float(self.durations.max())
        overdue = self.nominal_max + self.evict_after
        return (
            self.n_tasks
            * (
                self.gates.recovery_after
                + max(travel + execution, self.gates.tau_dwell, overdue)
                + travel
                + execution
                + 3 * self.dt
            )
            + len(self.faulted) * (overdue + self.dt)
            + travel
            + self.dt
        )

    def _position(self, i):
        if i in getattr(self, "frozen_positions", {}):
            return self.frozen_positions[i]
        return super()._position(i)

    def _can_leave(self, i):
        return i not in getattr(self, "evicted", ()) and super()._can_leave(i)

    def _recovery_candidates(self):
        return np.asarray(
            [i for i in range(self.n_agents) if i not in self.evicted], dtype=int
        )

    def _arm_watchdog(self, i):
        token = int(self.leg[i])
        due = self.nominal[i] + self.evict_after
        self.reservation_due[i] = (token, due)
        self._schedule(due, "evict_overdue", i, token)

    def _travel(self, i, j):
        if i in self.evicted:
            return  # public, permanent exclusion
        if i in self.faulted:
            return  # an unacknowledged command cannot move the plant
        super()._travel(i, j)
        self._arm_watchdog(i)

    def decision_agents(self):
        return [i for i in super().decision_agents() if i not in self.faulted]

    def _send_one(self, i, j, revised):
        if i in self.faulted:
            raise AssertionError("failed radio attempted transmission")
        return super()._send_one(i, j, revised)

    def _start(self, j):
        before = self.commitment.copy()
        # Released surplus reservations never restore a mechanically frozen robot.
        super()._start(j)
        for i in np.flatnonzero((before == j) & (self.commitment < 0)):
            if i not in self.faulted:
                self.reservation_due.pop(
                    i, None
                )  # operational radio acknowledges cancellation
            elif self.status[i] == "idle":
                self._idle.discard(i)
                self.status[i] = "silent"

    def _handle(self, kind, args):
        if kind == "evict_overdue":
            i, leg = args
            if self.reservation_due.get(i) == (leg, self.t) and not self.arrival_ack[i]:
                self._unassign(i)
                self._idle.discard(i)
                self.evicted.add(i)
                self.status[i] = "evicted"
                self.leg[i] += 1
                self.eviction_log.append((int(i), self.t))
                self._dirty = True
                self.done = self.finished.all() and self._returned()
            return
        if kind == "reply" and args[1] in self.faulted:
            owner, peer, leg, *_ = args
            self._pending_ids.pop((owner, peer), None)
            self._pending.pop((owner, peer), None)
            self._pending_legs.discard((peer, leg))
            return  # radio failure suppresses the reply after its request was charged
        if kind == "arrive":
            i, leg = args
            if i in getattr(self, "faulted", ()):
                return
            if self.leg[i] == leg:
                self.reservation_due.pop(i, None)  # positive arrival acknowledgment
        return super()._handle(kind, args)

    def _returned(self):
        return (
            self.evicted == self.faulted and (self.status[self.healthy] == "home").all()
        )


def _diameter(world, matrix):
    from scipy.sparse.csgraph import shortest_path

    if not hasattr(world, "_fault_diameter"):
        world._fault_diameter = shortest_path(matrix, directed=False).max()
    return world._fault_diameter
