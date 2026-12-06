"""Decentralised coordination: Boids flocking, stigmergy (digital pheromone) task allocation, and a lightweight Raft for leader election + replicated swarm state."""
import numpy as np
def boids_step(me, nbrs, goal=None, p=None):
    """me/nbrs: dict(pos=np.array(3), vel=np.array(3)). Returns desired velocity (m/s). Rules: separation, alignment, cohesion, goal seek, speed limit."""
    P = dict(r_sep=25.0, r_nbr=200.0, w_sep=1.8, w_ali=0.6, w_coh=0.4, w_goal=1.0, vmax=12.0, goal_gain=0.3); P.update(p or {})
    sep = ali = coh = np.zeros(3); n = 0; s = np.zeros(3); a = np.zeros(3); c = np.zeros(3)
    for o in nbrs:
        d = o["pos"] - me["pos"]; r = np.linalg.norm(d)
        if r < 1e-6 or r > P["r_nbr"]: continue
        n += 1; a += o["vel"]; c += o["pos"]
        if r < P["r_sep"]: s -= d/r*(P["r_sep"] - r)/P["r_sep"]*P["vmax"]
    v = np.zeros(3)
    if n: v += P["w_sep"]*s + P["w_ali"]*(a/n - me["vel"]) + P["w_coh"]*((c/n - me["pos"])*0.05)
    if goal is not None: g = goal - me["pos"]; v += P["w_goal"]*g/max(np.linalg.norm(g), 1e-6)*min(P["vmax"], np.linalg.norm(g)*P["goal_gain"])
    sp = np.linalg.norm(v); return v if sp <= P["vmax"] else v/sp*P["vmax"]
class PheromoneGrid:
    """Shared map in cells (nx, ny). visit pheromone decays (evaporation) - cells nobody visited recently become attractive; task pheromone marks cells needing a look."""
    def __init__(self, nx, ny, cell=500.0, evap=0.002, origin=(0.0, 0.0)):
        self.nx, self.ny, self.cell, self.evap, self.o = nx, ny, cell, evap, np.array(origin, float); self.visit = np.zeros((nx, ny)); self.task = np.zeros((nx, ny))
    def cell_of(self, pos): i = int((pos[0] - self.o[0])//self.cell); j = int((pos[1] - self.o[1])//self.cell); return min(max(i, 0), self.nx - 1), min(max(j, 0), self.ny - 1)
    def center(self, ij): return self.o + (np.array(ij) + 0.5)*self.cell
    def deposit_visit(self, pos): self.visit[self.cell_of(pos)] += 1.0
    def add_task(self, ij, prio=1.0): self.task[ij] = max(self.task[ij], prio)
    def step(self, dt): self.visit *= np.exp(-self.evap*dt); self.task *= np.exp(-0.0005*dt)
class StigmergyAllocator:
    """Each drone independently picks the cell with the best value = (task + 0.15) / (1 + visit) - travel penalty, drawn with a softmax (no central assigner)."""
    def __init__(self, grid, rng): self.g = grid; self.rng = rng
    def choose(self, pos, taken=()):
        val = (self.g.task + 0.15)/(1.0 + self.g.visit); ii, jj = np.meshgrid(np.arange(self.g.nx), np.arange(self.g.ny), indexing="ij")
        dist = np.hypot(self.g.o[0] + (ii + 0.5)*self.g.cell - pos[0], self.g.o[1] + (jj + 0.5)*self.g.cell - pos[1]); score = val - 0.00015*dist
        for t in taken: score[t] -= 5.0
        z = np.exp((score - score.max())*6.0); z /= z.sum(); k = self.rng.choice(z.size, p=z.ravel()); return np.unravel_index(k, z.shape)
class SimNetwork:
    """Message bus with latency, loss, node failure and partitions (for tests)."""
    def __init__(self, rng, latency=0.03, drop=0.02): self.rng, self.lat, self.drop = rng, latency, drop; self.q = []; self.down = set(); self.cut = set()
    def send(self, frm, to, msg, now):
        if frm in self.down or to in self.down or (frm, to) in self.cut or self.rng.random() < self.drop: return
        self.q.append((now + self.lat*(0.5 + self.rng.random()), to, frm, msg))
    def deliver(self, now):
        due = [m for m in self.q if m[0] <= now]; self.q = [m for m in self.q if m[0] > now]; return sorted(due, key=lambda m: m[0])
class RaftNode:
    """Leader election with terms, randomised election timeout and heartbeats that also replicate a small state dict (role map, task list) with majority acknowledgement."""
    def __init__(self, nid, ids, net, rng, timeout=(0.45, 0.9), hb=0.12):
        self.id, self.ids, self.net, self.rng, self.to, self.hb = nid, ids, net, rng, timeout, hb; self.state = "follower"; self.term = 0; self.voted = None; self.leader = None; self.votes = set()
        self.deadline = rng.uniform(*timeout); self.last_hb = -1.0; self.data = {}; self.version = 0; self.commit = 0; self.acks = {}
    def _reset(self, now): self.deadline = now + self.rng.uniform(*self.to)
    def _bcast(self, now, msg):
        for p in self.ids:
            if p != self.id: self.net.send(self.id, p, msg, now)
    def propose(self, key, value):
        if self.state == "leader": self.data[key] = value; self.version += 1; self.acks[self.version] = {self.id}; return True
        return False
    def tick(self, now):
        if self.id in self.net.down: return
        if self.state == "leader":
            if now - self.last_hb >= self.hb: self.last_hb = now; self._bcast(now, dict(t="AE", term=self.term, ver=self.version, data=dict(self.data), commit=self.commit))
        elif now >= self.deadline:
            self.state = "candidate"; self.term += 1; self.voted = self.id; self.votes = {self.id}; self._reset(now); self._bcast(now, dict(t="RV", term=self.term, ver=self.version))
    def handle(self, now, frm, m):
        if self.id in self.net.down: return
        if m["term"] > self.term: self.term = m["term"]; self.state = "follower"; self.voted = None
        if m["t"] == "RV":
            grant = m["term"] >= self.term and self.voted in (None, frm) and m["ver"] >= self.version
            if grant: self.voted = frm; self._reset(now)
            self.net.send(self.id, frm, dict(t="RVR", term=self.term, ok=grant), now)
        elif m["t"] == "RVR" and self.state == "candidate" and m["ok"] and m["term"] == self.term:
            self.votes.add(frm)
            if len(self.votes) > len(self.ids)//2: self.state = "leader"; self.leader = self.id; self.last_hb = -1.0; self.acks = {}
        elif m["t"] == "AE" and m["term"] >= self.term:
            self.state = "follower"; self.leader = frm; self._reset(now); self.term = m["term"]
            if m["ver"] >= self.version: self.version = m["ver"]; self.data = dict(m["data"]); self.commit = max(self.commit, m["commit"])
            self.net.send(self.id, frm, dict(t="AER", term=self.term, ver=self.version), now)
        elif m["t"] == "AER" and self.state == "leader":
            s = self.acks.setdefault(m["ver"], {self.id}); s.add(frm)
            if len(s) > len(self.ids)//2: self.commit = max(self.commit, m["ver"])
def run_raft(nodes, net, now, dt=0.02):
    for m in net.deliver(now): nodes[m[1]].handle(now, m[2], m[3])
    for n in nodes.values(): n.tick(now)
