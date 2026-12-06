"""Minimal hash-linked DAG ledger for swarm data integrity (IOTA-style tangle idea, not the IOTA protocol itself).
Each drone keeps a local DAG of detection reports. Records reference up to 2 current tips, are SHA-256 hashed, and are
accepted by a peer only if the hash verifies and all parents are present. Partitions merge by exchanging missing records."""
import hashlib
class DAGLedger:
    def __init__(self, node): self.node = node; self.recs = {}; self.tips = set(); self.arrival = {}
    @staticmethod
    def hid(origin, ts, payload, parents): return hashlib.sha256(f"{origin}|{ts}|{payload}|{','.join(parents)}".encode()).hexdigest()[:16]
    def add(self, ts, payload):
        parents = tuple(sorted(self.tips))[:2]; rid = self.hid(self.node, ts, payload, parents)
        self.recs[rid] = (rid, parents, payload, self.node, ts); self.tips -= set(parents); self.tips.add(rid); return rid
    @classmethod
    def verify(cls, rec): rid, parents, payload, origin, ts = rec; return rid == cls.hid(origin, ts, payload, parents)
    def merge(self, records, now=None):
        """Accept verified records whose parents are known. Returns (accepted, rejected_bad_hash, orphans)."""
        pending = sorted((r for r in records if r[0] not in self.recs), key=lambda r: r[4]); acc = rej = 0; progress = True
        while pending and progress:
            progress = False; rest = []
            for r in pending:
                if not self.verify(r): rej += 1; continue
                if all(p in self.recs for p in r[1]):
                    self.recs[r[0]] = r; self.tips -= set(r[1]); self.tips.add(r[0]); self.arrival[r[0]] = now; acc += 1; progress = True
                else: rest.append(r)
            pending = rest
        return acc, rej, len(pending)
if __name__ == "__main__":      # self-test
    a, b, gw = DAGLedger("A"), DAGLedger("B"), DAGLedger("GW")
    for t in range(5): a.add(t, f"ship{t}")
    for t in range(3): b.add(t, f"dark{t}")
    assert gw.merge(a.recs.values())[0] == 5 and gw.merge(b.recs.values())[0] == 3        # partitions merge at gateway
    forged = list(a.recs.values())[0]; forged = (forged[0], forged[1], "TAMPERED", forged[3], forged[4])
    x = DAGLedger("X"); acc, rej, orph = x.merge([forged]); assert (acc, rej) == (0, 1)       # tampered record rejected
    c = DAGLedger("C"); late = list(a.recs.values())[3]; assert c.merge([late])[2] == 1       # orphan waits for parents
    print("DAG self-test passed: merge, tamper-rejection, orphan handling")
