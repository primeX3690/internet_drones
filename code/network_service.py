"""Mesh service layer on top of the swarm tracks: routing + throughput, leader election, delay-tolerant report relay,
maritime surveillance (vessel detection, border-line crossings, alert latency), DAG ledger demo.
Usage: python network_service.py stress|base [hours]"""
import numpy as np, json, sys, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from dag_ledger import DAGLedger
from swarm_cov import GATEWAY
H = 8760; n = 30
BUOY = np.array([35e3, 150e3]); R_DD, R_GW, R_BD, R_GB = 66.6e3, 63e3, 47e3, 39e3
RAD = {"R1 900 MHz / 1 MHz / 5 dBi omni (needs licence)": dict(f=900.0, bw=1e6, g=5.0, access=2e6),
       "R2 2.4 GHz / 5 MHz / 14 dBi patch (assumes pointing)": dict(f=2400.0, bw=5e6, g=14.0, access=5e6)}
X_BORDER = 280e3                                  # stylised sea-border line (replace with real EEZ boundary, see HOWTO)
BORDER_PTS = np.c_[np.full(31, X_BORDER), np.linspace(0, 300e3, 31)]
def rate(d, f, bw, g, tx=30.0, nf=6.0, margin=10.0):
    fspl = 32.44 + 20*np.log10(f) + 20*np.log10(np.maximum(d/1000.0, 0.1))
    snr = tx + 2*g - fspl - (-174 + 10*np.log10(bw) + nf) - margin
    return np.where(snr > 3, bw*np.clip(0.6*np.log2(1 + 10**(snr/10)), 0, 4.0), 0.0)

def graph(pos, alive, rng, pfail=0.005):
    P = np.vstack([GATEWAY[None, :], pos.astype(float), BUOY[None, :]]); m = n + 2
    dd = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2); al = np.concatenate([[True], alive, [True]])
    A = np.zeros((m, m), bool); dr = slice(1, n+1)
    A[dr, dr] = dd[dr, dr] <= R_DD; A[0, dr] = dd[0, dr] <= R_GW; A[dr, 0] = A[0, dr]
    A[n+1, dr] = dd[n+1, dr] <= R_BD; A[dr, n+1] = A[n+1, dr]; A[0, n+1] = A[n+1, 0] = dd[0, n+1] <= R_GB
    A &= al[:, None] & al[None, :]; np.fill_diagonal(A, False)
    fail = np.triu(rng.random((m, m)) < pfail, 1); fail = fail | fail.T; A &= ~fail
    return A, dd

def route(A, dd, cfg):
    """BFS tree from the gateway; per node: hops and bottleneck link rate along the path (adaptive routing = recomputed each hour)."""
    m = len(A); dist, pred = shortest_path(csr_matrix(A), method="D", unweighted=True, directed=False, indices=0, return_predecessors=True)
    C = rate(dd, cfg["f"], cfg["bw"], cfg["g"])*A; bott = np.zeros(m); bott[0] = np.inf
    for v in np.argsort(np.where(np.isfinite(dist), dist, 1e9)):
        if v == 0 or not np.isfinite(dist[v]): continue
        bott[v] = min(bott[pred[v]], C[pred[v], v])
    return dist, bott

def run(tag, hours=H, seed=1):
    d = np.load(f"tracks_{tag}.npz"); PH, AH = d["pos"], d["alive"]; rng = np.random.default_rng(seed)
    hours = min(hours, H); cfgs = list(RAD)
    svc = {c: dict(users=0, tiers=np.zeros(4), hops=[], tp=[], shore_up=0, served=0) for c in cfgs}
    ncomp = []; single = 0; prev_leader = -np.ones(n, int); leader_changes = 0
    reports = []                                     # dict per report: gen (hours), det_drone, vessel, delivered(h) or None
    pending = [set() for _ in range(n)]
    NV = 80; vr = np.random.default_rng(seed+5); dark = vr.random(NV) < 0.3
    vp = np.c_[vr.uniform(20e3, 340e3, NV), vr.uniform(0, 300e3, NV)]; vs = vr.uniform(3, 8, NV); vh = vr.uniform(0, 2*np.pi, NV)
    crossings = []; border_cov = []; detect_steps = {}             # vessel -> list of (step, report id)
    comp_hist = {}                                                  # hour -> (labels, gw_label) for DAG demo
    step = 0; t0 = time.time()
    for h in range(hours):
        pos, alive = PH[h], AH[h]; A, dd = graph(pos, alive, rng)
        ncl, lab = connected_components(csr_matrix(A), directed=False); gl = lab[0]; dlab = lab[1:n+1]
        comp_hist[h] = (dlab.copy(), gl, alive.copy())
        # --- partitions & leader election (per component, stable: keep previous leader if still present)
        comps = {}
        for i in np.where(alive)[0]: comps.setdefault(dlab[i], []).append(i)
        ncomp.append(len(comps)); single += (len(comps) == 1)
        for c, M in comps.items():
            cand = [prev_leader[i] for i in M if prev_leader[i] in M]
            ldr = max(set(cand), key=cand.count) if cand else min(M)
            for i in M:
                if prev_leader[i] != ldr and h > 0: leader_changes += 1
                prev_leader[i] = ldr
        prev_leader[~alive] = -1
        # --- routing + service for random user vessels
        U = np.c_[rng.uniform(20e3, 300e3, 20), rng.uniform(0, 300e3, 20)]
        for c in cfgs:
            dist, bott = route(A, dd, RAD[c]); hop = dist[1:n+1]; reach = np.isfinite(hop) & alive; s = svc[c]
            s["shore_up"] += reach.any()
            du = np.linalg.norm(U[:, None, :] - pos[None, :, :].astype(float), axis=2); du[:, ~reach] = 1e12
            j = du.argmin(1); ok = du[np.arange(20), j] <= 20e3; nconn = max(ok.sum(), 1)
            tp = bott[1:n+1][j]/np.maximum(hop[j], 1)                              # half-duplex single-channel path throughput
            cnt = np.bincount(j[ok], minlength=n)
            rate_u = np.where(ok, np.minimum(RAD[c]["access"]/np.maximum(cnt[j], 1), tp*3/nconn), 0.0)   # gateway has 3 radios
            s["users"] += 20; s["served"] += ok.sum()
            for k, th in enumerate((9.6e3, 64e3, 512e3, 2e6)): s["tiers"][k] += (rate_u >= th).sum()
            if ok.any(): s["hops"].extend(hop[j][ok].tolist()); s["tp"].extend(rate_u[ok].tolist())
        # --- vessels at 15-min steps, interpolated drone positions
        nxt = PH[min(h+1, H-1)]
        for q in range(4):
            dp = (pos + (nxt - pos)*(q/4.0)).astype(float)
            vh += vr.normal(0, 0.15, NV); old = vp[:, 0].copy()
            vp += np.c_[np.cos(vh), np.sin(vh)]*vs[:, None]*900.0
            refl = (vp[:, 0] < 20e3) | (vp[:, 0] > 340e3); vh = np.where(refl, np.pi - vh, vh); vp[:, 0] = np.clip(vp[:, 0], 20e3, 340e3); vp[:, 1] %= 300e3
            for v in np.where((old - X_BORDER)*(vp[:, 0] - X_BORDER) < 0)[0]: crossings.append((step, int(v), bool(dark[v])))
            if alive.any():
                D = np.linalg.norm(vp[:, None, :] - dp[None, :, :], axis=2); D[:, ~alive] = 1e12; k = D.argmin(1); dm = D[np.arange(NV), k]
                pdet = np.where(dark, np.where(dm <= 15e3, 0.8, np.clip(0.8*(25e3 - dm)/10e3, 0, 0.8)), np.where(dm <= 50e3, 0.95, 0.0))
                for v in np.where(vr.random(NV) < pdet)[0]:
                    rid = len(reports); reports.append(dict(gen=h + q/4.0, drone=int(k[v]), vessel=int(v), delivered=None, step=step)); pending[k[v]].add(rid)
                    detect_steps.setdefault(int(v), []).append((step, rid))
            step += 1
        # --- delay-tolerant relay: replicate inside each component, deliver when the component reaches the gateway
        for i in np.where(~alive)[0]: pending[i] = set()                                   # holder died: unreplicated reports are lost
        for c, M in comps.items():
            Us = set().union(*[pending[i] for i in M])
            if c == gl or (dlab[M[0]] == gl):
                for rid in Us:
                    r = reports[rid]
                    if r["delivered"] is None: r["delivered"] = max(h, r["gen"]) if r["gen"] < h else r["gen"] + 0.01
                Us = set()
            for i in M: pending[i] = set(Us)
        # --- border-line coverage
        if alive.any():
            Db = np.linalg.norm(BORDER_PTS[:, None, :] - pos[None, alive, :].astype(float), axis=2).min(1); border_cov.append(float((Db <= 25e3).mean()))
        else: border_cov.append(0.0)
        if h % 2000 == 0: print(tag, "hour", h, round(time.time()-t0), "s", flush=True)
    # ---------------- summaries
    out = dict(tag=tag, hours=hours)
    out["service"] = {}
    for c in cfgs:
        s = svc[c]; u = max(s["users"], 1)
        out["service"][c] = dict(shore_link_up=s["shore_up"]/hours, user_in_access_range=s["served"]/u,
                                 ge_9k6bps=s["tiers"][0]/u, ge_64kbps=s["tiers"][1]/u, ge_512kbps=s["tiers"][2]/u, ge_2Mbps=s["tiers"][3]/u,
                                 mean_hops_served=float(np.mean(s["hops"])) if s["hops"] else None,
                                 median_user_rate_kbps=float(np.median(s["tp"])/1e3) if s["tp"] else None)
    out["partitions"] = dict(mean_components=float(np.mean(ncomp)), max_components=int(max(ncomp)), single_component_hours=single/hours)
    out["leader_election"] = dict(changes_per_drone_per_day=leader_changes/n/(hours/24.0), hours_without_leader=0)
    dl = [r for r in reports if r["delivered"] is not None]; lat = np.array([r["delivered"] - r["gen"] for r in dl])
    out["relay"] = dict(reports=len(reports), delivered=len(dl)/max(len(reports), 1), lost_or_pending=1 - len(dl)/max(len(reports), 1),
                        median_latency_min=float(np.median(lat)*60) if len(lat) else None, p90_latency_h=float(np.percentile(lat, 90)) if len(lat) else None,
                        p99_latency_h=float(np.percentile(lat, 99)) if len(lat) else None, within_5min=float((lat <= 5/60).mean()) if len(lat) else None,
                        within_1h=float((lat <= 1).mean()) if len(lat) else None, within_6h=float((lat <= 6).mean()) if len(lat) else None)
    cr = {True: [0, 0, []], False: [0, 0, []]}                          # dark -> [events, observed, latencies]
    for (st, v, dk) in crossings:
        cr[dk][0] += 1; ds = [(s_, rid) for s_, rid in detect_steps.get(v, []) if abs(s_ - st) <= 4]
        if ds:
            cr[dk][1] += 1; rid = min(ds)[1]; r = reports[rid]
            if r["delivered"] is not None: cr[dk][2].append(r["delivered"] - r["gen"])
    def cs(k, nm): e, o, L = cr[k]; return dict(crossings=e, observed=o/max(e, 1), alert_delivered=len(L)/max(e, 1), alert_median_min=float(np.median(L)*60) if L else None,
                                              alert_within_1h=float(np.mean(np.array(L) <= 1)*o/max(e, 1)) if L else 0.0)
    out["border"] = dict(AIS_vessels=cs(False, "ais"), dark_vessels=cs(True, "dark"), line_coverage_mean=float(np.mean(border_cov)), line_coverage_p10=float(np.percentile(border_cov, 10)),
                         line_fully_covered_hours=float(np.mean(np.array(border_cov) >= 0.99)))
    # ---------------- DAG ledger demo on a 14-day window of the real component history
    w0 = min(4000, max(hours - 340, 0)); w1 = min(w0 + 336, hours); led = [DAGLedger(f"D{i}") for i in range(n)]; gw = DAGLedger("GW"); drng = np.random.default_rng(9)
    gen_total = 0; rej_total = 0; born = {}; forged_sent = 0
    for h in range(w0, w1):
        dlab, gl, alive = comp_hist[h]
        for i in np.where(alive)[0]:
            for _ in range(drng.poisson(0.5)): rid = led[i].add(h, f"det{h}_{i}"); born[rid] = h; gen_total += 1
        comps = {}
        for i in np.where(alive)[0]: comps.setdefault(dlab[i], []).append(i)
        for c, M in comps.items():
            allrecs = {}
            for i in M: allrecs.update(led[i].recs)
            if c == gl: allrecs.update(gw.recs)
            if h % 40 == 0 and M:                                            # inject a forged record now and then
                f = list(allrecs.values())[:1]
                if f: allrecs["FORGED%d" % h] = ("FORGED%d" % h, f[0][1], "TAMPERED", f[0][3], f[0][4]); forged_sent += 1
            recs = list(allrecs.values())
            for i in M: a_, r_, o_ = led[i].merge(recs, now=h); rej_total += r_
            if c == gl: a_, r_, o_ = gw.merge(recs, now=h)
    arr = [gw.arrival[r] - born[r] for r in born if r in gw.arrival and gw.arrival[r] is not None]
    out["dag_demo"] = dict(window_hours=w1-w0, records_created=gen_total, in_shore_ledger=len([r for r in born if r in gw.recs]), shore_fraction=len([r for r in born if r in gw.recs])/max(gen_total, 1),
                           median_delay_h_to_shore=float(np.median(arr)) if arr else None, p90_delay_h=float(np.percentile(arr, 90)) if arr else None,
                           forged_records_injected=forged_sent, forged_records_accepted_by_shore=len([r for r in gw.recs if str(r).startswith("FORGED")]), rejections_total=rej_total)
    out["_border_cov"] = border_cov[::24]
    json.dump(out, open(f"network_{tag}.json", "w"), indent=1, default=float); return out
if __name__ == "__main__":
    o = run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else H)
    print(json.dumps({k: v for k, v in o.items() if not k.startswith("_")}, indent=1, default=float)[:6000])
