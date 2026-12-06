"""Dynamic-soaring optimal control (direct collocation, CasADi/IPOPT).
Point-mass 3-DOF with wind shear (Zhao 2004 form). Minimises mean electrical
propulsion power over a periodic cycle."""
import casadi as ca, numpy as np, json, sys
from aircraft import Aircraft, G, RHO

def solve_cycle(ac, Wref, N=70, loiter=False, guess=None, hmin_clear=2.0, invL=0.0,
                nmax=3.0, Vmin=13.0, Tmax_N=45.0, verbose=False):
    z0, href = 2e-4, 10.0
    lnr = np.log((href + z0) / z0)
    den = lnr + 5.0 * invL * href   # Monin-Obukhov stable correction, 1/L = invL (1/m)
    m, S, k, CD0, CLmax = ac.mass, ac.S, ac.k, ac.CD0, ac.CLmax
    opti = ca.Opti()
    X = opti.variable(6, N + 1)     # x y h V gamma psi
    U = opti.variable(3, N + 1)     # CL phi Thrust
    T = opti.variable()
    x, y, h, V, g, psi = [X[i, :] for i in range(6)]
    CL, phi, Th = U[0, :], U[1, :], U[2, :]

    def f(Xk, Uk):
        hh, Vv, gg, pp = Xk[2], Xk[3], Xk[4], Xk[5]
        cl, ph, th = Uk[0], Uk[1], Uk[2]
        q = 0.5 * RHO * Vv**2 * S
        L = q * cl; D = q * (CD0 + k * cl**2)
        Wx = Wref * (ca.log((hh + z0) / z0) + 5.0 * invL * hh) / den
        dW = Wref * (1.0 / (hh + z0) + 5.0 * invL) / den
        hd = Vv * ca.sin(gg); Wd = dW * hd
        return ca.vertcat(
            Vv * ca.cos(gg) * ca.cos(pp) + Wx,
            Vv * ca.cos(gg) * ca.sin(pp),
            hd,
            (th - D) / m - G * ca.sin(gg) - Wd * ca.cos(gg) * ca.cos(pp),
            (L * ca.cos(ph) - m * G * ca.cos(gg)) / (m * Vv) + Wd * ca.sin(gg) * ca.cos(pp) / Vv,
            L * ca.sin(ph) / (m * Vv * ca.cos(gg)) - Wd * ca.sin(pp) / (Vv * ca.cos(gg)))

    dt = T / N
    for i in range(N):
        opti.subject_to(X[:, i + 1] - X[:, i] ==
                        0.5 * dt * (f(X[:, i], U[:, i]) + f(X[:, i + 1], U[:, i + 1])))
    # periodicity (heading advances 2*pi: one full loop)
    opti.subject_to(h[0] == h[N]); opti.subject_to(V[0] == V[N])
    opti.subject_to(g[0] == g[N]); opti.subject_to(psi[N] == psi[0] + 2 * np.pi)
    opti.subject_to(x[0] == 0); opti.subject_to(y[0] == 0)
    if loiter:
        opti.subject_to(x[N] == 0); opti.subject_to(y[N] == 0)
    # path constraints
    opti.subject_to(opti.bounded(0, CL, CLmax))
    opti.subject_to(opti.bounded(-1.3, phi, 1.3))
    opti.subject_to(opti.bounded(0, Th, Tmax_N))
    opti.subject_to(V >= Vmin); opti.subject_to(V <= 45)
    opti.subject_to(opti.bounded(-0.6, g, 0.6))
    opti.subject_to(h - 0.5 * ac.span * ca.sin(ca.fabs(phi) + 1e-6) >= hmin_clear)
    opti.subject_to(h <= 60)
    q = 0.5 * RHO * V**2 * S
    opti.subject_to(q * CL / (m * G) <= nmax)
    opti.subject_to(opti.bounded(8, T, 80))
    # objective: mean electrical propulsion power + tiny control-rate regulariser
    P = Th * V / ac.eta_prop
    Jp = ca.sum2(0.5 * (P[:-1] + P[1:])) / N
    reg = 1e-4 * (ca.sumsqr(ca.diff(CL, 1, 1)) + ca.sumsqr(ca.diff(phi, 1, 1)) + 1e-2 * ca.sumsqr(ca.diff(Th, 1, 1)))
    opti.minimize(Jp + reg)
    tau = np.linspace(0, 1, N + 1)
    if guess is None:
        ps = 2 * np.pi * tau
        X0 = np.vstack([20 * tau, 20 * np.sin(ps) * 0.5, 14 + 9 * np.sin(ps - 0.6 * np.pi),
                        22 + 0 * tau, 0.1 * np.cos(ps), ps])
        U0 = np.vstack([0.5 + 0 * tau, 0.9 * np.sin(ps + 0.5), 5 + 0 * tau])
        T0 = 26.0
    else:
        X0, U0, T0 = guess
    opti.set_initial(X, X0); opti.set_initial(U, U0); opti.set_initial(T, T0)
    opts = {"ipopt.print_level": 5 if verbose else 0, "print_time": 0,
            "ipopt.max_iter": 1500, "ipopt.tol": 1e-6, "ipopt.acceptable_tol": 1e-4,
            "ipopt.mu_strategy": "adaptive"}
    opti.solver("ipopt", opts)
    try:
        sol = opti.solve()
        ok = True
    except RuntimeError:
        sol = opti.debug
        ok = opti.stats().get("return_status", "") in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
    st = opti.stats()["return_status"]
    Xs, Us, Ts = sol.value(X), sol.value(U), float(sol.value(T))
    Pm = float(sol.value(Jp))
    return dict(ok=ok, status=st, Pmean_W=Pm, T=Ts, X=Xs, U=Us,
                dx=float(Xs[0, -1]), dy=float(Xs[1, -1]),
                Vmean=float(np.mean(Xs[3])), hmin=float(Xs[2].min()), hmax=float(Xs[2].max()))

def sweep(ac, winds, loiter, N=70):
    out, guess = {}, None
    for W in sorted(winds, reverse=True):
        r = solve_cycle(ac, W, N=N, loiter=loiter, guess=guess)
        print(f"  {ac.name} loiter={loiter} W10={W:4.1f}  {r['status']:28s} Pprop={r['Pmean_W']:7.1f} W  "
              f"T={r['T']:5.1f}s  h=[{r['hmin']:.1f},{r['hmax']:.1f}] dx={r['dx']:.0f}", flush=True)
        if r["ok"]:
            guess = (r["X"], r["U"], r["T"])
        out[W] = r
    return out
