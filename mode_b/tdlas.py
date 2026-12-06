"""TDLAS methane simulation: Gaussian plume (Briggs rural, class C/D, ground reflection) with wind meander, laser path integral (ppm.m) from a cross-track scanning drone laser
against the ground, noise, interferent/false-alarm spikes, and a persistence detector that triggers camera inspection."""
import numpy as np
RHO_CH4 = 0.656; BACKGROUND_PPM = 1.9                                           # kg/m3 at 25 C, 1 atm; ambient methane
class Leak:
    def __init__(self, xy, rate_kg_s=0.02, t_start=0.0, height=1.0): self.xy = np.array(xy, float); self.q = rate_kg_s; self.t0 = t_start; self.H = height
    def ppm(self, p, z, wind_speed, wind_dir_to_rad):
        """Concentration (ppm above background) at ground-relative positions p (N,2) and heights z (N,) for wind blowing TOWARD wind_dir_to_rad (math angle, east=0)."""
        w = np.array([np.cos(wind_dir_to_rad), np.sin(wind_dir_to_rad)]); d = p - self.xy; xd = d@w; yd = d[:, 0]*w[1] - d[:, 1]*w[0]; ok = xd > 1.0; xd = np.where(ok, xd, 1.0)
        sy = 0.11*xd/np.sqrt(1 + 1e-4*xd); sz = 0.08*xd/np.sqrt(1 + 2e-4*xd); u = max(wind_speed, 0.8)
        C = self.q/(2*np.pi*u*sy*sz)*np.exp(-yd**2/(2*sy**2))*(np.exp(-(z - self.H)**2/(2*sz**2)) + np.exp(-(z + self.H)**2/(2*sz**2)))
        return np.where(ok, C/(RHO_CH4*1e-6), 0.0)
class TdlasLaser:
    """Scans cross-track +-swath/2 at scan_hz; returns the path-integrated EXCESS (ppm.m) over background for n samples. Noise sigma 3 ppm.m (sensitivity class of 5 ppm.m instruments)."""
    def __init__(self, swath=50.0, scan_hz=2.0, rate_hz=200.0, noise=3.0, thr=30.0, spike_rate_per_h=0.3, interferent_rate_per_h=0.4, seed=0):
        self.swath, self.scan_hz, self.rate, self.noise, self.thr, self.rng = swath, scan_hz, rate_hz, noise, thr, np.random.default_rng(seed); self.sp, self.ip = spike_rate_per_h, interferent_rate_per_h; self.spike_left = 0; self.spike_at = 0; self.inter_left = 0; self.inter_amp = 0.0
    def sample(self, t, drone_xy, agl, tangent, leaks, wind_speed, wind_dir_to, n=200, active_leaks=True):
        k = np.arange(n); tt = t + k/self.rate; cross = 0.5*self.swath*np.sin(2*np.pi*self.scan_hz*tt); nrm = np.array([-tangent[1], tangent[0]]); tgt = drone_xy[None, :] + cross[:, None]*nrm[None, :]; L = np.sqrt(agl**2 + cross**2)
        m = 12; f = (np.arange(m) + 0.5)/m; ppm = np.zeros(n)
        if active_leaks:
            for lk in leaks:
                if t < lk.t0: continue
                for j in range(m):                                                                   # integrate along the slant path (drone -> ground point)
                    pj = drone_xy[None, :] + (tgt - drone_xy[None, :])*f[j]; zj = agl*(1 - f[j])*np.ones(n); ppm += lk.ppm(pj, zj, wind_speed, wind_dir_to)*(L/m)
        x = ppm + self.rng.normal(0, self.noise, n); step_s = n/self.rate
        if self.spike_left == 0 and self.rng.random() < self.sp/3600.0*step_s: self.spike_left = int(self.rng.integers(1, 5)); self.spike_at = int(self.rng.integers(0, n - 5))     # dropout/glint spike, 1-4 samples
        if self.spike_left > 0: x[self.spike_at:self.spike_at + self.spike_left] += 60.0; self.spike_left = 0
        if self.inter_left <= 0 and self.rng.random() < self.ip/3600.0*step_s: self.inter_left = int(self.rng.integers(5, 20)*self.rate); self.inter_amp = self.rng.uniform(40, 120)   # persistent interferent
        if self.inter_left > 0: c = min(self.inter_left, n); x[:c] += self.inter_amp; self.inter_left -= c
        return x
class Detector:
    """Window detector: a 0.25 s window fires when >= 3 samples exceed the threshold; the detector triggers when two fired windows, at least 0.25 s apart, fall inside 10 s.
    A 1-4 sample spike fires only one window (rejected); a plume crossing or an interferent fires several (accepted); the camera step then separates leak from interferent."""
    def __init__(self, thr=30.0, rate=200, win_s=0.25): self.thr, self.rate, self.win = thr, rate, win_s; self.fires = []
    def update(self, t, x):
        w = int(self.win*self.rate)
        for i in range(0, len(x) - w + 1, w):
            if int((x[i:i + w] > self.thr).sum()) >= 3: self.fires.append(t + i/self.rate)
        self.fires = [f for f in self.fires if t - f <= 10.0]; return len(self.fires) >= 2 and (self.fires[-1] - self.fires[0]) >= self.win
