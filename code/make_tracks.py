import numpy as np, sys
from swarm_cov3 import *
ac=airframe(12,18,14)
for tag,seed,stress in (("stress",600,True),("base",602,False)):
    r=run_year(ac,seed,stress,anchors_n=5,anchor_batt_x=1.0,gmax=8.0,coast_mode="pin",keep_pos=True)
    np.savez_compressed(f"tracks_{tag}.npz",pos=r["_pos"],alive=r["_alive"]); print(tag,round(r["aloft"],3),round(r["shore_link"],3),flush=True)
