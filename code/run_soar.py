import pickle, sys
from aircraft import *; from soaring_opt import *
name=sys.argv[1]; loit=sys.argv[2]=="1"
ac = Aircraft(name="A30") if name=="A30" else Aircraft(name="A50",mass=50,span=8,AR=22,batt_kg=12)
r=sweep(ac,[8,10,12,14,16,18,20],loit,N=60)
pickle.dump(r,open(f"soar_{name}_{int(loit)}.pkl","wb"))
