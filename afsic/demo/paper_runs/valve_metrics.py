"""Valve table (Section 4.5) from demo_340 CSVs: python valve_metrics.py results/valve_ipcs_direct{1,0}_g0_f45.csv"""
import sys, numpy as np
for f in sys.argv[1:]:
    rows=[l.strip().split(",") for l in open(f) if l.count(",")==10]
    a=np.array([[float(v) for v in r] for r in rows])
    t=a[:,0]; step=np.rint(t/6.25e-5).astype(int)
    fin=np.all(np.isfinite(a[:,1:]),axis=1)&(a[:,7]>0)
    lastfin=t[fin].max()
    for lo,hi in [(6500,48000),(100,3200),(0,10**9)]:
        m=(step>=lo)&(step<=hi)&fin
        if m.sum()==0: continue
        print(f.split("/")[-1], f"steps {lo}-{hi}", "max|u|=%.3f J=[%.3f,%.3f] max|area|=%.3f%% final area=%.3f%%"%(a[m,7].max(),a[m,8].min(),a[m,9].max(),np.abs(a[m,10]).max(),a[m,10][-1]), "last finite t=%.4f"%lastfin)
