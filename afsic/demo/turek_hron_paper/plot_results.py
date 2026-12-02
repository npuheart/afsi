from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
fig,axs=plt.subplots(3,1,figsize=(8,8),layout='constrained',sharex=True);summary={}
for folder in sorted(a.root.iterdir()):
 if not folder.is_dir() or not (folder/'metrics.csv').exists():continue
 d=np.atleast_1d(np.genfromtxt(folder/'metrics.csv',delimiter=',',names=True));order=np.argsort(d['step']);d=d[order];_,idx=np.unique(d['step'],return_index=True);d=d[idx]
 for ax,y in zip(axs,['tip_dy_cm','tail_area_change_pct','MFAC_segment_max']):ax.plot(d['time'],d[y],label=folder.name)
 summary[folder.name]=dict(last_time_s=float(d['time'][-1]),peak_abs_tip_dy_cm=float(np.max(np.abs(d['tip_dy_cm']))),J_min=float(np.min(d['J_min'])),tail_area_change_final_pct=float(d['tail_area_change_pct'][-1]),cylinder_drift_max_cm=float(np.max(d['cylinder_drift_max_cm'])),status='failed_screen' if (folder/'failure.json').exists() else 'interval_complete_or_running',convergence_verified=False)
# Late-time amplitudes/frequency are reported only after the requested interval completes.
from scipy.signal import find_peaks
for name,q in summary.items():
 folder=a.root/name
 if not (folder/'status.json').exists() or not json.loads((folder/'status.json').read_text()).get('complete'):continue
 d=np.atleast_1d(np.genfromtxt(folder/'metrics.csv',delimiter=',',names=True))
 mask=(d['time']>=6.5)&(d['time']<=10.)
 t=d['time'][mask];y=d['tip_dy_cm'][mask]
 if len(t)<5:continue
 q.update(late_window_s=[6.5,10.],late_tip_dy_min_cm=float(y.min()),late_tip_dy_max_cm=float(y.max()),late_half_range_cm=float((y.max()-y.min())/2),late_mean_cm=float(y.mean()))
 peaks,_=find_peaks(y,prominence=max(1e-8,.1*np.ptp(y)))
 if len(peaks)>=5:q['late_peak_frequency_hz']=float(1/np.median(np.diff(t[peaks])))
 else:q['late_peak_frequency_hz']=None
for ax,label in zip(axs,['Point A vertical displacement (cm)','Tail area change (%)','Maximum marker gap / fluid node spacing']):ax.set_ylabel(label);ax.grid(alpha=.2)
if summary:axs[0].legend(fontsize=7)
axs[-1].set_xlabel('Time (s)');fig.savefig(a.root/'refinement_history.png',dpi=200);plt.close(fig)
(a.root/'summary.json').write_text(json.dumps(summary,indent=2))
# Tensor-product Q2 coordinates allow direct structured finite differences for a review vorticity plot.
for folder in sorted(a.root.iterdir()):
 files=sorted(folder.glob('snapshot_*.npz')) if folder.is_dir() else []
 if not files:continue
 cp=np.load(files[-1]);xy=np.round(cp['fluid_points'],12);uv=cp['velocity'];x=np.unique(xy[:,0]);y=np.unique(xy[:,1]);order=np.lexsort((xy[:,0],xy[:,1]))
 if len(x)*len(y)!=len(xy):continue
 u=uv[order,0].reshape(len(y),len(x));v=uv[order,1].reshape(len(y),len(x));omega=np.gradient(v,x,axis=1)-np.gradient(u,y,axis=0)
 q=cp['current'];ref=cp['reference'];disp=np.linalg.norm(q-ref[:,:2],axis=1)
 fig,ax=plt.subplots(figsize=(10,3.2),layout='constrained');lim=max(1.,float(np.quantile(np.abs(omega),.99)))
 im=ax.pcolormesh(x/100,y/100,omega,cmap='RdBu_r',vmin=-lim,vmax=lim,shading='auto',rasterized=True)
 ax.scatter(q[:,0]/100,q[:,1]/100,c=disp,s=.7,cmap='Greys',vmin=0,vmax=max(1.,float(disp.max())))
 ax.set(xlim=(.1,1.2),ylim=(.02,.39),xlabel='x (m)',ylabel='y (m)',title=f'{folder.name}, t={float(cp["time"]):g} s (preview)');ax.set_aspect('equal');fig.colorbar(im,ax=ax,label='Vorticity (1/s)')
 fig.savefig(folder/'vorticity_preview.png',dpi=200);plt.close(fig)
