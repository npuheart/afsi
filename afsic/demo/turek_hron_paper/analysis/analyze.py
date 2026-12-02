"""Recompute all reported/plot data; results.csv is the numerical source of truth.
Required inputs are validated strictly. Missing/corrupt files fail with audit.json.
"""
from pathlib import Path
import csv,json,re,hashlib,traceback
from datetime import datetime,timezone
import sys,importlib.metadata
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
ROOT=Path(__file__).resolve().parent; REPO=ROOT.parents[1]; DATA=ROOT/'data'
FIG=REPO/'figures/turek';FIG.mkdir(parents=True,exist_ok=True)
CFG=json.loads((ROOT/'analysis_config.json').read_text());cases=CFG['cases'];audit={'inputs':{},'issues':[],'created_utc':datetime.now(timezone.utc).isoformat()}
audit['environment']={'python':sys.version,**{k:importlib.metadata.version(k) for k in ['numpy','scipy','matplotlib']}}
rows=[];history={};fields={};polygons={};meta={};metrics={}
def issue(kind,message):audit['issues'].append(dict(kind=kind,message=message))
def required(p):
 if not p.is_file():raise FileNotFoundError(f'Required input missing: {p}')
 if p.stat().st_size==0:raise ValueError(f'Required input empty: {p}')
 audit['inputs'][str(p.relative_to(REPO))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def number(case,key,value,unit='',scope='all',kind='summary'):
 if not np.isfinite(value):raise ValueError(f'Nonfinite computed result: {case}/{key}')
 rows.append(dict(record_type=kind,case=case,metric=key,value=float(value),unit=unit,scope=scope));metrics[(case,key)]=float(value);return float(value)
def scalar(case,key):return metrics[(case,key)]
def extrema(case,name,x,unit,scope='all'):
 for suffix,f in [('min',np.min),('max',np.max),('mean',np.mean)]:number(case,name+'_'+suffix,f(x),unit,scope)
def analyze():
 for key,val in CFG.items():
  if isinstance(val,(int,float)):number('analysis',key,val,kind='parameter')
 for key,val in zip(['window_start_s','window_end_s'],CFG['late_window_s']):number('analysis',key,val,'s',kind='parameter')
 geo=required(REPO/'docs/turek_code/turek.geo').read_text()
 for key in ['cx','cy','R','flag_L','flag_h']:
  match=re.search(r'^'+key+r'\s*=\s*([\d.eE+-]+)',geo,re.M)
  if not match:raise ValueError(f'Missing geometry value {key}')
  number('geometry',key+'_m',float(match[1])/100,'m',kind='parameter')
 page=required(DATA/'demo402_page.txt').read_text()
 patterns={'old_nx':r'N\s*=\s*(\d+),\s*MFAC','old_MFAC':r'MFAC\s*=\s*([\d.]+),\s*κ','old_T_s':r'T\s*=\s*([\d.]+)\s*s\)','old_frequency_hz':r'identical flapping frequency\s*\(≈\s*([\d.]+)\s*Hz','old_chorin_peak_cm':r'([\d.]+)\s*cm for Chorin vs','old_ipcs_peak_cm':r'Chorin vs\s*([\d.]+)\s*cm for IPCS'}
 for key,pattern in patterns.items():
  m=re.search(pattern,page)
  if not m:raise ValueError(f'Cannot parse webpage aggregate {key}; inspect archived page')
  number('web_demo402',key,float(m[1]),kind='reference',scope='webpage aggregate; raw old histories not supplied')
 issue('limitation','Historical webpage aggregates have no raw histories in this input set; their frequency/window/probe definition cannot be reprocessed consistently with the new runs. Different resolution, observation window, tether scaling, outlet and grad-div settings prevent a matched error comparison.')
 pending=json.loads(required(DATA/'grid1008'/'status.json').read_text())
 pending_cfg=json.loads(required(DATA/'grid1008'/'config.json').read_text())
 number('grid1008','time_at_download_s',pending['time'],'s',kind='parameter')
 number('grid1008','target_time_s',pending_cfg['T'],'s',kind='parameter')
 a,b=CFG['late_window_s']
 for case in cases:
  config=json.loads(required(DATA/case/'config.json').read_text());c=config['config'];status=json.loads(required(DATA/case/'status.json').read_text());mesh=json.loads(required(DATA/'meshes'/case/'manifest.json').read_text())
  if not status.get('complete'):raise ValueError(f'{case} is not a completed run')
  if not np.isclose(status['time'],config['T']):raise ValueError(f'{case}: status end time differs from target')
  p=required(DATA/case/'metrics.csv');raw=np.genfromtxt(p,delimiter=',',names=True)
  expected=['step','time','tip_dx_cm','tip_dy_cm','tail_area_change_pct','J_min','J_max','cylinder_drift_max_cm','MFAC_segment_max','elapsed_segment_s','ksp1','ksp2','ksp3']
  if raw.ndim!=1 or not set(expected)<=set(raw.dtype.names or []):raise ValueError(f'Invalid metrics columns/shape: {p}')
  if any(not np.isfinite(raw[k]).all() for k in raw.dtype.names):raise ValueError(f'Nonfinite/corrupt metrics: {p}')
  if not np.all(np.diff(raw['step'])>0):raise ValueError(f'Duplicate or nonmonotone steps: {p}; no silent deduplication')
  expected_steps=np.unique(np.r_[1,np.arange(config['diagnostic_every'],c['num_steps']+1,config['diagnostic_every']),c['num_steps']])
  if not np.array_equal(raw['step'],expected_steps):raise ValueError(f'Missing or unexpected diagnostic rows: {p}')
  if not np.allclose(raw['time'],raw['step']*c['dt'],atol=1e-10,rtol=0):raise ValueError(f'Invalid step/time relation: {p}')
  if int(raw['step'][-1])!=status['step'] or not np.isclose(raw['time'][-1],b):raise ValueError(f'Missing final metrics row: {p}')
  if any((raw[k]<=0).any() for k in ['ksp1','ksp2','ksp3']):issue('solver',f'{case}: nonpositive KSP reasons present')
  meta[case]=(config,mesh);history[case]=raw
  for key,val in dict(nx=c['Nx'],ny=c['Ny'],dt_s=c['dt'],T_s=config['T'],gamma=config['gamma'],gamma_mu_ratio=config['gamma']/c['mu'],kappa_hat=config['kappa_hat'],dx_mm=c['Lx']/c['Nx']*10,solid_target_mm=mesh['hmax_cm']*10,solid_cells=mesh['cells'],solid_P2_nodes=mesh['P2_nodes'],fluid_Q2_nodes=(2*c['Nx']+1)*(2*c['Ny']+1),rho_kg_m3=c['rho']*1000,mu_Pa_s=c['mu']/10,mu_s_MPa=c['mu_s']/1e7,lambda_s_MPa=c['lambda_s']/1e7,L_m=c['Lx']/100,H_m=c['Ly']/100,U_m_s=c['Um']/100,beta_unused_config=c['beta'],beta_actual_code=config['kappa_hat']*c['rho']*(c['Lx']/c['Nx'])/c['dt']**2,beam_cells_across=scalar('geometry','flag_h_m')/(c['Lx']/c['Nx']/100)).items():number(case,key,val,kind='parameter')
  for k in ['ball_area_cm2','tail_area_cm2']:number(case,k,mesh[k],'cm^2',kind='parameter')
  for q in raw:
   r={k:float(q[k]) for k in raw.dtype.names};r.update(record_type='history',case=case,time_s=float(q['time']),tip_dx_mm=float(q['tip_dx_cm']*10),tip_dy_mm=float(q['tip_dy_cm']*10),cylinder_drift_max_mm=float(q['cylinder_drift_max_cm']*10));rows.append(r)
  number(case,'output_rows',len(raw));number(case,'first_time_s',raw['time'][0],'s');number(case,'J_min_all',raw['J_min'].min());number(case,'J_max_all',raw['J_max'].max());number(case,'J_min_time_s',raw['time'][np.argmin(raw['J_min'])],'s')
  number(case,'area_final_pct',raw['tail_area_change_pct'][-1],'%');number(case,'area_max_abs_all_pct',np.abs(raw['tail_area_change_pct']).max(),'%')
  number(case,'cylinder_drift_max_all_mm',raw['cylinder_drift_max_cm'].max()*10,'mm');number(case,'cylinder_drift_final_mm',raw['cylinder_drift_max_cm'][-1]*10,'mm')
  number(case,'MFAC_max_all',raw['MFAC_segment_max'].max());number(case,'power_residual_max',raw['power_residual'].max())
  # elapsed_segment_s resets after restarts; sum segment endpoints, not row values.
  elapsed=raw['elapsed_segment_s'];ends=np.r_[np.where(np.diff(elapsed)<0)[0],len(elapsed)-1]
  number(case,'logged_segment_count',len(ends));number(case,'logged_solve_hours',elapsed[ends].sum()/3600,'h')
  cut=raw[(raw['time']>=a-1e-10)&(raw['time']<=b+1e-10)];t=cut['time'];y=cut['tip_dy_cm']*10;x=cut['tip_dx_cm']*10
  if len(t)<5 or not np.allclose(np.diff(t),np.median(np.diff(t)),rtol=1e-8,atol=1e-10):raise ValueError(f'{case}: missing/nonuniform late-time samples')
  extrema(case,'uy_late_mm',y,'mm','late');extrema(case,'ux_late_mm',x,'mm','late')
  number(case,'amplitude_half_range_mm',np.ptp(y)/2,'mm','late');number(case,'extrema_midpoint_mm',(y.max()+y.min())/2,'mm','late')
  number(case,'J_min_late',cut['J_min'].min(),scope='late');number(case,'J_max_late',cut['J_max'].max(),scope='late')
  number(case,'area_max_abs_late_pct',np.abs(cut['tail_area_change_pct']).max(),'%','late')
  prominence=number(case,'peak_prominence_mm',CFG['peak_prominence_fraction']*np.ptp(y),'mm','late')
  distance=int(number(case,'peak_distance_samples',max(1,round(CFG['minimum_peak_distance_s']/np.median(np.diff(t)))),scope='late'))
  peaks,_=find_peaks(y,prominence=prominence,distance=distance)
  if len(peaks)<5:raise ValueError(f'{case}: fewer than five late peaks; frequency not reliably identifiable')
  periods=np.diff(t[peaks]);number(case,'peak_count',len(peaks),scope='late');number(case,'period_mean_s',periods.mean(),'s','late');number(case,'period_std_s',periods.std(),'s','late');number(case,'frequency_hz',1/periods.mean(),'Hz','late');number(case,'period_CV',periods.std()/periods.mean(),scope='late')
  if scalar(case,'period_CV')>CFG['period_CV_warning_threshold']:issue('oscillation',f'{case}: peak-to-peak periods vary appreciably; report mean peak frequency, not a strictly periodic limit cycle')
  for i,k in enumerate(peaks):rows.append(dict(record_type='peak',case=case,time_s=float(t[k]),tip_dy_mm=float(y[k]),value=float(periods[i-1]) if i else '',unit='preceding period (s)'))
  half=number('analysis','window_mid_s',(a+b)/2,'s',kind='parameter');amps=[];freqs=[]
  for label,mask in [('early_half',t<=half),('late_half',t>half)]:
   amps.append(number(case,'amplitude_'+label+'_mm',np.ptp(y[mask])/2,'mm','late'))
   pt=t[peaks];pt=pt[pt<=half] if label=='early_half' else pt[pt>half]
   if len(pt)<3:raise ValueError(f'{case}: insufficient peaks for stationarity check')
   freqs.append(number(case,'frequency_'+label+'_hz',1/np.diff(pt).mean(),'Hz','late'))
  ar=number(case,'amplitude_halfwindow_relative_change',abs(amps[1]/amps[0]-1));fr=number(case,'frequency_halfwindow_relative_change',abs(freqs[1]/freqs[0]-1))
  if ar>CFG['amplitude_stationarity_warning_fraction'] or fr>CFG['frequency_stationarity_warning_fraction']:issue('stationarity',f'{case}: late-window halves differ beyond configured stationarity threshold; do not assert settled periodicity')
  snap=required(DATA/case/f"snapshot_{status['step']:08d}.npz")
  with np.load(snap,allow_pickle=False) as q:
   if not set(['time','reference','current','fluid_points','velocity'])<=set(q.files):raise ValueError(f'Missing snapshot arrays: {snap}')
   q={k:q[k].copy() for k in q.files}
  if any(not np.isfinite(v).all() for v in q.values()):raise ValueError(f'Nonfinite snapshot: {snap}')
  if not np.isclose(float(q['time']),CFG['field_time_s']):raise ValueError(f'Wrong snapshot time: {snap}')
  xy0=q['fluid_points'];xy=np.round(xy0,10)/100;uv=q['velocity']/100
  if xy.shape!=uv.shape or len(xy)!=(2*c['Nx']+1)*(2*c['Ny']+1):raise ValueError(f'Invalid owned fluid arrays: {snap}')
  number(case,'coordinate_rounding_max_cm',np.abs(xy*100-xy0).max(),'cm')
  xs=np.unique(xy[:,0]);ys=np.unique(xy[:,1]);ix=np.searchsorted(xs,xy[:,0]);iy=np.searchsorted(ys,xy[:,1]);keys=iy*len(xs)+ix
  if len(xs)*len(ys)!=len(xy) or len(np.unique(keys))!=len(xy):raise ValueError(f'Missing/duplicate structured fluid nodes: {snap}')
  order=np.argsort(keys);u=uv[order,0].reshape(len(ys),len(xs));v=uv[order,1].reshape(len(ys),len(xs));om=np.gradient(v,xs,axis=1,edge_order=2)-np.gradient(u,ys,axis=0,edge_order=2)
  fields[case]=(xs,ys,om)
  for k in order:
   rows.append(dict(record_type='field',case=case,time_s=float(q['time']),x_m=float(xy[k,0]),y_m=float(xy[k,1]),u_m_s=float(uv[k,0]),v_m_s=float(uv[k,1]),vorticity_s_inv=float(om[iy[k],ix[k]])))
  ref=q['reference'][:,:2];cur=q['current'];disp=np.linalg.norm(cur-ref,axis=1)*10
  if ref.shape!=cur.shape or len(ref)!=mesh['P2_nodes']:raise ValueError(f'Invalid solid snapshot arrays: {snap}')
  for j in range(len(cur)):rows.append(dict(record_type='solid_node',case=case,time_s=float(q['time']),x_m=float(cur[j,0]/100),y_m=float(cur[j,1]/100),ref_x_m=float(ref[j,0]/100),ref_y_m=float(ref[j,1]/100),displacement_mm=float(disp[j])))
  with np.load(required(DATA/'meshes'/case/'mesh_preview.npz'),allow_pickle=False) as m:pts=m['points'];tri=m['cells']
  if tri.ndim!=2 or tri.shape[1]!=3 or tri.min()<0 or tri.max()>=len(pts):raise ValueError(f'Invalid structural connectivity: {case}')
  p6=np.stack([pts[tri[:,0]],pts[tri[:,1]],pts[tri[:,2]],.5*(pts[tri[:,0]]+pts[tri[:,1]]),.5*(pts[tri[:,1]]+pts[tri[:,2]]),.5*(pts[tri[:,2]]+pts[tri[:,0]])],axis=1)
  dist,idx=cKDTree(ref).query(p6.reshape(-1,2));number(case,'solid_plot_mapping_error_cm',dist.max(),'cm')
  if dist.max()>1e-8:raise ValueError(f'Cannot map all P2 solid visualization points: {case}')
  pos=cur[idx].reshape(-1,6,2)/100;polygons[case]=np.concatenate([pos[:,ids,:] for ids in [[0,3,5],[3,1,4],[5,4,2],[3,4,5]]])
 for key in ['amplitude_half_range_mm','frequency_hz','area_max_abs_late_pct']:
  number('comparison',key+'_relative_difference_pct',100*(scalar(cases[0],key)-scalar(cases[1],key))/abs(scalar(cases[1],key)),'%','coarse relative to finer',kind='comparison')
 if scalar(cases[1],'J_min_all')<scalar(cases[0],'J_min_all'):issue('startup',f'The finer run has a lower all-time minimum J despite improved late-window J bounds; startup and late-time extrema must be distinguished.')
 for c in cases:
  number(c,'cylinder_drift_max_percent_diameter',scalar(c,'cylinder_drift_max_all_mm')/(2*scalar('geometry','R_m')*1000)*100,'%')
 issue('constraint','Cylinder drift is finite on both grids; the tethered elastic disk is not an exactly stationary rigid cylinder.')
 number('comparison','tether_beta_ratio_finer_coarse',scalar(cases[1],'beta_actual_code')/scalar(cases[0],'beta_actual_code'),kind='comparison')
 limit=np.quantile(np.concatenate([np.abs(fields[c][2]).ravel() for c in cases]),CFG['vorticity_color_quantile']);number('plot','vorticity_common_limit',limit,'s^-1',kind='parameter')
 number('plot','wake_xmin_m',scalar('geometry','cx_m')-2*scalar('geometry','R_m'),'m',kind='parameter');number('plot','wake_xmax_m',scalar('geometry','cx_m')+scalar('geometry','R_m')+scalar('geometry','flag_L_m')+12*scalar('geometry','R_m'),'m',kind='parameter')
 issue('comparison','Only two joint fluid/solid/time refinement levels are complete; tether beta doubles with refinement. Differences are sensitivity results, not a demonstrated asymptotic convergence rate.')
 issue('metadata','config.config.beta is an unused default; actual beta was reconstructed from kappa_hat*rho*(Lx/Nx)/dt^2, matching the executable runner.')
 issue('limitation','Vorticity uses second-order finite differences on Q2 velocity-node samples, not exact FE curl. Solid rendering uses four P2 subtriangles per reference triangle. Same-time wakes can have different oscillation phases.')
 issue('limitation','Surface-traction drag/lift histories were not computed by this runner; integrated IB force is not substituted for them.')
 # Source of truth: all raw diagnostic rows, derived physical fields and reported scalars.
 columns=['record_type','case','metric','scope','value','unit','time_s','x_m','y_m','u_m_s','v_m_s','vorticity_s_inv','ref_x_m','ref_y_m','displacement_mm','tip_dx_mm','tip_dy_mm','cylinder_drift_max_mm']+list(history[cases[0]].dtype.names)
 columns=list(dict.fromkeys(columns))
 with (ROOT/'results.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
 # Scalar lookup is reloaded from the saved CSV, not embedded in prose/tables.
 lookup={}
 with (ROOT/'results.csv').open() as f:
  for r in csv.DictReader(f):
   if r['record_type'] in ['summary','parameter','comparison','reference']:lookup[(r['case'],r['metric'])]=float(r['value'])
 def val(c,k):return lookup[(c,k)]
 macros={
 'TurekKappaHat':val(cases[0],'kappa_hat'),'TurekL':val(cases[0],'L_m'),'TurekH':val(cases[0],'H_m'),'TurekDiameter':2*val('geometry','R_m'),'TurekCx':val('geometry','cx_m'),'TurekCy':val('geometry','cy_m'),'TurekBeamL':val('geometry','flag_L_m'),'TurekBeamH':val('geometry','flag_h_m'),'TurekAx':val('geometry','cx_m')+val('geometry','R_m')+val('geometry','flag_L_m'),'TurekRho':val(cases[0],'rho_kg_m3'),'TurekMu':val(cases[0],'mu_Pa_s'),'TurekU':val(cases[0],'U_m_s'),'TurekMus':val(cases[0],'mu_s_MPa'),'TurekLambda':val(cases[0],'lambda_s_MPa'),'TurekGammaRatio':val(cases[0],'gamma_mu_ratio'),'TurekFinal':val(cases[0],'T_s'),'TurekWindowStart':val('analysis','window_start_s'),'TurekWindowEnd':val('analysis','window_end_s'),'TurekAmplitudeDifference':val('comparison','amplitude_half_range_mm_relative_difference_pct'),'TurekFrequencyDifference':val('comparison','frequency_hz_relative_difference_pct'),'TurekBetaRatio':val('comparison','tether_beta_ratio_finer_coarse'),'TurekOldN':val('web_demo402','old_nx'),'TurekOldT':val('web_demo402','old_T_s'),'TurekOldFrequency':val('web_demo402','old_frequency_hz'),'TurekOldChorinPeak':val('web_demo402','old_chorin_peak_cm'),'TurekOldIPCSpeak':val('web_demo402','old_ipcs_peak_cm')}
 # Additional reported derived quantities are also persisted as rows before rendering.
 extra=[]
 for k in ['TurekDiameter','TurekAx']:
  extra.append(dict(record_type='parameter',case='geometry',metric=k,value=macros[k],unit='m'))
 extra.append(dict(record_type='parameter',case='geometry',metric='Re',value=val(cases[0],'rho_kg_m3')*val(cases[0],'U_m_s')*macros['TurekDiameter']/val(cases[0],'mu_Pa_s')))
 macros['TurekRe']=extra[-1]['value']
 with (ROOT/'results.csv').open('a') as f:csv.DictWriter(f,fieldnames=columns).writerows(extra)
 text=['% Generated by docs/turek_results_20261019/analyze.py from results.csv; do not edit.']
 for prefix,c in zip(['Coarse','Fine'],cases):
  for label,key in [('PeriodCV','period_CV'),('AllJMin','J_min_all'),('AllJTime','J_min_time_s'),('Drift','cylinder_drift_max_all_mm'),('DriftPercent','cylinder_drift_max_percent_diameter')]:macros['Turek'+prefix+label]=val(c,key)
 for key,x in macros.items():text.append('\\newcommand{\\'+key+'}{'+(f'{x:.2f}' if key in ['TurekAmplitudeDifference','TurekFrequencyDifference'] else f'{x:g}')+'}')
 text+=['\\newcommand{\\TurekResolutionRows}{%']
 for c in cases:
  text.append(f"${int(val(c,'nx'))}\\times{int(val(c,'ny'))}$ & {int(val(c,'solid_cells')):,} & {int(val(c,'solid_P2_nodes')):,} & {val(c,'dx_mm'):.3f} & {val(c,'solid_target_mm'):.3f} & ${val(c,'dt_s'):.2g}$\\\\")
 text=[re.sub(r'([0-9.]+)e-0?(\d+)',r'\1\\times10^{-\2}',line) for line in text]
 text+=['}','\\newcommand{\\TurekResultRows}{%']
 for c in cases:
  text.append(f"${int(val(c,'nx'))}\\times{int(val(c,'ny'))}$ & {val(c,'uy_late_mm_min'):.2f} & {val(c,'uy_late_mm_max'):.2f} & {val(c,'amplitude_half_range_mm'):.2f} & {val(c,'frequency_hz'):.3f} & {val(c,'area_max_abs_late_pct'):.3f} & {val(c,'J_min_late'):.3f}--{val(c,'J_max_late'):.3f}\\\\")
 text+=['}','\\newcommand{\\TurekDriftRows}{%']
 for c in cases:text.append(f"${int(val(c,'nx'))}\\times{int(val(c,'ny'))}$ & {val(c,'cylinder_drift_max_all_mm'):.3f} & {val(c,'MFAC_max_all'):.3f} & ${val(c,'power_residual_max'):.2g}$\\\\")
 text+=['}'];text=[re.sub(r'([0-9.]+)e-0?(\d+)',r'\1\\times10^{-\2}',line) if 'e-' in line and not line.startswith('%') else line for line in text]
 (REPO/'benchmarks/turek-results-generated.tex').write_text('\n'.join(text)+'\n')
 # Plots use computed data already saved in results.csv; no fitted displacement curves.
 plt.rcParams.update({'font.family':'serif','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
 fig,axs=plt.subplots(2,2,figsize=(8,5.8),layout='constrained')
 for c,color in zip(cases,['#0072B2','#D55E00']):
  d=history[c];t=d['time'];label=f"{int(val(c,'nx'))} × {int(val(c,'ny'))}"
  for ax,y in [(axs[0,0],d['tip_dx_cm']*10),(axs[0,1],d['tip_dy_cm']*10),(axs[1,0],d['tip_dy_cm']*10),(axs[1,1],d['tail_area_change_pct'])]:ax.plot(t,y,lw=1.,color=color,label=label)
 for ax,label in zip(axs.ravel(),['(a) Horizontal tip displacement','(b) Vertical tip displacement','(c) Late-time vertical displacement','(d) Beam area change']):ax.set_title(label,fontsize=10);ax.set_xlabel('Time (s)');ax.grid(alpha=.22)
 axs[0,0].set_ylabel(r'$d_x(A)$ (mm)');axs[0,1].set_ylabel(r'$d_y(A)$ (mm)');axs[1,0].set_ylabel(r'$d_y(A)$ (mm)');axs[1,1].set_ylabel(r'$100(A_s/A_{s,0}-1)$ (%)')
 axs[1,0].set_xlim(a,b);axs[0,0].legend(fontsize=9)
 fig.savefig(FIG/'histories.pdf');fig.savefig(ROOT/'histories_preview.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(len(cases),1,figsize=(8,5.7),layout='constrained',sharex=True,sharey=True)
 for ax,c in zip(axs,cases):
  xs,ys,omega=fields[c];im=ax.pcolormesh(xs,ys,omega,cmap='RdBu_r',vmin=-val('plot','vorticity_common_limit'),vmax=val('plot','vorticity_common_limit'),shading='auto',rasterized=True)
  ax.add_collection(PolyCollection(polygons[c],facecolors='.45',edgecolors='none',linewidths=0,antialiased=False,rasterized=True))
  ax.set(xlim=(val('plot','wake_xmin_m'),val('plot','wake_xmax_m')),ylim=(0,val(c,'H_m')),ylabel='y (m)',title=f"{int(val(c,'nx'))} × {int(val(c,'ny'))}, t = {val(c,'T_s'):g} s")
  ax.set_aspect('equal')
 axs[-1].set_xlabel('x (m)');fig.colorbar(im,ax=axs,label=r'$\omega_z$ (s$^{-1}$)',shrink=.85)
 fig.savefig(FIG/'vorticity.pdf',dpi=350);fig.savefig(ROOT/'vorticity_preview.png',dpi=160);plt.close(fig)
 (ROOT/'summary.json').write_text(json.dumps({c:{k:v for (cc,k),v in lookup.items() if cc==c} for c in cases},indent=2))
 issue('status','The finer 1008-grid case and the two control continuations remain outside this completed two-case comparison.')
 audit['success']=True
try:analyze()
except Exception:
 audit['success']=False;issue('fatal',traceback.format_exc());raise
finally:
 (ROOT/'audit.json').write_text(json.dumps(audit,indent=2))
 (ROOT/'anomalies.md').write_text('# Audit and anomalies\n\n'+'\n\n'.join(f"- **{x['kind']}**: {x['message']}" for x in audit['issues'])+'\n')
