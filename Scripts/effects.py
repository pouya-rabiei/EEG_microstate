from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t as student
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from matplotlib.colors import TwoSlopeNorm
import mne,joblib
from config import FIG as W, OUT as R
def result(i):return R/f'MICROSTATE_{i}_run/MICROSTATE_COMPARISON_5K'
D=result(1)
def read(name,folder=D):return pd.read_csv(folder/(name+'.csv'))
M=['GEV (proportion)','Mean Duration (ms)','Occurrence (per s)','Time Coverage (%)']
short=['GEV','Mean duration','Occurrence','Time coverage']
G=['eOP','nCBP','CBPCE','CBPOE']
names=['eOP','nCBP','CBPEC','CBPEO']
S=list('ABCDE')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.right':False,'axes.spines.top':False})
def save(fig,name):
 fig.savefig(W/(name+'.png'),dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.05)
 fig.savefig(W/(name+'.pdf'),facecolor='white',bbox_inches='tight',pad_inches=.05)
 plt.close(fig)
def display(x):return x.replace('CBPCE','CBPEC').replace('CBPOE','CBPEO').replace('_minus_',' − ').replace('_difference','').replace('_vs_',' vs ')
def samples(frame,g,metric,paired):
 def group(k):
  x=frame[frame.Group.eq(k)]
  if 'Microstate' in x:return x.pivot(index='subject',columns='Microstate',values=metric)[S]
  return x.pivot(index='subject',columns="Transition",values=metric)
 a,b=group(g),group(g+'-MC')
 if paired:
  ids=a.index.intersection(b.index)
  a,b=a.loc[ids],b.loc[ids]
 return a,b
def effect(x,y,paired):
 n,m=len(x),len(y)
 delta=x.mean()-y.mean()
 if paired:
  se=(x-y).std(ddof=1)/np.sqrt(n)
  df=n-1
 else:
  u=x.var(ddof=1)/n; v=y.var(ddof=1)/m
  se=np.sqrt(u+v);df=(u+v)**2/(u*u/(n-1)+v*v/(m-1))
 sd=np.sqrt(((n-1)*x.var(ddof=1)+(m-1)*y.var(ddof=1))/(n+m-2))
 margin=student.ppf(.975,df)*se
 return delta/se,delta/sd,delta-margin,delta+margin
data=read("temporal_long_all_for_stats")
rows=[];boots=[]
for label,folder in [('primary',D),('independent',D/'independent_eOP')]:
 stats=read('NHST_temporal_posthoc',folder)
 for gi,g in enumerate(G if label=='primary' else G[:1]):
  paired=gi==0 and label=='primary'
  name=f'{g}_vs_{g}-MC'
  rng=np.random.default_rng(20261219+gi)
  for mi,metric in enumerate(M):
   a,b=samples(data,g,metric,paired)
   if label=='primary':
    if mi==0:
     ix=rng.integers(0,len(a),size=(10000,len(a)))
     iy=ix if paired else rng.integers(0,len(b),size=(10000,len(b)))
    out=a.values[ix].mean(1)-b.values[iy].mean(1)
    limits=np.quantile(out,[.025,.975],axis=0)
   for j,state in enumerate(S):
    r=stats[(stats.Comparison==name)&(stats.Metric==metric)&(stats.Microstate==state)].iloc[0]
    x,y=a[state].values,b[state].values
    t,d,low,high=effect(x,y,paired)
    np.testing.assert_allclose([t,x.mean(),y.mean()],[r.t_value,r.mean_pain,r.mean_control],atol=1e-9)
    rows.append(dict(analysis=label,**r.to_dict(),d=d,lo=low,hi=high))
    if label=='primary':
     boots.append([names[gi],metric,state,x.mean()-y.mean(),*limits[:,j]])
pd.DataFrame(rows).to_csv(W/'posthoc.csv',index=False)
boot=pd.DataFrame(boots,columns=['Group','Metric','Microstate','diff','low','high'])
boot.to_csv(W/'S8_intervals.csv',index=False)
trans=read('transition_probability_long')
for key,folder in [('main',D),('sens',D/'independent_eOP')]:
 tab=read('NHST_transition_probability_stats_pooled_k5',folder)
 for idx,r in tab.iterrows():
  paired=r.Design=='Paired'
  a,b=samples(trans,r.Group1,'TransitionProbability',paired)
  t,d,lo,hi=effect(a[r.Transition].values,b[r.Transition].values,paired)
  np.testing.assert_allclose(t,r.t_value,atol=1e-8)
  tab.loc[idx,['cohen_d','CI95_lower','CI95_upper']]=[d,lo,hi]
 tab.to_csv(W/('transition_'+key+'.csv'),index=False)
colors=['#8d2b4a','#28648d','#3c7f65','#9c5d20']
fig,axs=plt.subplots(2,2,figsize=(14,9.3),layout="constrained")
for k,ax in enumerate(axs.flat):
 for gi,g in enumerate(names):
  f=boot[(boot.Group==g)&(boot.Metric==M[k])]
  y=np.arange(5)+(gi-1.5)*.18
  ax.errorbar(f['diff'],y,xerr=[f['diff']-f.low,f.high-f['diff']],fmt='o',ms=4,color=colors[gi],capsize=2,label=g)
 ax.axvline(0,ls='--',lw=1,color='#45515b')
 ax.set_yticks(range(5),S);ax.invert_yaxis();ax.grid(axis='y',alpha=.18)
 ax.set_title('ABCD'[k]+'.  '+['GEV (proportion)','Mean duration (ms)','Occurrence (per s)','Time coverage (percentage points)'][k],loc='left',weight='bold')
 ax.spines[['bottom','left']].set_color('#bbc6cb')
 if k==0:ax.legend(fontsize=9,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.04),frameon=False)
save(fig,'S8')
def stars(x):return '***' if x<.001 else '**' if x<.01 else '*' if x<.05 else ''
def heat(ax,values,p,limit,fontsize,labels,columns,show=True,cmap="BrBG_r"):
 im=ax.imshow(values,cmap=cmap,vmin=-limit,vmax=limit,aspect="auto")
 for (i,j),v in np.ndenumerate(values):
  txt='–' if not np.isfinite(v) else f'{v:.2f}'
  co='white' if abs(v)>limit*.60 else '#192b33'
  ax.text(j,i+.06,txt,ha='center',va='center',size=fontsize,color=co)
  if p[i,j]<.05:
   ax.text(j+.42,i-.38,stars(p[i,j]),ha='right',va='top',size=fontsize*.84,weight='bold',color=co)
   ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,lw=1,color='black'))
 ax.set_xticks(range(len(columns)),columns,fontsize=fontsize+1)
 ax.set_yticks(range(len(labels)),labels if show else ['']*len(labels),fontsize=fontsize+1)
 ax.tick_params(length=0,pad=4)
 for sp in ax.spines.values():sp.set_visible(False)
 return im
def mat(t,col,idx,cols,order):return t.pivot(index=idx,columns=cols,values=col).loc[order,S].to_numpy()
def bar(fig,im,axes,label):
 cb=fig.colorbar(im,ax=axes,shrink=.88,aspect=35,pad=.015)
 cb.set_label(label)

def temporal_panel(sub,run,gee,first=True):
    t=read('GEE_temporal_across_pair_difference_contrasts' if gee else 'NHST_temporal_posthoc',result(run))
    key='Contrast' if gee else 'Comparison'
    col='estimate_difference_of_differences' if gee else 'mean_diff_pain_minus_control'
    axes=sub.subplots(1,4)
    for j,ax in enumerate(axes):
        sel=t[t.Metric==M[j]]
        order=list(t[key].unique())
        labels=list(map(display,order)) if gee else names
        title=(['ln GEV','ln duration','ln occurrence','ln coverage'] if gee else ['GEV (pp)','Duration (ms)','Occurrence (/s)','Coverage (pp)'])[j]
        vals=mat(sel,col,key,'Microstate',order)
        if not gee and j==0:vals*=100
        limit=([.40,.07,.20,.20] if gee else [4,5,.4,5])[j]
        if gee and (sel.Scale.ne('Log').any() or np.max(np.abs(vals))>limit):raise ValueError('Check GEE scale and plotting range')
        im=heat(ax,vals,mat(sel,'p_corrected',key,'Microstate',order),limit,10,labels,S,j==0)
        if first:ax.set_title(title,weight='bold',pad=6,fontsize=13)
        if j==0 and run>0:ax.set_ylabel('Run '+str(run),weight='bold')
        if first:sub.colorbar(im,ax=ax,orientation='horizontal',shrink=.77,pad=.035,aspect=30)
for gee in [False,True]:
    fig=plt.figure(figsize=(16,17 if gee else 14),layout='constrained')
    for i,sub in enumerate(fig.subfigures(5,1,hspace=.01)):
        temporal_panel(sub,i+1,gee,i==0)
    save(fig,'S14' if gee else 'S13')
