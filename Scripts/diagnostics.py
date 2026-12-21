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
from scipy.stats import shapiro,levene,skew,probplot,gaussian_kde
from config import RUN
D=result(RUN)
frame=read('temporal_long_all_for_stats',D)
ts=read('NHST_temporal_posthoc',D)
diag=[];paired=[];clinical=[]
palette=['#89334e','#246887','#94601b','#357565','#743e92','#688522','#b15016','#304775']
for mi,metric in enumerate(M):
    if RUN==1:
        dfig,daxes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
        dfig.suptitle(metric,weight='bold')
        dashes=daxes.flat[-1]
        dashes.axis('off')
    for gi,g in enumerate(G):
        a,b=samples(frame,g,metric,False)
        for j,state in enumerate(S):
            x,y=a[state],b[state]
            diag.append([g+'_vs_'+g+'-MC',metric,state,shapiro(x).pvalue,shapiro(y).pvalue,levene(x,y).pvalue])
            if not gi:
                delta=(x-y).dropna()
                paired.append([metric,state,len(delta),delta.mean(),skew(delta,bias=False),shapiro(delta).pvalue])
            if RUN!=1:continue
            for k,series in enumerate((a[state],b[state])):
                color=palette[gi*2+k]
                xx=np.linspace(0,series.max()*1.25,180)
                dax=daxes.flat[j]
                dax.plot(xx,gaussian_kde(series)(xx),c=color,label=names[gi]+('-MC' if k else ''))
                dax.set_title('Microstate '+state)
                if j in (0,3):dax.set_ylabel('Density')
    if RUN==1:
        dashes.legend(*daxes.flat[0].get_legend_handles_labels(),loc='center',ncol=2,frameon=False)
        save(dfig,'S'+str(mi+1))
for gi,g in enumerate(G[1:]):
    if RUN==1:fig,axes=plt.subplots(2,2,figsize=(13,7.3),layout='constrained')
    for j,metric in enumerate(M):
        t=frame[frame.Group.isin([g,g+'-MC'])]
        resid=t[metric]-t.groupby(['Group','Microstate'])[metric].transform('mean')
        p=shapiro(resid).pvalue
        clinical.append([g+'_vs_'+g+'-MC',metric,len(t),skew(resid,bias=False),p])
        if RUN==1:
            ax=axes.flat[j];probplot(resid,plot=ax)
            ax.set_title(metric+'     '+('p < 0.001' if p<.001 else f'p = {p:.3f}'))
            ax.set_ylabel('Observed residual')
    if RUN==1:
        fig.suptitle(names[gi+1]+' vs '+names[gi+1]+'-MC',weight='bold')
        save(fig,'S'+str(gi+5))
for rows,cols,name in [(diag,'Comparison Metric Microstate Shapiro_pain Shapiro_control Levene_p','temporal_distribution_tests'),(paired,'Metric Microstate N_paired Mean_difference Skewness Shapiro_p','eOP_paired_difference_normality'),(clinical,'Comparison Metric N_residuals Skewness Shapiro_p','clinical_residual_normality')]:
    pd.DataFrame(rows,columns=cols.split()).to_csv(D/(name+'.csv'),index=False)
