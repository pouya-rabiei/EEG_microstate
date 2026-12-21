"""Regenerate the five-state Run 1 topographies with the corresponding TANOVA results."""
from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import mne
from scipy.stats import false_discovery_control
from matplotlib.lines import Line2D

from config import ROOT as root
out = root / 'Figures' / 'Main_TIFF'
out.mkdir(parents=True, exist_ok=True)
run = Path(os.getenv('EEG_RESULTS_DIR', root / 'Private_data')) / 'MICROSTATE_1_run'
d = run / 'MICROSTATE_COMPARISON_5K'
p = run / 'microstate_pooled'
ref = joblib.load(p / 'pooled_model_k5_final.joblib')
states = ref.cluster_centers_
letters = list('ABCDE')
match = pd.read_csv(d / 'group_k5_pycrostates_matching.csv')
filename = 'TANOVA_independent_subject_k5_GMD_results.csv'
t = pd.read_csv(root / 'Results' / 'Run_1' / filename)
pd.testing.assert_frame_equal(t,pd.read_csv(d / filename))
assert len(t)==20 and t.n_perm.eq(10000).all()
np.testing.assert_allclose(1-t.GMD_obs**2/2, t.r_obs)
for group, frame in t.groupby('Group1'):
    np.testing.assert_allclose(false_discovery_control(frame.p_perm),frame.p_FDR_within_comparison)
    assert sorted(frame.Microstate)==letters
    assert (frame.Design=='Paired').eq(group=='eOP').all()
t = t.set_index(['Group1','Microstate'],verify_integrity=True)
groups = ['Pooled','eOP','eOP-MC','nCBP','nCBP-MC','CBPCE','CBPCE-MC','CBPOE','CBPOE-MC']
folders = ['pooled','eOP','eOP-MC','ncbp','ncbpmc','cbp','cbpmc','cbpoe','cbpoemc']
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'pdf.fonttype':42,'savefig.facecolor':'white'})
W,H = 7.2,10.94
fig = plt.figure(figsize=(W,H),dpi=150)
ink = '#112135'
def text(x,y,s,size=8.6,weight='normal',ha='center',color=ink):
    return fig.text(x/W,1-y/H,s,fontsize=size,weight=weight,ha=ha,va='center',color=color)
def rule(y):
    fig.add_artist(Line2D([.012,.988],[1-y/H]*2,transform=fig.transFigure,lw=.48,color='#c9d2d9'))
xx = [1.535+j*1.055 for j in range(5)]
text(W/2,.139,'Microstate topographies',11.8,'bold')
for x,l in zip(xx,letters):
    text(x,.394,l,9.6,'bold')
text(6.72,.394,'GEV (%)',8.7,'bold')
centers = [.916]+[2.00+2.35*i+.91*j for i in range(4) for j in range(2)]
rule(1.455)
for b in range(3):rule(3.84+b*2.35)
stats=[]
for i,(name,folder,y) in enumerate(zip(groups,folders,centers)):
    if not i:
        maps=states
        gev=pd.read_csv(p/'pooled_GEV_elbow_selection_table.csv')
    else:
        prefix=name if name.startswith('eOP') else name.lower().replace('-','_')
        maps=np.load(d/f'{prefix}_k5_common_channels.npy')
        order=match.loc[match.Group==name].set_index('Microstate').loc[letters,'Original_cluster'].to_numpy()
        assert sorted(order)==list(range(5))
        maps=maps[order]
        maps *= np.sign(np.sum(maps*states,axis=1))[:,None]
        gev=pd.read_csv(run/f'microstate_{folder}'/'group_GEV_elbow_selection_table.csv')
    label = name.replace('CBPCE','CBPEC').replace('CBPOE','CBPEO')
    text(.981,y,label,8.35,'bold',ha='right')
    text(6.72,y,f'{100*gev.loc[gev.k==5,"GEV"].item():.2f}',8.55,'bold')
    for j,x in enumerate(xx):
        size=.89
        ax=fig.add_axes([(x-size/2)/W,1-(y+size/2)/H,size/W,size/H])
        mne.viz.plot_topomap(maps[j],ref.info,axes=ax,sensors=False,contours=0,res=384,show=False)
        if i and i%2==0:
            a=t.loc[(groups[i-1],letters[j])]
            assert a.Group2==name
            for row,line in enumerate([f'GMD = {a.GMD_obs:.3f}',f'r = {a.r_obs:.4f}',f'p-FDR = {a.p_FDR_within_comparison:.3f}']):
                stats.append(text(x,y+.522+row*.152,line,7.65))
fig.canvas.draw()
assert len(stats)==60
bounds=[a.get_window_extent() for a in stats]
assert all(fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1) for b in bounds)
assert not any(a.overlaps(b) for i,a in enumerate(bounds) for b in bounds[i+1:])
if os.getenv('EEG_EXPORT_SVG','1')=='1':
    from editable_maps import export_maps
    export_maps(fig,root,groups,letters)
if os.getenv('EEG_EXPORT_TIFF','1')=='1':
    fig.savefig(out/'Fig2.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    fig.savefig(out/'Fig2.pdf',dpi=600)
    fig.savefig(out/'Fig2.png',dpi=210)
plt.close(fig)
print('Checked all 20 TANOVA rows and 60 annotations.')
