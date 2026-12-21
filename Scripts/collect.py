"""Construct both input tables directly from the Run 1 segmentations."""
from config import *
from backfit_run1 import groupdir, GROUPS
import numpy as np, pandas as pd

rows=[]; edges=[]; qc=[]
for g in GROUPS:
    ids=sorted(pd.read_csv(groupdir(g)/'subject_optimal_k_summary.csv').subject.tolist())
    for sub in ids:
        with np.load(RESULTS/g/(sub+'.npz')) as fit:
            x,mat,lab=fit['metrics'],fit['matrix'],fit['labels']
        assert x.shape==(K,4) and mat.shape==(K,K)
        if not np.all(x>0): raise ValueError(f'Nonpositive outcome at {g} k={K}')
        np.testing.assert_allclose(x[:,3],x[:,1]*x[:,2]/10,atol=1e-8)
        np.testing.assert_allclose(x[:,3].sum(),100)
        n=len(lab); unl=(lab==-1).sum()
        qc.append([g,sub,n,n-unl,unl,unl/n])
        for i,a in enumerate(STATES):
            rows.append([g,sub,'pooled_k'+str(K),a,*x[i],100*unl/n])
            for j,b in enumerate(STATES):
                if i!=j:edges.append([g,sub,a,b,a+'_to_'+b,mat[i,j]])
assert len(rows)==601*K and len(edges)==601*K*(K-1)
t=pd.DataFrame(rows,columns=['Group','subject','Template','Microstate',*METRICS,'Unlabeled (%)'])
t.to_csv(TEMPORAL,index=False)
pd.DataFrame(edges,columns=['Group','subject','From','To','Transition','TransitionProbability']).to_csv(TRANSITIONS,index=False)
pd.DataFrame(qc,columns=['Group','subject','n_samples','n_labeled_samples','n_unlabeled_samples','prop_unlabeled_total']).to_csv(RESULTS/'backfitting_QC.csv',index=False)
t.groupby('Group')['Unlabeled (%)'].agg(['mean','std','min','max']).to_csv(PUBLIC/'unlabeled_summary.csv')
print('k',K,'minima',t[METRICS].min().to_list())
