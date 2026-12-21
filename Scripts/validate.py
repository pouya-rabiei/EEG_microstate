"""Independent numerical cross-checks against SciPy and the individual recordings."""
import numpy as np, pandas as pd
from scipy.stats import ttest_rel,ttest_ind
from statsmodels.stats.multitest import multipletests
from config import *
from records import read
from clustering import select_k_by_gev_elbow
from backfit import ORDERS
from permutation_tests import t_statistics,profile_f
import joblib

def test_math():
    assert select_k_by_gev_elbow(pd.DataFrame({'k':[3,4,5],'GEV':[.5,.525,.535]}))[0]==4
    assert select_k_by_gev_elbow(pd.DataFrame({'k':[3,4,5],'GEV':[.4,.55,.75]}))[0]==5
    rng=np.random.default_rng(118)
    for paired in (True,False):
        n,m=11,11 if paired else 14
        z=rng.normal(size=(n+m,20))
        for _ in range(7):
            w=np.zeros(n+m)
            if paired:
                w[:n]=rng.integers(2,size=n)
                w[n:]=1-w[:n]
            else:w[rng.choice(n+m,n,replace=False)]=1
            x,y=z[w==1],z[w==0]
            if paired:
                x=np.where(w[:n,None],z[:n],z[n:])
                y=np.where(w[:n,None],z[n:],z[:n])
            t=ttest_rel(x,y).statistic if paired else ttest_ind(x,y,equal_var=False).statistic
            np.testing.assert_allclose(t,t_statistics(w[None,:],z,n,m,paired)[0],atol=1e-10)
            a,b=x.reshape(n,4,5),y.reshape(m,4,5)
            a=a-a.mean(2,keepdims=True);b=b-b.mean(2,keepdims=True)
            if paired:
                u=a-b
                f=n*(u.mean(0)**2).sum(1)/u.var(0,ddof=1).sum(1)
            else:
                ss=n*m/(n+m)*((a.mean(0)-b.mean(0))**2).sum(1)
                f=ss*(n+m-2)/((n-1)*a.var(0,ddof=1)+(m-1)*b.var(0,ddof=1)).sum(1)
            np.testing.assert_allclose(f,profile_f(w[None,:],z,n,m,paired)[0],atol=1e-10)

def validate(i):
    d=OUT/f'MICROSTATE_{i}_run'
    comp=d/'MICROSTATE_COMPARISON_5K'
    model=joblib.load(d/'microstate_pooled/pooled_model_k5_final.joblib')
    np.testing.assert_array_equal(model.cluster_centers_,np.load(d/'microstate_pooled/pooled_microstates_k5.npy').T[ORDERS[i-1]])
    ts=read(comp/'temporal_long_all_for_stats.csv')
    tr=read(comp/'transition_probability_long.csv')
    assert len(ts)==3005 and len(tr)==12020
    np.testing.assert_allclose(ts[METRICS[1]]*ts[METRICS[2]]/10,ts[METRICS[3]],atol=1e-7)
    np.testing.assert_allclose(tr.groupby(['Group','subject','From']).TransitionProbability.sum(),1)
    for sub in ['','independent_eOP']:
        p=comp/sub
        for name,source in [('NHST_temporal_posthoc',ts),('NHST_transition_probability_stats_pooled_k5',tr)]:
            tab=read(p/(name+'.csv'))
            for cmp,group in tab.groupby('Comparison'):
                g,c=cmp.split('_vs_')
                a=source[source.Group==g];b=source[source.Group==c]
                for r in group.itertuples():
                    def vector(t):
                        if source is ts:return t[t.Microstate==r.Microstate].set_index('subject')[r.Metric]
                        return t[t.Transition==r.Transition].set_index('subject').TransitionProbability
                    x,y=vector(a),vector(b)
                    if g=='eOP' and not sub:
                        ids=x.index.intersection(y.index)
                        assert len(ids)==105
                        stat=ttest_rel(x.loc[ids],y.loc[ids]).statistic
                    else:stat=ttest_ind(x,y,equal_var=False).statistic
                    np.testing.assert_allclose(stat,r.t_value,atol=1e-9)
                np.testing.assert_allclose(multipletests(group.p_value,method='fdr_bh')[1],group.p_corrected,atol=1e-10)
        assert (read(p/'NHST_temporal_omnibus.csv').n_perm==10000).all()
        maps=np.load(comp/'independent_subject_k5_maps_for_TANOVA.npz')
        for r in read(p/'TANOVA_independent_subject_k5_GMD_results.csv').itertuples():
            x,y=[pd.DataFrame(maps['maps_'+g][:,STATES.index(r.Microstate)],index=maps['subjects_'+g]) for g in (r.Group1,r.Group2)]
            if r.Group1=='eOP' and not sub:x,y=x.align(y,join='inner',axis=0)
            corr=abs(np.corrcoef(x.mean(),y.mean())[0,1])
            np.testing.assert_allclose(np.sqrt(2-2*corr),r.GMD_obs,atol=1e-10)
    for f in ['GEE_temporal_across_pair_difference_contrasts','GEE_transition_across_pair_difference_contrasts','qc_associations','qc_comparisons']:
        t=read(comp/(f+'.csv'))
        assert t.Converged.all() and t.N_clusters.eq(337).all() and t.N_rows.eq(601).all()
        for col in ['p_corrected','p_FDR_within20']:
            if col in t:assert t[col].between(0,1).all()
    for fn,family,expected in [('GEE_temporal_across_pair_difference_contrasts','Contrast',120),
                               ('qc_associations','predictor',40),('qc_comparisons',['Comparison','adjusted'],160)]:
        for scale,folder in [('Log',comp)]:
            z=read(folder/(fn+'.csv'))
            assert len(z)==expected and z.Scale.eq(scale).all()
            assert z.N_clusters.eq(337).all() and z.N_rows.eq(601).all() and z.Converged.all()
            for _,group in z.groupby(family):
                assert len(group)==20
                np.testing.assert_allclose(multipletests(group.p_value,method='fdr_bh')[1],group.p_corrected,atol=1e-10)
            if scale=='Log':
                for x,y in zip(['exp_beta','exp_low','exp_high'],['beta','CI_low','CI_high'] if 'beta' in z else ['estimate_difference_of_differences','CI95_low','CI95_high']):
                    np.testing.assert_allclose(z[x],np.exp(z[y]),atol=1e-10)
    assert (ts[METRICS]>0).all().all()
    print(f'Run {i} verified')

if __name__=='__main__':
    test_math()
    for i in RUNS:validate(i)
