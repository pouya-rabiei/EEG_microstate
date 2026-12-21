from config import *
import pandas as pd, numpy as np
from scipy.stats import t as student,ttest_rel,ttest_ind
from statsmodels.stats.multitest import multipletests
S=STATES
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

def check(table,family,size,p='p_value',q='p_corrected'):
    for _,z in table.groupby(family):
        assert len(z)==size and np.all(z[p].between(0,1))
        np.testing.assert_allclose(multipletests(z[p],method='fdr_bh')[1],z[q],atol=1e-10)
def output(data,directory,name):
    assert not {'subject','Subject_Model'} & set(data.columns)
    data.to_csv(directory/(name+'.csv'),index=False)
for sub in ('','independent_eOP'):
    target=PUBLIC/sub
    target.mkdir(exist_ok=True)
    for name,size in [('transitions',K*(K-1)),('NHST_temporal_posthoc',4*K),('NHST_temporal_omnibus',4),('TANOVA',K)]:
        table=pd.read_csv(RESULTS/sub/(name+'.csv'))
        assert len(table)==size*(1 if sub else 4) and table.n_perm.eq(10000).all()
        check(table,'Comparison',size,*(('p_perm','p_FDR_within_comparison') if name=='TANOVA' else ()))
        if name in ['transitions','NHST_temporal_posthoc']:
            temporal=name!='transitions'
            src=pd.read_csv(TEMPORAL if temporal else TRANSITIONS)
            for j,r in table.iterrows():
                g=r.Comparison.split('_vs_')[0]
                paired=(g=='eOP' and sub=='')
                a,b=samples(src,g,r.Metric if temporal else 'TransitionProbability',paired)
                if paired:assert len(a)==len(b)==105
                field=r.Microstate if temporal else r.Transition
                x,y=a[field].values,b[field].values
                t,d,l,h=effect(x,y,paired)
                stat=ttest_rel(x,y).statistic if paired else ttest_ind(x,y,equal_var=False).statistic
                np.testing.assert_allclose([t,stat],[r.t_value,r.t_value],atol=1e-8)
                np.testing.assert_allclose(x.mean()-y.mean(),r.mean_diff_pain_minus_control if temporal else r.mean_diff_Group1_minus_Group2,atol=1e-10)
                table.loc[j,['d','lo','hi']]=[d,l,h]
        output(table,target,name)
target=PUBLIC
target.mkdir(exist_ok=True)
for name,family,count in [('GEE_temporal_across_pair_difference_contrasts','Contrast',6),('GEE_transition_across_pair_difference_contrasts','Contrast',6),('qc_comparisons',['Comparison','adjusted'],8),('qc_associations','predictor',2)]:
    tr='transition' in name
    table=pd.read_csv(RESULTS/(name+'.csv'))
    n=K*(K-1) if tr else K*4
    assert len(table)==n*count
    check(table,family,n)
    assert table.N_clusters.eq(337).all() and table.N_rows.eq(601).all() and table.Converged.all()
    if not tr:
        assert table.Scale.eq('Log').all()
        np.testing.assert_allclose(np.exp(table['beta' if 'beta' in table else 'estimate_difference_of_differences']),table.exp_beta)
    output(table,target,name)
print(K, 'verified')
