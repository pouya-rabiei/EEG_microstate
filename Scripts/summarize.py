"""Aggregate clinical scores, sample flow, stability and quality metrics."""
from config import *
import numpy as np
import pandas as pd
from records import read, quality, KEYS
from itertools import combinations

def save(df,key):
    df.to_csv(aggregates/(key+'.csv'),index=False)
aggregates=ROOT/'Results'
aggregates.mkdir(exist_ok=True)
demo=read(METADATA)
qc=quality()
included=qc[qc.included].merge(demo,on=KEYS,validate='one_to_one')
assert len(included)==len(demo)==qc.included.sum()
assert demo.Subject_Model.nunique()==337 and len(demo)==601
save(qc.groupby('Group').included.agg(['size','sum']).reset_index().rename(columns={'size':'screened','sum':'retained'}),'screening')
save(demo.groupby('Subject_Model').Group.apply(lambda g:' + '.join(sorted(g))).value_counts().rename_axis('conditions').reset_index(name='n'),'overlap')
# Clinical descriptors are optional and do not affect EEG analyses or figures.
if (OUT / 'clinical.csv').is_file():
    clinical=read(OUT/'clinical.csv')
    cohort=included.merge(clinical,how='left',on=KEYS,validate='one_to_one')
    summary=[]
    for g in FOLDERS:
        rows=cohort[cohort.Group==g]
        for k in ['Age','Pain','n_bad_chans','n_removed_icas_total']+list(clinical.columns[2:]):
            x=rows[k].dropna()
            if len(x):
                summary.append([g,k,len(x),x.mean(),x.std(),x.min(),x.max()])
    save(pd.DataFrame(summary,columns='Group Variable N Mean SD Min Max'.split()),'demographics')
files=['TANOVA_independent_subject_k5_GMD_results','NHST_temporal_omnibus','NHST_temporal_posthoc','NHST_transition_probability_stats_pooled_k5','GEE_temporal_across_pair_difference_contrasts','GEE_transition_across_pair_difference_contrasts','qc_associations','qc_comparisons','temporal_distribution_tests','clinical_residual_normality','eOP_paired_difference_normality']
unl=[];orders=[]
for i in RUNS:
    d=OUT/f'MICROSTATE_{i}_run'
    path=d/'MICROSTATE_COMPARISON_5K'
    for g in ['pooled','eOP','eOP-MC','ncbp','ncbpmc','cbp','cbpmc','cbpoe','cbpoemc']:
        loc=d/('microstate_'+g)
        x=read(loc/(('pooled' if g=='pooled' else 'group')+'_GEV_elbow_selection_table.csv'))
        v=x.GEV.to_numpy()
        expected=x.k.iloc[np.r_[np.diff(v)/v[:-1]<.05,True].argmax()]
        assert expected==x.loc[x.selected,'k'].item()
        orders.append(x.assign(Run=i,Group=g))
    u=read(path/'pooled_k5_backfitting_QC_all_groups.csv')
    unl.append(u.groupby('Group').prop_unlabeled_total.agg(['mean','std','min','max']).reset_index().assign(Run=i))
    for sub in ['','independent_eOP']:
        for f in (files if not sub else files[:4]):
            table=read(path/sub/(f+'.csv'))
            assert not {'subject','Subject_Model'} & set(table)
            dst=aggregates/f'Run_{i}'/sub
            dst.mkdir(exist_ok=True,parents=True)
            table.to_csv(dst/(f+'.csv'),index=False)
save(pd.concat(unl),'unlabeled')
save(pd.concat(orders),'model_selection')
for src in [OUT/'balanced_maps.csv',OUT/'MICROSTATE_STABILITY/stability_summary_k5.csv',OUT/'k5_execution/manual_map_correlations.csv',OUT/'MICROSTATE_1_run/microstate_pooled/pooled_input_summary.csv']:
    save(read(src).drop(columns='medoid_model_file',errors='ignore'),src.stem)
for name in ['S8_intervals','posthoc','transition_sens','transition_main']:
    save(read(FIG/(name+'.csv')),name)
# Counts for checking the manuscript against the study metadata. Do not infer
# male/female labels from numerical codes without the cohort-specific key.
sex=demo.groupby(['Group','Sex']).size().reset_index(name='N')
sex['Percent']=100*sex.N/sex.groupby('Group').N.transform('sum')
save(sex,'coded_sex_audit')
audit=[]
for g in ['CBPCE','CBPOE','eOP','nCBP']:
    pains=demo.loc[demo.Group==g,'Pain']
    audit.append([g,len(pains),pains.count(),pains.isna().sum(),
                  (pains<4).sum() if g.startswith('CBP') else None,
                  (pains==100).sum() if g=='eOP' else None])
save(pd.DataFrame(audit,columns=['Group','Recordings','Ratings','Missing','CBP_below_4','Oral_equal_100']),'pain_availability')
repeated=[]
for f in files[:8]:
    ts=pd.concat([read(aggregates/f'Run_{i}'/(f+'.csv')).assign(Run=i) for i in RUNS])
    p=next(x for x in ('p_corrected','p_FDR_within20','p_FDR_within_comparison') if x in ts)
    keys=[k for k in ('Comparison','Contrast','Microstate','Metric','Transition','predictor','adjusted') if k in ts]
    matrix=ts.pivot(index=keys,columns='Run',values=p)
    assert matrix.notna().all().all()
    out=matrix.rename(columns=lambda i:'Run_'+str(i)).reset_index()
    out['Significant_runs']=(matrix<.05).sum(axis=1).to_numpy()
    out.insert(0,'Analysis',f)
    repeated.append(out)
save(pd.concat(repeated,ignore_index=True),'stability_by_test')

# Sensitivity checks are stored separately from the primary log-scale results.
diagnostics=[]
for i in RUNS:
    path=OUT/f'MICROSTATE_{i}_run/MICROSTATE_COMPARISON_5K'
    diagnostics.append(read(path/'residual_log.csv').assign(Run=i))
diagnostics=pd.concat(diagnostics,ignore_index=True)
save(diagnostics,'GEE_residual_diagnostics')
save(diagnostics.assign(abs_skew=diagnostics.residual_skewness.abs()).groupby(['Run','Metric','adjusted','Scale']).abs_skew.median().unstack().reset_index(),'GEE_median_absolute_skewness')
