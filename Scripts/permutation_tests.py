"""Joint row permutations preserve all state, channel and transition dependencies."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from config import PUBLIC, K, RUN, RESULTS, PAIRS, PERMUTATIONS, STATES, METRICS
from records import temporal, transitions, correct, samples

def assignments(rng,n,m,paired):
    # First row is always the observation. The rest are Monte Carlo assignments.
    obs=np.zeros(n+m)
    obs[:n]=1
    yield obs[None,:]
    for start in range(0,PERMUTATIONS,400):
        size=min(400,PERMUTATIONS-start)
        if paired:
            x=rng.integers(2,size=(size,n))
            yield np.column_stack((x,1-x)).astype(float)
        else:
            yield rng.permuted(np.tile(obs,(size,1)),axis=1)

def t_statistics(weights,values,n,m,paired):
    if paired:
        d=values[:n]-values[n:]
        diff=(2*weights[:,:n]-1)@d/n
        se2=((d*d).sum(0)-n*diff**2)/(n*(n-1))
    else:
        a=weights@values
        b=values.sum(0)-a
        q=weights@(values**2)
        diff=a/n-b/m
        se2=(q-a*a/n)/(n*(n-1))+((values**2).sum(0)-q-b*b/m)/(m*(m-1))
    if (se2<=0).any():
        raise ValueError('Degenerate permutation variance')
    return diff/np.sqrt(se2)

def profile_f(weights,values,n,m,paired):
    x=values.reshape(n+m,4,K)
    x=(x-x.mean(2,keepdims=True)).reshape(n+m,4*K)
    if paired:
        d=x[:n]-x[n:]
        u=(2*weights[:,:n]-1)@d/n
        ss=n*u**2
        total=(d*d).sum(0)
        df=n-1
    else:
        x=x-x.mean(0)
        ss=(weights@x)**2*(1/n+1/m)
        total=(x*x).sum(0)
        df=n+m-2
    signal=ss.reshape(-1,4,K).sum(2)
    noise=total.reshape(4,K).sum(1)-signal
    return signal*df/noise

def gmd(weights,maps):
    a=weights@maps
    b=maps.sum(0)-a
    a,b=(arr.reshape(len(weights),K,-1) for arr in (a,b))
    a,b=(arr-arr.mean(2,keepdims=True) for arr in (a,b))
    r=(a*b).sum(2)/np.sqrt((a*a).sum(2)*(b*b).sum(2))
    return np.sqrt(np.maximum(0,2-2*np.abs(r)))

def p_mc(stat):
    assert len(stat)==PERMUTATIONS+1 and np.isfinite(stat).all()
    return (1+np.sum(stat[1:]>=stat[0]-1e-12,axis=0))/len(stat)

def effect_size(x, y, paired):
    """Cohen's d and 95% CI for the unstandardized mean difference."""
    n, m = len(x), len(y)
    delta = x.mean() - y.mean()
    if paired:
        se = (x - y).std(ddof=1) / np.sqrt(n)
        df = n - 1
    else:
        u, v = x.var(ddof=1) / n, y.var(ddof=1) / m
        se = np.sqrt(u + v)
        df = (u + v)**2 / (u**2 / (n - 1) + v**2 / (m - 1))
    sd = np.sqrt(((n - 1)*x.var(ddof=1) + (m - 1)*y.var(ddof=1)) / (n + m - 2))
    margin = student.ppf(.975, df) * se
    return dict(d=delta / sd, lo=delta - margin, hi=delta + margin)


def run(independent=False):
    folder=RESULTS/'independent_eOP' if independent else RESULTS
    folder.mkdir(exist_ok=True)
    temp=temporal().set_index(['Group','subject','Microstate'])[METRICS].unstack()
    temp=temp.loc[:,pd.MultiIndex.from_product([METRICS,STATES])]
    tr=transitions()
    tr['Transition']=tr.From+'_to_'+tr.To
    tr=tr.pivot(index=['Group','subject'],columns='Transition',values='TransitionProbability')
    bank=np.load(RESULTS/f'independent_subject_k{K}_maps_for_TANOVA.npz')
    maps=pd.concat({g:pd.DataFrame(bank['maps_'+g].reshape(len(bank['subjects_'+g]),-1),
                                   index=bank['subjects_'+g]) for g in temp.index.levels[0]})
    assert all(set(f.index)==set(temp.index) for f in (tr,maps))
    maps=maps.reindex(temp.index)
    tr=tr.reindex(temp.index)
    topo=[]; edges=[]; post=[]; interactions=[]
    for gi,(g,c,_,pair) in enumerate(PAIRS[:1] if independent else PAIRS):
        paired=pair and not independent
        rng=np.random.default_rng(20261220+gi+10*int(independent))
        x,y=samples(temp,g,c,paired)
        n,m=len(x),len(y)
        values=np.column_stack([np.vstack(samples(frame,g,c,paired)) for frame in (temp,tr)])
        scalp=np.vstack(samples(maps,g,c,paired))
        ts=[]; fs=[]; gs=[]
        for w in assignments(rng,n,m,paired):
            ts.append(t_statistics(w,values,n,m,paired))
            fs.append(profile_f(w,values[:,:4*K],n,m,paired))
            gs.append(gmd(w,scalp))
        t,f,h=map(np.vstack,(ts,fs,gs))
        pt,pf,ph=p_mc(abs(t)),p_mc(f),p_mc(h)
        a,b=values[:n].mean(0),values[n:].mean(0)
        shared=dict(Comparison=g+'_vs_'+c,Design='Paired' if paired else 'Independent',n_perm=PERMUTATIONS)
        count=dict(Group1=g,Group2=c,n_Group1=n,n_Group2=m)
        def sensitivity_effect(j):
            if K == 5:
                return {}  # The five-state effects are calculated in effects.py.
            return effect_size(values[:n, j], values[n:, j], paired)

        for j,state in enumerate(STATES):
            topo.append(dict(**shared,**count,Microstate=state,GMD_obs=h[0,j],r_obs=1-h[0,j]**2/2,p_perm=ph[j]))
        for j,label in enumerate(tr.columns,4*K):
            src,dst=label.split('_to_')
            edges.append(dict(**shared,**count,From=src,To=dst,Transition=label,
                mean_Group1=a[j],mean_Group2=b[j],mean_diff_Group1_minus_Group2=a[j]-b[j],
                t_value=t[0,j],p_value=pt[j],**sensitivity_effect(j)))
        for i,metric in enumerate(METRICS):
            ff=f[0,i]
            interactions.append(dict(**shared,Metric=metric,F=ff,partial_eta2=ff/(ff+(n-1 if paired else n+m-2)),p_value=pf[i]))
            for k,state in enumerate(STATES):
                j=K*i+k
                post.append(dict(**shared,Metric=metric,Microstate=state,n_pain=n,n_control=m,
                    mean_pain=a[j],mean_control=b[j],mean_diff_pain_minus_control=a[j]-b[j],
                    t_value=t[0,j],p_value=pt[j],**sensitivity_effect(j)))
    for rows,filename,size in [(edges,'transitions',K*(K-1)),
            (post,'NHST_temporal_posthoc',4*K),(interactions,'NHST_temporal_omnibus',4),
            (topo,'TANOVA',K)]:
        args=('p_perm','p_FDR_within_comparison') if filename=='TANOVA' else ()
        if K == 5:
            filename = {"TANOVA": "TANOVA_independent_subject_k5_GMD_results",
                        "transitions": "NHST_transition_probability_stats_pooled_k5"}.get(filename, filename)
        result = correct(pd.DataFrame(rows), 'Comparison', size, *args)
        result.to_csv(folder / (filename + '.csv'), index=False)
        if K != 5:
            dest = PUBLIC / "independent_eOP" if independent else PUBLIC
            dest.mkdir(exist_ok=True)
            result.to_csv(dest / (filename + '.csv'), index=False)
if __name__=='__main__':
    run()
    run(True)
