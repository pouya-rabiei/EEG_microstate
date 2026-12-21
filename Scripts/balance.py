"""Exploratory equal-group sampling check of Run 1 pooled template geometry."""
from clustering import ChData, ModKMeans, joblib, np, pd, basepath
from stability import _match_spatial_maps

folder=basepath/'MICROSTATE_1_run/microstate_pooled'
model=joblib.load(folder/'pooled_model_k5_final.joblib')
counts=pd.read_csv(folder/'pooled_input_summary.csv').n_maps.to_numpy()
x=np.load(folder/'pooled_input_maps.npy')
assert x.shape[1]==sum(counts)
parts=np.split(x,counts.cumsum()[:-1],axis=1)
rows=[]
for i in range(20):
    seed=20261220+i
    rng=np.random.default_rng(seed)
    data=np.hstack([a[:,rng.choice(a.shape[1],min(counts),replace=False)] for a in parts])
    test=ModKMeans(n_clusters=5,n_init=100,random_state=seed)
    test.fit(ChData(data,model.info),n_jobs=1)
    order,r=_match_spatial_maps(model.cluster_centers_.T,test.cluster_centers_.T)
    for state,corr in zip('ABCDE',abs(r)):
        rows.append([seed,min(counts),state,corr])
out=pd.DataFrame(rows,columns=['Seed','Maps_per_group','Microstate','Abs_r'])
out.to_csv(basepath/'balanced_maps.csv',index=False)
print(out.groupby('Microstate').Abs_r.agg(['mean','min','max']))
