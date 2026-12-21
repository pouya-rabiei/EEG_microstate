"""Batched Run 1 backfitting. Only the in-process short-segment traversal is optimized."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import mne, joblib
from pycrostates.cluster._base import _BaseCluster, _corr_vectors
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import ROOT as BASE, OUT, PREP, JOBS
RUN = OUT / "MICROSTATE_1_run"
P=RUN/'microstate_pooled'
from labels import RUN1_ORDERS as ORDERS
GROUPS = {"eOP":"cap","eOP-MC":"capmc","nCBP":"ncbp","nCBP-MC":"ncbpmc",
          "CBPCE":"cbp","CBPCE-MC":"cbpmc","CBPOE":"cbpoe","CBPOE-MC":"cbpoemc"}
original = _BaseCluster._reject_short_segments

def fast(segmentation, data, min_segment_length):
    # Every completed run on the left is already valid (or unlabeled/edge).
    # It can only grow when a short segment is absorbed, so never rescan it.
    s = segmentation
    n = len(s)
    if n < 3:
        return s
    corr = np.abs(_corr_vectors(data[:, :-1], data[:, 1:]))
    start = 0
    while start < n:
        end = start + 1
        while end < n and s[end] == s[start]:
            end += 1
        if end == n:
            break
        if start == 0 or s[start] == -1 or end-start >= min_segment_length:
            start = end
            continue
        left, right = start, end-1
        while left <= right:
            lc, rc = corr[left-1], corr[right]
            if abs(lc-rc) < 2e-8:
                # Resolve ties using exactly the original scalar reductions.
                lc = abs(_corr_vectors(data[:, left-1], data[:, left]))
                rc = abs(_corr_vectors(data[:, right], data[:, right+1]))
            if abs(rc-lc) <= 1e-8:
                if left < right:
                    s[right] = s[right+1]
                    right -= 1
                s[left] = s[left-1]
                left += 1
            elif lc < rc:
                s[right] = s[right+1]
                right -= 1
            else:
                s[left] = s[left-1]
                left += 1
        # The run on the right can have grown on its left side or merged.
        if s[end] == s[start-1]:
            while end < n and s[end] == s[start-1]:
                end += 1
            start = end
        else:
            start = left
    return s


def groupdir(g):
    return RUN/('microstate_'+(g if g.startswith('eOP') else GROUPS[g]))
def destination(k):
    return OUT/f'k{k}'
def initialize():
    global models
    models={}
    mne.set_log_level('ERROR')
    for k in (4,6):
        model=joblib.load(P/f'pooled_model_k{k}.joblib')
        model.reorder_clusters(order=ORDERS[k])
        model.rename_clusters(new_names=list("ABCDEF"[:k]))
        np.testing.assert_array_equal(model.cluster_centers_,np.load(P/f'pooled_microstates_k{k}.npy').T[ORDERS[k]])
        assert len(model.info['ch_names'])==59
        models[k]=model
    assert models[4].info['ch_names']==models[6].info['ch_names']==joblib.load(P/'pooled_model_k5_final.joblib').info['ch_names']
    _BaseCluster._reject_short_segments=staticmethod(fast)

def backfit(g,subject,check):
    files={k:destination(k)/g/(subject+'.npz') for k in models}
    channels=models[4].info['ch_names']
    path=PREP/("preprocess_"+GROUPS[g])/subject/(subject+"_clean_raw.fif")
    with mne.io.read_raw_fif(path,preload=True,verbose='ERROR') as raw:
        raw.pick_types(eeg=True)
        raw.pick(channels)
        assert raw.ch_names==channels
        raw.set_eeg_reference(ref_channels='average',projection=False,verbose='ERROR')
        raw.filter(l_freq=None,h_freq=40,verbose='ERROR')
        raw.resample(sfreq=125,verbose='ERROR')
        for k,model in models.items():
            def predict():
                return model.predict(raw,min_corr=.5,factor=5,half_window_size=3,min_segment_length=5,
                                     reject_by_annotation=True,reject_edges=True)
            seg=predict()
            labs=np.asarray(seg.labels)
            if check:
                _BaseCluster._reject_short_segments=staticmethod(original)
                try:np.testing.assert_array_equal(labs,predict().labels)
                finally:_BaseCluster._reject_short_segments=staticmethod(fast)
            metrics=seg.compute_parameters()
            matrix=seg.compute_transition_matrix(stat='probability',ignore_repetitions=True)
            assert matrix.shape==(k,k) and np.isfinite(matrix).all()
            np.testing.assert_allclose(matrix.sum(1),1,atol=1e-7)
            values=np.array([[metrics[s+'_'+m]*unit for m,unit in [('gev',1),('meandurs',1000),('occurrences',1),('timecov',100)]] for s in model.cluster_names])
            assert np.isfinite(values).all()
            np.savez_compressed(files[k],matrix=matrix,metrics=values,labels=labs.astype('int8'))
if __name__=='__main__':
    initialize()
    jobs=[]
    for k,model in models.items():
        destination(k).mkdir(exist_ok=True,parents=True)
        joblib.dump(model,destination(k)/'pooled_labeled.joblib')
        pd.DataFrame({'Microstate':model.cluster_names,'Original_cluster':ORDERS[k]}).to_csv(destination(k)/'labels.csv',index=False)
    for g in GROUPS:
        ids=sorted(pd.read_csv(groupdir(g)/'subject_optimal_k_summary.csv').subject.tolist())
        for k in models:(destination(k)/g).mkdir(exist_ok=True,parents=True)
        jobs.extend((g,sub,i==0) for i,sub in enumerate(ids))
    assert len(jobs)==601
    t=time.time()
    with ProcessPoolExecutor(max_workers=JOBS,initializer=initialize) as pool:
        tasks=[pool.submit(backfit,*job) for job in jobs]
        for j,task in enumerate(as_completed(tasks),1):
            task.result()
            if j%50==0 or j==len(jobs):print(j,'of',len(jobs),round(time.time()-t,1),'s',flush=True)
    print('Completed both orders',flush=True)
