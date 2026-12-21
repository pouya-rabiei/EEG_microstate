"""Batched k=5 backfitting. Only the in-process short-segment traversal is optimized."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import mne, joblib
from pycrostates.cluster._base import _BaseCluster, _corr_vectors
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
from config import OUT, PREP
ROOT = OUT
from labels import ORDERS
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

def folder(i):
    return OUT / f"MICROSTATE_{i}_run"

def groupdir(i,g):
    return folder(i) / ("microstate_" + (g if g.startswith("eOP") else GROUPS[g]))

def initialize():
    global models
    models = []
    mne.set_log_level("ERROR")
    for i, order in enumerate(ORDERS,1):
        p = folder(i)/"microstate_pooled"
        model = joblib.load(p/"pooled_model_k5_final.joblib")
        orig = np.load(p/"pooled_microstates_k5.npy")
        assert list(model.cluster_names)==list("ABCDE")
        np.testing.assert_array_equal(model.cluster_centers_, orig.T[order])
        assert not models or model.info['ch_names']==models[0].info['ch_names']
        models.append(model)
    _BaseCluster._reject_short_segments = staticmethod(fast)

def backfit(g,subject,check=False):
    channels = models[0].info['ch_names']
    path = PREP / ("preprocess_"+GROUPS[g]) / subject / (subject+"_clean_raw.fif")
    raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    raw.pick_types(eeg=True)
    raw.pick(channels)
    assert raw.ch_names == channels
    raw.set_eeg_reference(ref_channels="average",projection=False,verbose="ERROR")
    raw.filter(l_freq=None,h_freq=40,verbose="ERROR")
    raw.resample(sfreq=125,verbose="ERROR")
    checks = 0
    for i, model in enumerate(models,1):
        seg = model.predict(raw,min_corr=0.5,factor=5,half_window_size=3,min_segment_length=5,
                            reject_by_annotation=True,reject_edges=True)
        labs = np.asarray(seg.labels)
        n, u = len(labs), int(np.sum(labs==-1))
        metrics=seg.compute_parameters()
        metrics.update(subject=subject,Group=g,Template="pooled_k5",prop_unlabeled_total=u/n,
                       n_samples=n,n_labeled_samples=n-u,n_unlabeled_samples=u)
        frame=pd.DataFrame([metrics])
        matrix=seg.compute_transition_matrix(stat="probability",ignore_repetitions=True)
        assert matrix.shape==(5,5) and np.isfinite(matrix).all()
        path=groupdir(i,g)/subject
        m=path/"pooled_k5_microstate_metrics.csv"
        t=path/"pooled_k5_transition_matrix.npy"
        if check:
            if t.is_file() and m.is_file():
                pd.testing.assert_frame_equal(frame,pd.read_csv(m,float_precision="round_trip"),check_dtype=False,check_exact=True)
                np.testing.assert_array_equal(matrix,np.load(t))
                checks+=1
        else:
            frame.to_csv(m,index=False)
            np.save(t,matrix)
    raw.close()
    return checks

def jobs():
    items=[]
    for g in GROUPS:
        ids = [sorted(pd.read_csv(groupdir(i,g)/'subject_optimal_k_summary.csv').subject.tolist()) for i in range(1,6)]
        assert all(li==ids[0] for li in ids)
        assert len(set(ids[0]))==len(ids[0])
        items.extend((g,sub) for sub in ids[0])
    return items

if __name__=="__main__":
    start=time.time()
    batch=jobs()
    print(len(batch),"recordings per run",flush=True)
    if sys.argv[1]=="validate":
        rng=np.random.default_rng(20261219)
        for size in [10,29,84,210]:
            for j in range(20):
                data=rng.normal(size=(7,size))
                if j%3==0: data[:]=data[:,:1]
                s=rng.integers(-1,5,size=size)
                np.testing.assert_array_equal(original(s.copy(),data,5),fast(s.copy(),data,5))
        initialize()
        n=0
        for g,sub in batch[:3]:
            n+=backfit(g,sub,True)
        print("Exact matches to stock Pycrostates:",n, "time",time.time()-start)
        assert n>=5
    elif sys.argv[1]=="batch":
        with ProcessPoolExecutor(max_workers=int(sys.argv[2]),initializer=initialize) as ex:
            tasks=[ex.submit(backfit,g,sub) for g,sub in batch]
            for j,task in enumerate(as_completed(tasks),1):
                task.result()
                if j%10==0 or j==len(batch):
                    print(j,len(batch),round(time.time()-start,1),flush=True)
        print("Complete")
