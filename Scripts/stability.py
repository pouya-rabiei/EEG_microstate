from clustering import *
from clustering import _fit_microstate_seed
def _load_stability_maps(group, run_id, k):
    """Read maps (channels x k) and their ordered channel names."""
    run_folder = basepath / f"MICROSTATE_{run_id}_run"
    if group == "pooled":
        folder = run_folder / "microstate_pooled"
        maps_file = folder / f"pooled_microstates_k{k}.npy"
        channels_file = folder / "pooled_common_channels.csv"
        channels = pd.read_csv(channels_file)["channel"].astype(str).tolist()
    else:
        folder = group_directory(run_folder, group)
        maps_file = folder / f"group_microstates_k{k}.npy"
        channels = list(joblib.load(folder / "group_level_info.joblib")["ch_names"])

    maps = np.load(maps_file, allow_pickle=False)
    if maps.ndim != 2 or maps.shape != (len(channels), k):
        raise ValueError(f"{maps_file}: expected ({len(channels)}, {k}), got {maps.shape}")
    if len(channels) != len(set(channels)):
        raise ValueError(f"{maps_file}: duplicated channel names")
    if not np.all(np.isfinite(maps)):
        raise ValueError(f"{maps_file}: non-finite map values")
    return maps, channels

def _normalized_spatial_maps(maps):
    """Channel-centered, L2-normalized maps for Pearson correlations."""
    centered = maps - maps.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    if np.any(norms < 1e-12):
        raise ValueError("An empty or constant microstate map cannot be correlated")
    return centered / norms[None, :]

def _match_spatial_maps(a, b):
    """Match b to a by maximum sum of |Pearson r| (polarity-invariant)."""
    corr = _normalized_spatial_maps(a).T @ _normalized_spatial_maps(b)
    rows, cols = linear_sum_assignment(-np.abs(corr))
    # Assignment is one-to-one; return indices in a's cluster order.
    order = cols[np.argsort(rows)]
    signed_r = corr[np.arange(a.shape[1]), order]
    return order, signed_r

def _run_one_stability(group, k):
    """Compare all 10 run pairs, choose medoid, and align to its maps."""
    out = STABILITY_OUT / f"k{k}" / group
    out.mkdir(parents=True, exist_ok=True)

    maps_by_run = {}
    reference_channels = None
    for run_id in STABILITY_RUN_IDS:
        maps, channels = _load_stability_maps(group, run_id, k)
        if reference_channels is None:
            reference_channels = channels
        elif set(channels) != set(reference_channels):
            missing = sorted(set(reference_channels) - set(channels))
            extra = sorted(set(channels) - set(reference_channels))
            raise ValueError(
                f"{group}, run={run_id}: channels differ; missing={missing}, extra={extra}"
            )
        # Reorder rows by channel *name* before spatial correlations.
        maps = maps[[channels.index(ch) for ch in reference_channels], :]
        maps_by_run[run_id] = maps

    # 10 pairwise comparisons (five runs), each optimally matching k maps.
    pair_rows = []
    pair_summaries = []
    for run_a, run_b in combinations(STABILITY_RUN_IDS, 2):
        order, signed_r = _match_spatial_maps(maps_by_run[run_a], maps_by_run[run_b])
        for idx, (map_b, r) in enumerate(zip(order, signed_r)):
            pair_rows.append({
                "run_a": run_a, "run_b": run_b,
                "map_index_run_a": idx,
                "map_index_run_b": int(map_b),
                "signed_r": float(r), "abs_r": float(abs(r)),
            })
        pair_summaries.append({
            "run_a": run_a, "run_b": run_b,
            "mean_abs_r": float(np.mean(np.abs(signed_r))),
            "min_abs_r": float(np.min(np.abs(signed_r))),
        })

    pd.DataFrame(pair_rows).to_csv(out / "all_pairwise_map_matches.csv", index=False)
    pairs_df = pd.DataFrame(pair_summaries)
    pairs_df.to_csv(out / "all_pairwise_run_similarity.csv", index=False)

    # The medoid is the *observed* run most similar to the other runs.
    medoid_scores = {}
    for rid in STABILITY_RUN_IDS:
        others = pairs_df.loc[(pairs_df.run_a == rid) | (pairs_df.run_b == rid)]
        medoid_scores[rid] = float(others.mean_abs_r.mean())
    medoid_run = max(STABILITY_RUN_IDS, key=lambda rid: medoid_scores[rid])
    medoid_maps = maps_by_run[medoid_run]

    pd.DataFrame([
        {"run": rid, "mean_similarity_to_other_runs": medoid_scores[rid],
         "is_medoid": rid == medoid_run}
        for rid in STABILITY_RUN_IDS
    ]).to_csv(out / "medoid_run_selection.csv", index=False)

    # Align every other run to medoid's provisional map order M1...Mk.
    medoid_rows = []
    aligned_maps = []
    for rid in STABILITY_RUN_IDS:
        order, signed_r = _match_spatial_maps(medoid_maps, maps_by_run[rid])
        reordered = maps_by_run[rid][:, order].copy()
        # Align polarity for visual inspection only (|r| determines matching).
        reordered *= np.where(signed_r < 0, -1.0, 1.0)[None, :]
        aligned_maps.append(reordered)
        np.save(out / f"aligned_maps_run{rid}_provisional.npy", reordered)
        for idx, (orig_idx, corr) in enumerate(zip(order, signed_r), 1):
            medoid_rows.append({
                "run": rid, "medoid_run": medoid_run,
                "provisional_map": f"M{idx}",
                "original_cluster_index_zero_based": int(orig_idx),
                "signed_r_before_sign_alignment": float(corr),
                "abs_r": float(abs(corr)),
            })
    medoid_df = pd.DataFrame(medoid_rows)
    medoid_df.to_csv(out / "matches_to_medoid.csv", index=False)

    # Exclude self-match (r=1) from medoid-relative stability summaries.
    non_medoid = medoid_df.loc[medoid_df.run != medoid_run]
    by_map = (
        non_medoid.groupby("provisional_map", sort=False)["abs_r"]
        .agg(mean_abs_r="mean", median_abs_r="median",
             min_abs_r="min", sd_abs_r="std")
        .reset_index()
    )
    by_map.to_csv(out / "stability_by_provisional_map.csv", index=False)
    np.save(out / f"medoid_maps_k{k}_UNLABELED.npy", medoid_maps)
    pd.DataFrame({"channel": reference_channels}).to_csv(
        out / "channel_order.csv", index=False
    )

    # Figure: reproducibility of the k medoid maps across 4 other runs.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(by_map["provisional_map"], by_map["mean_abs_r"])
    ax.scatter(by_map["provisional_map"], by_map["min_abs_r"],
               marker="_", s=250, label="Minimum across other runs")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Absolute spatial Pearson correlation")
    ax.set_title(f"{group}: five-run topographic stability (k={k})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "stability_by_map.svg", bbox_inches="tight", transparent=True, dpi=600)
    plt.close(fig)

    summary = {
        "group": group, "k": k, "n_runs": len(STABILITY_RUN_IDS),
        "n_run_pairs": len(pair_summaries), "medoid_run": medoid_run,
        "mean_pairwise_run_similarity": float(pairs_df.mean_abs_r.mean()),
        "min_pairwise_run_similarity": float(pairs_df.min_abs_r.min()),
        "mean_medoid_map_similarity": float(by_map.mean_abs_r.mean()),
        "worst_medoid_map_similarity": float(by_map.min_abs_r.min()),
        "medoid_model_file": str(
            (group_directory(basepath / f"MICROSTATE_{medoid_run}_run", group) /
             (f"pooled_model_k{k}.joblib" if group == "pooled" else f"group_model_k{k}.joblib"))
        ),
    }
    print(f"{group:10s} k={k}: medoid run {medoid_run}, "
          f"mean matched |r|={summary['mean_pairwise_run_similarity']:.3f}, "
          f"worst matched |r|={summary['min_pairwise_run_similarity']:.3f}")
    return summary



from backfit import ORDERS
if __name__=='__main__':
    summary=pd.DataFrame([_run_one_stability(g,5) for g in STABILITY_LEVELS])
    summary.drop(columns=['medoid_model_file']).to_csv(STABILITY_OUT/'stability_summary_k5.csv',index=False)
    rows=[]
    for i,j in combinations(range(1,6),2):
        a,b=(_normalized_spatial_maps(_load_stability_maps('pooled',k,5)[0][:,ORDERS[k-1]]) for k in (i,j))
        for state,r in zip('ABCDE',np.diag(a.T@b)):
            rows.append([i,j,state,abs(r)])
    folder=basepath/'k5_execution'
    folder.mkdir(exist_ok=True)
    pd.DataFrame(rows,columns=['run_a','run_b','Microstate','absolute_r']).to_csv(folder/'manual_map_correlations.csv',index=False)
