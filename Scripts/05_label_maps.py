from clustering import *
from clustering import _fit_microstate_seed
from backfit import ORDERS
def run_analysis(RUN_ID, pooled_order, requested_k=None):
    """Label a reviewed solution, backfit and regenerate analyses for this run and k."""
    pooled_dir, pooled_model, selected_k = load_pooled_run(RUN_ID, requested_k)
    N_STATES = len(pooled_model.cluster_centers_)
    STATE_NAMES = list("ABCDEFGH"[:N_STATES])
    if sorted(pooled_order) != list(range(N_STATES)):
        raise ValueError(
            f"For k={N_STATES}, give each index 0 through {N_STATES - 1} once "
            f"in {' '.join(STATE_NAMES)} order. Check --preview {RUN_ID}."
        )
    cluster_names_target = STATE_NAMES.copy()

    # Reorder and rename
    original_maps = pooled_model.cluster_centers_.copy()
    pooled_model.reorder_clusters(order=pooled_order)
    if not np.allclose(pooled_model.cluster_centers_, original_maps[pooled_order]):
        raise ValueError("Pooled centers do not match the requested map order.")

    pooled_model.rename_clusters(
        new_names=cluster_names_target
    )

    # Save labeled model
    joblib.dump(
        pooled_model,
        pooled_dir / f"pooled_model_k{N_STATES}_final.joblib"
    )

    # Save correspondence for reproducibility
    pd.DataFrame({
        "Microstate": cluster_names_target,
        "Original_cluster": pooled_order,
        "Run": RUN_ID,
        "GEV_selected_k": selected_k,
        "Analysis_k": N_STATES,
    }).to_csv(
        pooled_dir / f"pooled_k{N_STATES}_label_correspondence.csv",
        index=False
    )

    # Plot final labeled maps
    fig = pooled_model.plot(
        sensors=False,
        contours=0,
        show=False,

    )

    fig.suptitle(
        f"Final pooled microstate templates (k={N_STATES})",
        fontsize=18
    )

    fig.savefig(
        pooled_dir / f"pooled_microstates_k{N_STATES}_final.svg",
        format="svg",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

    # -------------- Microstate transition analysis for both groups -------------------
    matplotlib.use("Agg")
    # Paths to group-level microstate models (templates) for both groups
    derivpath_ncbp = basepath / f"MICROSTATE_{RUN_ID}_run" / "microstate_ncbp"
    derivpath_ncbpmc = basepath / f"MICROSTATE_{RUN_ID}_run" / "microstate_ncbpmc"

    derivpath_eop = group_directory(basepath / f"MICROSTATE_{RUN_ID}_run", "eOP")
    derivpath_eop_mc = group_directory(basepath / f"MICROSTATE_{RUN_ID}_run", "eOP-MC")

    derivpath_cbp = basepath / f"MICROSTATE_{RUN_ID}_run" / "microstate_cbp"
    derivpath_cbpmc = basepath / f"MICROSTATE_{RUN_ID}_run" / "microstate_cbpmc"

    derivpath_cbpoe = basepath / f"MICROSTATE_{RUN_ID}_run" / "microstate_cbpoe"
    derivpath_cbpoemc = basepath / f"MICROSTATE_{RUN_ID}_run" / "microstate_cbpoemc"

    # Paths to preprocessed data for all groups
    preprocess_dir = PREP

    datapath_ncbp = preprocess_dir / "preprocess_ncbp"
    datapath_ncbpmc = preprocess_dir / "preprocess_ncbpmc"

    datapath_eop = preprocess_dir / "preprocess_cap"
    datapath_eop_mc = preprocess_dir / "preprocess_capmc"

    datapath_cbp = preprocess_dir / "preprocess_cbp"
    datapath_cbpmc = preprocess_dir / "preprocess_cbpmc"

    datapath_cbpoe = preprocess_dir / "preprocess_cbpoe"
    datapath_cbpoemc = preprocess_dir / "preprocess_cbpoemc"

    # Validate that all directories exist
    datapaths = {
        "eOP": datapath_eop,
        "eOP-MC": datapath_eop_mc,
        "nCBP": datapath_ncbp,
        "nCBP-MC": datapath_ncbpmc,
        "CBP": datapath_cbp,
        "CBP-MC": datapath_cbpmc,
        "CBPOE": datapath_cbpoe,
        "CBPOE-MC": datapath_cbpoemc,
    }

    for group, path in datapaths.items():

        if not path.is_dir():
            raise FileNotFoundError(
                f"{group}: Preprocessing directory not found: {path}"
            )

    # Use the annotated common templates for every group.
    model_pooled = pooled_model

    microstates = cluster_names_target.copy()

    pooled_cluster_names = list(model_pooled.cluster_names)

    assert pooled_cluster_names == cluster_names_target, (
        f"Unexpected cluster names: {pooled_cluster_names}"
    )

    # Define output directory explicitly
    comparison_dir = (
        basepath
        / f"MICROSTATE_{RUN_ID}_run"
        / f"MICROSTATE_COMPARISON_{N_STATES}K"
    )

    comparison_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------- label independent group-level maps --------------
    # This section describes GROUP topographies only.
    # The pooled  model above remains the sole template for temporal backfitting.

    group_label_specs = {
        "eOP": ("eOP", derivpath_eop),
        "eOP-MC": ("eOP-MC", derivpath_eop_mc),
        "nCBP": ("ncbp", derivpath_ncbp),
        "nCBP-MC": ("ncbpmc", derivpath_ncbpmc),
        "CBPCE": ("cbp", derivpath_cbp),
        "CBPCE-MC": ("cbpmc", derivpath_cbpmc),
        "CBPOE": ("cbpoe", derivpath_cbpoe),
        "CBPOE-MC": ("cbpoemc", derivpath_cbpoemc),
    }

    # Save the original group maps before matching to the pooled reference.
    models_original = {}
    for group_name, (folder_name, derivpath_group) in group_label_specs.items():
        model = joblib.load(derivpath_group / f"group_model_k{N_STATES}.joblib")
        models_original[group_name] = model
        fig = model.plot(sensors=False, contours=0, show=False)
        fig.suptitle(f"{group_name} — original k={N_STATES} map indices", fontsize=20)
        fig.savefig(comparison_dir / f"{folder_name}_k{N_STATES}_original.svg",
                    format="svg", dpi=600, bbox_inches="tight", transparent=True)
        plt.close(fig)

    # -------------- Quantitative verification of group-level labeling --------------

    # Harmonize group-level microstate maps to common channels

    # Load common channels used in pooled clustering
    common_channels = pd.read_csv(
        pooled_dir / "pooled_common_channels.csv"
    )["channel"].astype(str).tolist()

    # Prepare common-channel maps
    group_maps_common = {}

    for group_name, model in models_original.items():

        ch_names = list(model.info["ch_names"])

        # Check channel availability
        missing_channels = [
            ch for ch in common_channels
            if ch not in ch_names
        ]

        if missing_channels:
            raise ValueError(
                f"{group_name}: Missing channels: {missing_channels}"
            )

        # Select channels in exactly the pooled order
        channel_idx = [
            ch_names.index(ch)
            for ch in common_channels
        ]

        # Extract original maps
        maps = model.cluster_centers_[:, channel_idx].copy()

        # Average-reference maps over the common channels
        maps = maps - maps.mean(axis=1, keepdims=True)

        group_maps_common[group_name] = maps

    # Prepare pooled reference maps
    pooled_ch_names = list(model_pooled.info["ch_names"])

    pooled_idx = [
        pooled_ch_names.index(ch)
        for ch in common_channels
    ]

    pooled_maps_common = model_pooled.cluster_centers_[
        :, pooled_idx
    ].copy()

    pooled_maps_common -= pooled_maps_common.mean(
        axis=1,
        keepdims=True
    )

    # Save harmonized maps
    np.save(
        comparison_dir / f"pooled_k{N_STATES}_common_channels.npy",
        pooled_maps_common
    )

    for group_name, maps in group_maps_common.items():

        filename = group_name if group_name in INPUT_GROUP_NAMES else group_name.lower().replace("-", "_")

        np.save(
            comparison_dir / f"{filename}_k{N_STATES}_common_channels.npy",
            maps
        )

    def normalize_maps(maps):
        """Mean-center and L2-normalize each microstate map."""

        maps = np.asarray(maps, dtype=float)
        maps = maps - maps.mean(axis=1, keepdims=True)

        norms = np.linalg.norm(maps, axis=1, keepdims=True)

        if not np.all(np.isfinite(maps)) or np.any(norms < 1e-12):
            raise ValueError("Invalid microstate maps.")

        return maps / norms

    # Normalize the pooled reference
    pooled_norm = normalize_maps(pooled_maps_common)

    # --------------  Group-level microstate matching using
    # Pycrostates optimize_order: group-level matching --------------

    # Use the original fitted models and previously harmonized maps.
    # Temporary copies are used ONLY for optimize_order().

    pycrostates_results = []
    pycrostates_orders = {}

    # Temporary pooled reference
    pooled_temp = deepcopy(model_pooled)
    pooled_temp._cluster_centers_ = pooled_maps_common.copy()

    for group_name, original_model in models_original.items():

        # Temporary group model
        group_temp = deepcopy(original_model)

        # Replace cluster centers in the temporary copy
        # with the harmonized common-channel maps.
        group_temp._cluster_centers_ = group_maps_common[group_name].copy()

        # Built-in Pycrostates Hungarian matching
        order = optimize_order(
            inst=group_temp,
            template_inst=pooled_temp
        )

        order = [int(idx) for idx in order]
        pycrostates_orders[group_name] = order

        # Calculate descriptive correlations for assigned pairs
        pooled_norm = normalize_maps(pooled_maps_common)
        group_norm = normalize_maps(group_maps_common[group_name])

        corr_matrix = pooled_norm @ group_norm.T

        for i, state in enumerate(cluster_names_target):

            original_cluster = order[i]
            spatial_r = corr_matrix[i, original_cluster]

            pycrostates_results.append({
                "Group": group_name,
                "Microstate": state,
                "Original_cluster": original_cluster,
                "Abs_r": abs(spatial_r),
                "R2": spatial_r ** 2
            })

    # Save Pycrostates matching results
    pycrostates_df = pd.DataFrame(pycrostates_results)

    pycrostates_df.to_csv(
        comparison_dir / f"group_k{N_STATES}_pycrostates_matching.csv",
        index=False
    )

if __name__=='__main__':run_analysis(RUN,ORDERS[RUN-1],5)
