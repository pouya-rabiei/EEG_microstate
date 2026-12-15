"""Label the pooled solution and align group maps to it."""
import argparse
import joblib
import numpy as np
import pandas as pd

from clustering import align, load_model
from config import FOLDERS, RESULTS, RUN, STATES, model_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", type=int, nargs=6, required=True,
                        help="Zero-based pooled map indices in A-F order")
    args = parser.parse_args()
    if sorted(args.order) != list(range(6)):
        parser.error("Use every index from 0 to 5 exactly once")
    RESULTS.mkdir(parents=True, exist_ok=True)
    pooled_dir = model_dir("pooled")
    pooled_model_k6 = load_model("pooled")
    pooled_order = args.order
    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    # Reorder and rename
    pooled_model_k6.reorder_clusters(order=pooled_order)

    pooled_model_k6.rename_clusters(
        new_names=cluster_names_target
    )

    # Save labeled model
    joblib.dump(
        pooled_model_k6,
        pooled_dir / "pooled_model_k6_final.joblib"
    )

    # Save correspondence for reproducibility
    pd.DataFrame({
        "Microstate": cluster_names_target,
        "Original_cluster": pooled_order
    }).to_csv(
        pooled_dir / "pooled_k6_label_correspondence.csv",
        index=False
    )
    arrays = {"channels": np.asarray(pooled_model_k6.info["ch_names"]),
              "pooled": pooled_model_k6.cluster_centers_}
    matches = []
    for group, key in FOLDERS.items():
        aligned, order, r = align(pooled_model_k6, load_model(key))
        arrays[f"group_{group}"] = aligned
        for i, state in enumerate(STATES):
            matches.append(dict(Group=group, Microstate=state, Original_cluster=order[i],
                                Abs_r=abs(r[i]), R2=r[i]**2))
    np.savez_compressed(RESULTS / "topographies.npz", **arrays)
    pd.DataFrame(matches).to_csv(RESULTS / "group_k6_pycrostates_matching.csv", index=False)
    print(f"Run {RUN}, A-F order {pooled_order}")


if __name__ == "__main__":
    main()
