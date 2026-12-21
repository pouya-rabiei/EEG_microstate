"""Export unrounded analysis tables using the matched supplement numbering."""
import pandas as pd
from config import ROOT, FOLDERS

results = ROOT / "Results"
tables = results / "Tables"
tables.mkdir(exist_ok=True)
primary = "Run_1"
independent = "Run_1/independent_eOP"
tanova = "TANOVA_independent_subject_k5_GMD_results"
temporal = "GEE_temporal_across_pair_difference_contrasts"
transition = "GEE_transition_across_pair_difference_contrasts"


def read(name, folder=""):
    return pd.read_csv(results / folder / (name + ".csv"))


def save(number, data):
    data.to_csv(tables / f"S{number}.csv", index=False)


def with_interactions(data, folder):
    omnibus = read("NHST_temporal_omnibus", folder)
    keys = ["Comparison", "Metric"]
    extra = ["F", "partial_eta2", "p_value", "p_corrected"]
    omnibus = omnibus[keys + extra].rename(columns={k: "interaction_" + k for k in extra})
    return data.merge(omnibus, on=keys, validate="many_to_one")


save(1, read("balanced_maps").groupby("Microstate").Abs_r.agg(["mean", "min", "max"]).reset_index())
dist = read("temporal_distribution_tests", primary)
tests = ["Shapiro_pain", "Shapiro_control", "Levene_p"]
counts = dist.groupby(["Comparison", "Metric"], sort=False)[tests].agg(lambda v: (v < .05).sum())
save(2, counts.add_suffix("_below_05").assign(states=5).reset_index())
save(3, read("eOP_paired_difference_normality", primary))
save(4, read("clinical_residual_normality", primary))
save(5, dist)

groups = {key: name for name, key in FOLDERS.items()}
inputs = read("pooled_input_summary").rename(columns={"group": "Group"})
inputs["Group"] = inputs.Group.replace(groups)
flow = inputs.merge(read("screening"), on="Group", validate="one_to_one")
flow["excluded"] = flow.screened - flow.retained
unlabeled = read("unlabeled").query("Run == 1").set_index("Group")
percent = unlabeled[["mean", "std", "min", "max"]].mul(100).add_prefix("unlabeled_pct_")
save(6, flow.join(percent, on="Group", validate="one_to_one"))
clinical = read("demographics")
save(7, clinical[clinical.Variable.isin("rmdq sbst phq painDur CurrPain PDQ BDI MQS".split())])
orders = read("model_selection")
orders["Group"] = orders.Group.replace(groups)
save(8, orders[orders.Group == "pooled"])
save(9, orders[orders.Group != "pooled"].sort_values(["Group", "Run", "k"]))
save(10, read("stability_summary_k5").replace({"group": groups}))
save(11, read(tanova, primary))
save(12, read("transition_main"))
save(13, read(transition, primary))
post = read("posthoc")
save(14, with_interactions(post[post.analysis == "primary"], primary))
save(15, read(temporal, primary))
save(16, with_interactions(post[post.analysis == "independent"], independent))
save(17, read(tanova, independent))
save(18, read("transition_sens"))
save(19, read("qc_associations", primary))
qc = read("qc_comparisons", primary)
save(20, qc[~qc.adjusted].merge(qc[qc.adjusted], on=["Comparison", "Metric", "Microstate"],
                                suffixes=("_without_QC", "_with_QC"), validate="one_to_one"))
stability = read("stability_by_test")
runs = [f"Run_{i}" for i in range(1, 6)]
stability = stability[~stability.Analysis.str.startswith("qc_")]
grouped = stability.groupby("Analysis", sort=False)
counts = grouped[runs].agg(lambda p: (p < .05).sum())
counts.insert(0, "tests_per_run", grouped.size())
save(21, counts.reset_index())
maps = read("pooled_correlations")
matched = maps[maps.same_label].pivot(index="state1", columns=["k1", "k2"], values="abs_r")
matched.columns = [f"k{a}_vs_k{b}" for a, b in matched.columns]
save(22, matched.reindex(list("ABCDEF")).reset_index())
for offset, folder in enumerate(["k4", "k6"]):
    save(23 + offset, with_interactions(read("NHST_temporal_posthoc", folder), folder))
    save(25 + offset, read("transitions", folder))
    save(27 + offset, read(temporal, folder))
    save(29 + offset, read(transition, folder))
