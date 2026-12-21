"""Aggregate clinical scores, sample flow and quality metrics."""

import pandas as pd
from config import FOLDERS, METADATA, OUT, PUBLIC, RESULTS, RUN_DIR, K
from records import KEYS, quality, read


def save(df, key):
    df.to_csv(aggregates / (key + ".csv"), index=False)


aggregates = PUBLIC
aggregates.mkdir(exist_ok=True)
demo = read(METADATA)
qc = quality()
included = qc[qc.included].merge(demo, on=KEYS, validate="one_to_one")
assert len(included) == len(demo) == qc.included.sum()
save(
    qc.groupby("Group")
    .included.agg(["size", "sum"])
    .reset_index()
    .rename(columns={"size": "screened", "sum": "retained"}),
    "screening",
)
save(
    demo.groupby("Subject_Model")
    .Group.apply(lambda g: " + ".join(sorted(g)))
    .value_counts()
    .rename_axis("conditions")
    .reset_index(name="n"),
    "overlap",
)
# Clinical descriptors are optional and do not affect EEG analyses or figures.
if (OUT / "clinical.csv").is_file():
    clinical = read(OUT / "clinical.csv")
    cohort = included.merge(clinical, how="left", on=KEYS, validate="one_to_one")
    summary = []
    for g in FOLDERS:
        rows = cohort[cohort.Group == g]
        for k in ["Age", "Pain", "n_bad_chans", "n_removed_icas_total"] + list(
            clinical.columns[2:]
        ):
            if k not in rows:
                continue
            x = rows[k].dropna()
            if len(x):
                summary.append([g, k, len(x), x.mean(), x.std(), x.min(), x.max()])
    save(pd.DataFrame(summary, columns="Group Variable N Mean SD Min Max".split()), "demographics")

# %% Pooled fit and unlabeled samples
save(read(RUN_DIR / "microstate_pooled" / "pooled_input_summary.csv"), "pooled_input_summary")
unlabeled = read(RESULTS / f"pooled_k{K}_backfitting_QC_all_groups.csv")
save(
    unlabeled.groupby("Group")
    .prop_unlabeled_total.agg(["mean", "std", "min", "max"])
    .reset_index(),
    "unlabeled",
)
save(read(RESULTS / "residual_log.csv"), "GEE_residual_diagnostics")
# Counts for checking the manuscript against the study metadata. Do not infer
# male/female labels from numerical codes without the cohort-specific key.
sex = demo.groupby(["Group", "Sex"]).size().reset_index(name="N")
sex["Percent"] = 100 * sex.N / sex.groupby("Group").N.transform("sum")
save(sex, "coded_sex_audit")
if "Pain" in demo:
    audit = []
    for g in ["CBPCE", "CBPOE", "eOP", "nCBP"]:
        pains = demo.loc[demo.Group == g, "Pain"]
        audit.append(
            [
                g,
                len(pains),
                pains.count(),
                pains.isna().sum(),
                (pains < 4).sum() if g.startswith("CBP") else None,
                (pains == 100).sum() if g == "eOP" else None,
            ]
        )
    save(
        pd.DataFrame(
            audit,
            columns=["Group", "Recordings", "Ratings", "Missing", "CBP_below_4", "Oral_equal_100"],
        ),
        "pain_availability",
    )
