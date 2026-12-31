"""Summarize quality and exclusions across all eight groups."""

from config import OUT, PUBLIC
from functions.records import QC, quality


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = quality()
    data.to_csv(OUT / "recording_qc.csv", index=False)
    groups = data.groupby("Group").included
    summary = groups.agg(["size", "sum"]).rename(columns={"size": "total", "sum": "included"})
    summary["excluded"] = summary.total - summary.included
    stats = data[data.included].groupby("Group")[QC].agg(["mean", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    summary.join(stats).to_csv(PUBLIC / "group_qc.csv")
    summary[["total", "included"]].rename(
        columns={"total": "screened", "included": "retained"}
    ).to_csv(PUBLIC / "screening.csv")


if __name__ == "__main__":
    main()
