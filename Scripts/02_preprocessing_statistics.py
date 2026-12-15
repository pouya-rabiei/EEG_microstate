"""Summarize quality and exclusions across all eight groups."""
from config import OUT
from records import QC, quality


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = quality()
    data.to_csv(OUT / "recording_qc.csv", index=False)
    groups = data.groupby("Group").included
    summary = groups.agg(["size", "sum"]).rename(columns={"size": "total", "sum": "included"})
    summary["excluded"] = summary.total - summary.included
    stats = data[data.included].groupby("Group")[QC].agg(["mean", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    summary.join(stats).to_csv(OUT / "group_qc.csv")


if __name__ == "__main__":
    main()
