"""Display observed GMD and BH significance by comparison."""
import pandas as pd
from config import FIGURES, RESULTS, PAIRS
from plotting import grid


def main():
    data = pd.read_csv(RESULTS / "TANOVA_independent_subject_k6_GMD_results.csv")
    data = data.rename(columns={"GMD_obs": "GMD", "p_FDR_within_comparison": "p_corrected"})
    order = [f"{a}_vs_{b}" for a, b, _, _ in PAIRS]
    grid(data, "Comparison", order, "GMD", "Global map dissimilarity", FIGURES / "tanova", signed=False)


if __name__ == "__main__":
    main()
