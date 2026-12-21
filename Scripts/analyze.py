"""Analyze one user-defined dataset, independently of the manuscript layout."""

import gee_tests
import permutation_tests
from config import FIG, METADATA, OPTIONS, PAIRS, RESULTS, TEMPORAL, TRANSITIONS
from dataset_plots import draw


def main():
    if OPTIONS.get("recordings"):
        from recording_inputs import extract

        extract()
    permutation_tests.run()
    if METADATA and len(PAIRS) < 2:
        print("Skipping across-pair GEE because only one comparison was supplied.")
    for temporal, source in [(True, TEMPORAL), (False, TRANSITIONS)]:
        if source:
            if METADATA and len(PAIRS) >= 2:
                gee_tests.analyze(temporal)
            draw(temporal, gee=False)
            if METADATA and len(PAIRS) >= 2:
                draw(temporal, gee=True)
    print("Results", RESULTS)
    print("Figures", FIG)


if __name__ == "__main__":
    main()
