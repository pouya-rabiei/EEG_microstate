"""Reviewed zero-based pooled cluster indices, in alphabetical state order."""

ORDERS = [
    [3, 1, 0, 4, 2],
    [4, 1, 2, 3, 0],
    [2, 0, 3, 4, 1],
    [2, 1, 3, 4, 0],
    [2, 0, 3, 1, 4],
]
RUN1_ORDERS = {4: [2, 3, 0, 1], 5: ORDERS[0], 6: [4, 0, 1, 2, 3, 5]}
