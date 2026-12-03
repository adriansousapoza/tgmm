"""The adjusted Rand index (Hubert & Arabie, 1985) in a few lines of NumPy, so that the asset scripts need no scikit-learn."""
import numpy as np


def adjusted_rand(a, b):
    a, b = np.unique(np.asarray(a), return_inverse=True)[1], np.unique(np.asarray(b), return_inverse=True)[1]
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_cells, sum_rows, sum_cols, total = comb(table).sum(), comb(table.sum(1)).sum(), comb(table.sum(0)).sum(), comb(len(a))
    expected = sum_rows * sum_cols / total
    maximum = 0.5 * (sum_rows + sum_cols)
    return float(1.0 if maximum == expected else (sum_cells - expected) / (maximum - expected))
