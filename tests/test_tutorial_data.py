"""notebooks/01_introduction.py defines the default blobs inline; they must equal the shared notebooks/tutorial_data.py."""
import ast
import sys
from pathlib import Path

import numpy as np

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"


def _inline_defaults():
    tree = ast.parse((NOTEBOOKS / "01_introduction.py").read_text())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("default_n_samples", "default_centers", "default_covs"):
                found[name] = eval(compile(ast.Expression(node.value), name, "eval"), {"np": np})
    return found


def test_notebook_01_defaults_match_shared_module():
    sys.path.insert(0, str(NOTEBOOKS))
    try:
        import tutorial_data as td
    finally:
        sys.path.remove(str(NOTEBOOKS))
    inline = _inline_defaults()
    assert set(inline) == {"default_n_samples", "default_centers", "default_covs"}
    assert inline["default_n_samples"] == td.N_SAMPLES
    for a, b in zip(inline["default_centers"], td.CENTERS):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(inline["default_covs"], td.COVS):
        np.testing.assert_allclose(a, b)
    assert len(inline["default_covs"]) == len(td.COVS)


def test_notebook_01_one_dimensional_example_matches_the_shared_module():
    """Tutorial 01 builds the 1-D example inline; tutorial 08 (and the video scripts) take it from the shared module."""
    sys.path.insert(0, str(NOTEBOOKS))
    try:
        import tutorial_data as td
    finally:
        sys.path.remove(str(NOTEBOOKS))
    tree = ast.parse((NOTEBOOKS / "01_introduction.py").read_text())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("real_means", "real_stds", "cluster_sizes"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    assert found == {"real_means": td.REAL_MEANS_1D, "real_stds": td.REAL_STDS_1D, "cluster_sizes": td.SIZES_1D}
    # the inline draw: the second half of a seeded stream of 12000 standard normals, cut into the three clusters
    z = np.random.RandomState(0).standard_normal(12000)[6000:]
    inline = np.concatenate([-2 + 2 * z[:2000], 2 + 1 * z[2000:3000], 6 + 3 * z[3000:6000]])
    np.testing.assert_array_equal(td.default_1d_data(), inline)
    means, variances, weights = td.default_1d_start()
    assert means.shape == (3, 1) and variances.shape == (3, 1, 1) and weights.shape == (3,)
