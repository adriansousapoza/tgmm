"""Regression tests for plot_gmm / get_covariance_matrix."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import torch

from tgmm.gmm import GaussianMixture
from tgmm.plotting import plot_gmm, gmm_proxy, create_colormap, CATEGORICAL_PALETTE, SEQUENTIAL_CMAP, STATUS_CRITICAL


@pytest.mark.parametrize("covariance_type", [
    "full", "diag", "spherical", "tied_full", "tied_diag", "tied_spherical",
])
def test_plot_gmm_renders_ellipses_for_all_covariance_types(covariance_type):
    """spherical/tied_spherical covariances have shape (n_components,) / scalar,
    not (n_features, n_features) -- get_covariance_matrix must still build a
    2x2 identity for ellipse rendering instead of deriving the size from the
    covariance tensor's own (unrelated) shape."""
    torch.manual_seed(0)
    X = torch.randn(80, 2)

    gmm = GaussianMixture(n_components=4, covariance_type=covariance_type, max_iter=20)
    gmm.fit(X)

    fig, ax = plt.subplots()
    try:
        plot_gmm(X.numpy(), gmm=gmm, ax=ax, show_ellipses=True)
    finally:
        plt.close(fig)


class TestCreateColormap:
    """create_colormap must always return exactly n_colors entries, even when
    a fixed-length list (like the default CATEGORICAL_PALETTE) is shorter
    than n_colors -- previously it silently returned the list as-is, which
    would IndexError downstream in plot_gmm for >8-component GMMs."""

    def test_list_shorter_than_n_colors_cycles_instead_of_running_out(self):
        colors = create_colormap(['red', 'blue', 'green'], n_colors=7)
        assert len(colors) == 7
        assert colors == ['red', 'blue', 'green', 'red', 'blue', 'green', 'red']

    def test_list_longer_than_n_colors_truncates(self):
        colors = create_colormap(['red', 'blue', 'green', 'yellow'], n_colors=2)
        assert colors == ['red', 'blue']

    def test_default_categorical_palette_cycles_for_many_components(self):
        colors = create_colormap(CATEGORICAL_PALETTE, n_colors=10)
        assert len(colors) == 10
        assert colors[:8] == CATEGORICAL_PALETTE
        assert colors[8] == CATEGORICAL_PALETTE[0]
        assert colors[9] == CATEGORICAL_PALETTE[1]


def test_plot_gmm_renders_with_more_components_than_palette_colors():
    """9 components exceeds len(CATEGORICAL_PALETTE) == 8; plot_gmm must not
    crash when coloring by cluster with the default palette."""
    torch.manual_seed(0)
    X = torch.randn(200, 2)

    gmm = GaussianMixture(n_components=9, covariance_type="diag", max_iter=10)
    gmm.fit(X)

    fig, ax = plt.subplots()
    try:
        plot_gmm(X.numpy(), gmm=gmm, ax=ax, color_by_cluster=True, show_ellipses=True)
    finally:
        plt.close(fig)


class TestComponentLegendEntries:
    """The "Component k" legend entries are only added when the components are drawn in different colours: with unfilled ellipses (or one
    shared ellipse colour) they would be K identical swatches."""

    @staticmethod
    def _legend_texts(n_components=4, **plot_kwargs):
        torch.manual_seed(0)
        X = torch.randn(200, 2)
        gmm = GaussianMixture(n_components=n_components, covariance_type="full", max_iter=20).fit(X)
        fig, ax = plt.subplots()
        try:
            plot_gmm(X.numpy(), gmm=gmm, ax=ax, **plot_kwargs)
            return [t.get_text() for t in ax.get_legend().get_texts()]
        finally:
            plt.close(fig)

    def test_filled_ellipses_with_distinct_colours_list_every_component(self):
        texts = self._legend_texts()
        assert [f"Component {k}" for k in range(1, 5)] == [t for t in texts if t.startswith("Component ") and t != "Component Mean"]
        assert "Component Mean" in texts

    def test_unfilled_ellipses_leave_the_components_out(self):
        texts = self._legend_texts(ellipse_fill=False)
        assert not [t for t in texts if t.startswith("Component ") and t != "Component Mean"]
        assert "Component Mean" in texts and any("σ" in t for t in texts)  # the other entries stay

    def test_unfilled_ellipses_ignore_custom_labels(self):
        texts = self._legend_texts(ellipse_fill=False, legend_labels=["a", "b", "c", "d"])
        assert not {"a", "b", "c", "d"} & set(texts)

    def test_one_shared_ellipse_colour_leaves_the_components_out(self):
        texts = self._legend_texts(ellipse_colors="red")
        assert not [t for t in texts if t.startswith("Component ") and t != "Component Mean"]

    def test_custom_labels_are_used_when_the_colours_differ(self):
        texts = self._legend_texts(legend_labels=["a", "b", "c", "d"])
        assert {"a", "b", "c", "d"} <= set(texts)

    def test_a_single_filled_component_keeps_its_entry(self):
        assert "Component 1" in self._legend_texts(n_components=1)

    def test_legend_false_still_draws_no_legend(self):
        torch.manual_seed(0)
        X = torch.randn(100, 2)
        gmm = GaussianMixture(n_components=2, covariance_type="full", max_iter=10).fit(X)
        fig, ax = plt.subplots()
        try:
            plot_gmm(X.numpy(), gmm=gmm, ax=ax, legend=False)
            assert ax.get_legend() is None
        finally:
            plt.close(fig)


class TestGmmProxy:
    """A gmm_proxy only has to carry predicted_labels when the points are colored by component."""

    @staticmethod
    def _proxy_and_data():
        torch.manual_seed(0)
        X = torch.randn(60, 2)
        gmm = GaussianMixture(n_components=2, covariance_type="full", max_iter=10).fit(X)
        return X, gmm_proxy(gmm.means_, gmm.covariances_)

    def test_ellipses_and_means_need_no_predicted_labels(self):
        X, proxy = self._proxy_and_data()
        fig, ax = plt.subplots()
        try:
            plot_gmm(X.numpy(), gmm=proxy, ax=ax)
            assert ax.patches  # the ellipses
        finally:
            plt.close(fig)

    def test_coloring_by_component_without_predicted_labels_says_what_is_missing(self):
        X, proxy = self._proxy_and_data()
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError, match="predicted_labels"):
                plot_gmm(X.numpy(), gmm=proxy, ax=ax, color_by_cluster=True)
        finally:
            plt.close(fig)


def test_plot_gmm_rejects_data_that_is_not_two_dimensional():
    with pytest.raises(ValueError, match="2D"):
        plot_gmm(torch.randn(10, 3))
    plt.close("all")


def test_plot_gmm_docstring_matches_the_signature():
    """Every parameter is documented, in signature order, and each documented literal default is the real one."""
    import inspect
    import re

    sig = inspect.signature(plot_gmm)
    body = inspect.getdoc(plot_gmm).split("\nReturns\n")[0]
    documented = re.findall(r"^(\w+) : ", body, flags=re.M)
    assert documented == list(sig.parameters)
    named = {"CATEGORICAL_PALETTE": CATEGORICAL_PALETTE, "SEQUENTIAL_CMAP": SEQUENTIAL_CMAP, "STATUS_CRITICAL ('#d03b3b')": STATUS_CRITICAL}
    for name, text in re.findall(r"^(\w+) : [^\n]*?default=([^\n]+)$", body, flags=re.M):
        text = text.strip()
        documented_default = named[text] if text in named else eval(text)
        assert documented_default == sig.parameters[name].default, f"{name}: documented {text}, actual {sig.parameters[name].default!r}"


def test_plot_gmm_docstring_examples_run():
    import doctest

    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for example in doctest.DocTestFinder().find(plot_gmm, "plot_gmm", globs={}):
        runner.run(example)
    plt.close("all")
    assert runner.failures == 0


def test_correct_color_draws_only_correct_and_incorrect_points():
    """With `correct_color` every point is either that color (right) or `incorrect_color` (wrong), under two legend entries."""
    import numpy as np
    from matplotlib.colors import to_rgba
    from tgmm import GaussianMixture, STATUS_CRITICAL, STATUS_OK

    rng = np.random.RandomState(0)
    X = torch.tensor(np.concatenate([rng.randn(80, 2), rng.randn(80, 2) + [2.5, 0.0], rng.randn(80, 2) + [0.0, 3.0]]), dtype=torch.float32)
    y = torch.tensor([0] * 80 + [1] * 80 + [2] * 80)
    gmm = GaussianMixture(n_features=2, n_components=3, max_iter=100, random_state=0, device="cpu").fit(X)
    fig, ax = plt.subplots()
    plot_gmm(X, gmm=gmm, true_labels=y, match_labels_to_true=True, show_incorrect_predictions=True, correct_color=STATUS_OK,
             ellipse_fill=False, ellipse_colors="#0b0b0b", ax=ax)
    drawn = {coll.get_label(): {tuple(np.round(c[:3], 3)) for c in coll.get_facecolors()}
             for coll in ax.collections if coll.get_label() in ("Correct", "Incorrect")}
    assert drawn == {"Correct": {tuple(np.round(to_rgba(STATUS_OK)[:3], 3))}, "Incorrect": {tuple(np.round(to_rgba(STATUS_CRITICAL)[:3], 3))}}
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Correct" in texts and "Incorrect" in texts
    assert not any(t.startswith("Cluster") for t in texts)
    plt.close(fig)
