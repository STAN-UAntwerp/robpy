import numpy as np
from robpy.pca import ROBPCA


def test_robpca_sets_components():
    # given
    n = 100
    p = 10
    X = np.random.randn(n, p)
    k = 4
    # when
    pca = ROBPCA(n_components=k).fit(X)
    transformed = pca.transform(X)
    projected = pca.project(X)
    # then
    assert pca.components_.shape == (p, k)
    assert transformed.shape == (n, k)
    assert projected.shape == (n, p)


def test_robpca_outlier_map_and_dataframe_input():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    X = np.random.default_rng(0).normal(size=(100, 10))
    pca = ROBPCA(n_components=4).fit(X)
    sd, od, sd_cutoff, od_cutoff = pca.plot_outlier_map(X, return_distances=True)
    assert sd.shape == od.shape == (100,) and sd_cutoff > 0 and od_cutoff > 0
    np.testing.assert_allclose(od, np.linalg.norm((X - pca.location_) - pca.project(X), axis=1))
    np.testing.assert_allclose(pca.transform(pd.DataFrame(X)), pca.transform(X))
    plt.close("all")
