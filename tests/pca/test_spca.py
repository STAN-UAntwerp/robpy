import numpy as np
from robpy.pca.spca import PCALocantore


def test_spca_sets_components():
    # given
    n = 100
    p = 10
    X = np.random.randn(n, p)
    k = 4
    # when
    pca = PCALocantore(n_components=k).fit(X)
    transformed = pca.transform(X)
    projected = pca.project(X)
    # then
    assert pca.components_.shape == (p, k)
    assert transformed.shape == (n, k)
    assert projected.shape == (n, p)


def test_spca_outlier_map():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = np.random.default_rng(0).normal(size=(100, 10))
    pca = PCALocantore(n_components=4).fit(X)
    sd, od, sd_cutoff, od_cutoff = pca.plot_outlier_map(X, return_distances=True)
    assert sd.shape == od.shape == (100,) and sd_cutoff > 0 and od_cutoff > 0
    plt.close("all")
