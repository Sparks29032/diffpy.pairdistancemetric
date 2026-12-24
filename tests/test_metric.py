from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from diffpy.pairdistancemetric.metric_functions import (
    get_approximating_function_from_distance_list,
    get_metric_for_distance_lists,
    get_metric_for_structures,
    get_normalized_integrand,
)

__water_dl__ = np.array([[1, 2], [2 * np.sin(np.radians(109.5) / 2), 1]])
__bcc_dl__ = np.array(
    [[np.sqrt(3) / 2, 8], [1, 12], [np.sqrt(2), 12], [np.sqrt(3), 4]]
)
__fcc_dl__ = np.array(
    [
        [np.sqrt(2) / 2, 36],
        [1, 15],
        [np.sqrt(6) / 2, 24],
        [np.sqrt(2), 12],
        [np.sqrt(3), 4],
    ]
)
__water_struct__ = Atoms(
    "H2O",
    positions=[
        [0, 0, 0],
        [1, 0, 0],
        [np.cos(np.radians(109.5)), np.sin(np.radians(109.5)), 0],
    ],
)
__bcc_struct__ = Atoms(
    "H9",
    positions=[
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1 / 2, 1 / 2, 1 / 2],
    ],
)
__fcc_struct__ = Atoms(
    "H14",
    positions=[
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1 / 2, 1 / 2, 0],
        [1 / 2, 0, 1 / 2],
        [0, 1 / 2, 1 / 2],
        [1 / 2, 1 / 2, 1],
        [1 / 2, 1, 1 / 2],
        [1, 1 / 2, 1 / 2],
    ],
)


@pytest.mark.parametrize("p_norm", [1, 2])
@pytest.mark.parametrize(
    "distance_list_1, distance_list_2",
    [
        (__water_dl__, __bcc_dl__),
        (__water_dl__, __fcc_dl__),
        (__bcc_dl__, __fcc_dl__),
        (__water_dl__, __water_dl__),
        (__bcc_dl__, __bcc_dl__),
        (__fcc_dl__, __fcc_dl__),
    ],
)
def test_metric_for_distance_lists(
    distance_list_1, distance_list_2, p_norm, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    I1, I2 = (
        get_normalized_integrand(
            get_approximating_function_from_distance_list(
                distance_list, p_norm=p_norm, pieces=3, decay=2, sigma=0.1
            ),
            p_norm,
        )
        for distance_list in (distance_list_1, distance_list_2)
    )
    discontinuities = (I2[:, 0][None, :] / I1[:, 0][:, None]).ravel()

    # Check a grid of phis, not just discontinuities
    phis = np.concatenate(
        [
            discontinuities,
            np.geomspace(discontinuities.min(), discontinuities.max(), 1000),
        ]
    )
    J = []
    for phi in phis:
        I1_grid = phi * I1[:, 0]
        phi_discontinuities = np.unique(np.concatenate([I1_grid, I2[:, 0]]))
        I1_phi_discontinuities = (
            np.searchsorted(I1_grid, phi_discontinuities, side="right") - 1
        )
        I2_discontinuities = (
            np.searchsorted(I2[:, 0], phi_discontinuities, side="right") - 1
        )
        # Construct f(x/phi) and g(x)
        f_phi_approx = np.where(
            I1_phi_discontinuities >= 0,
            I1[np.maximum(I1_phi_discontinuities, 0), 1],
            0.0,
        )
        g_approx = np.where(
            I2_discontinuities >= 0,
            I2[np.maximum(I2_discontinuities, 0), 1],
            0.0,
        )
        # Integrated metric
        J.append(
            np.diff(np.log(phi_discontinuities))
            @ np.abs(f_phi_approx - g_approx)[:-1] ** p_norm
        )
    J = np.array(J)
    # Check that the minimum occurs at a discontinuity
    assert (
        J[len(discontinuities) :].min()
        >= J[: len(discontinuities)].min() - 1e-8
    )
    target = J[: len(discontinuities)].min() ** (1 / p_norm)

    # Check that the metric function computes the same minimum
    metric = get_metric_for_distance_lists(
        distance_list_1.copy(),
        distance_list_2.copy(),
        p_norm=p_norm,
        pieces=3,
        decay=2,
        sigma=0.1,
        atol=1e-8,
        save_params=False,
    )
    np.testing.assert_allclose(metric, target, atol=1e-7)


@pytest.mark.parametrize("p_norm", [1, 2])
@pytest.mark.parametrize(
    "ase_structure_1, ase_structure_2, distance_list_1, distance_list_2",
    [
        (__water_struct__, __bcc_struct__, __water_dl__, __bcc_dl__),
        (__water_struct__, __fcc_struct__, __water_dl__, __fcc_dl__),
        (__bcc_struct__, __fcc_struct__, __bcc_dl__, __fcc_dl__),
        (__water_struct__, __water_struct__, __water_dl__, __water_dl__),
        (__bcc_struct__, __bcc_struct__, __bcc_dl__, __bcc_dl__),
        (__fcc_struct__, __fcc_struct__, __fcc_dl__, __fcc_dl__),
    ],
)
def test_metric_for_structures(
    ase_structure_1,
    ase_structure_2,
    distance_list_1,
    distance_list_2,
    p_norm,
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    # Check that the distance list and structure metric match
    structure_metric = get_metric_for_structures(
        ase_structure_1,
        ase_structure_2,
        bin_decimals=8,
        p_norm=p_norm,
        pieces=3,
        decay=2,
        sigma=0.1,
        atol=1e-8,
        save_params=False,
    )
    dl_metric = get_metric_for_distance_lists(
        distance_list_1,
        distance_list_2,
        p_norm=p_norm,
        pieces=3,
        decay=2,
        sigma=0.1,
        atol=1e-8,
        save_params=False,
    )
    np.testing.assert_allclose(structure_metric, dl_metric, atol=1e-7)


@pytest.mark.parametrize(
    "structure_1, structure_2, matlab_cost",
    [
        # Comparison to costs obtained from the original matlab code
        ("bcc173", "sc177", 0.758231400369993),
        ("bcc173", "hcp90", 0.68752494049077),
        ("bcc173", "dec80", 0.71930861153063),
        ("bcc173", "hcp120", 0.645340077965891),
        ("bcc173", "dec127", 0.621651484500202),
        ("bcc173", "hcp160", 0.633505053346865),
        ("bcc173", "hcp144", 0.629277545155362),
        ("sc177", "hcp90", 0.720624687895789),
        ("sc177", "dec80", 0.7387753364839),
        ("sc177", "hcp120", 0.868801243769892),
        ("sc177", "dec127", 0.628801533780218),
        ("sc177", "hcp160", 0.845875032104027),
        ("sc177", "hcp144", 0.686718121820092),
        ("hcp90", "dec80", 0.154188845198687),
        ("hcp90", "hcp120", 0.276206331443085),
        ("hcp90", "dec127", 0.22108773920071),
        ("hcp90", "hcp160", 0.279075966590022),
        ("hcp90", "hcp144", 0.116434670281988),
        ("dec80", "hcp120", 0.353756195381319),
        ("dec80", "dec127", 0.127275819329813),
        ("dec80", "hcp160", 0.360198594603025),
        ("dec80", "hcp144", 0.213410750204128),
        ("hcp120", "dec127", 0.395612812503558),
        ("hcp120", "hcp160", 0.0587436539695688),
        ("hcp120", "hcp144", 0.217786128006891),
        ("dec127", "hcp160", 0.392720909237591),
        ("dec127", "hcp144", 0.22408491596112),
        ("hcp160", "hcp144", 0.21571715718936),
    ],
)
def test_matlab_comparison(
    structure_1, structure_2, matlab_cost, tmp_path, monkeypatch
):
    distance_list_1 = np.loadtxt(
        Path(__file__).parent
        / "testdata"
        / "matlab_distance_lists"
        / f"{structure_1}.txt"
    )
    distance_list_2 = np.loadtxt(
        Path(__file__).parent
        / "testdata"
        / "matlab_distance_lists"
        / f"{structure_2}.txt"
    )
    monkeypatch.chdir(tmp_path)
    # Matlab code parameters
    p_norm = 1
    pieces = 3
    decay = 2.5
    sigma = 0.04
    for dl_i, dl_j in [
        (distance_list_1, distance_list_2),
        (distance_list_2, distance_list_1),
    ]:
        metric = get_metric_for_distance_lists(
            dl_i,
            dl_j,
            p_norm=p_norm,
            pieces=pieces,
            decay=decay,
            sigma=sigma,
            save_params=False,
        )
        np.testing.assert_allclose(metric, matlab_cost, atol=1e-3)
