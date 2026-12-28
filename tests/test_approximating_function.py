import json

import numpy as np
import pytest
from ase import Atoms
from scipy.integrate import quad
from scipy.optimize import minimize

from diffpy.pairdistancemetric.metric_functions import (  # noqa
    get_approximating_function,
    get_approximating_function_from_distance_list,
    get_approximating_function_from_structure,
    get_approximating_function_parameters_optimized,
)


def _get_approximating_function_parameters(
    p_norm, pieces: int, sigma, maxiter=2500, ftol=1e-8
):
    """Get the amplitudes A_i and interval cutoffs t_i of the constant
    approximating function for a Gaussian of width sigma. This method is
    a longer method that optimizes over both A_i and t_i. The t_i are
    not scaled over sigma, and the optimization is instead done over the
    function e^(-x^2/(2sigma^2)). This tests that our optimizations done
    are consistent with the optimal solution.

    Parameters
    ----------
    p_norm: The Lp norm to minimize the difference between the
            approximating function and Gaussian function over.
    pieces: The number of pieces in the approximating function
            (i ranges from 0, 1, ..., N-1).
    sigma: The width of the target Gaussian function.
    maxiter: The maximum number of iterations to use in the
             SLSQP optimization.
    ftol: The ftol used in the SLSQP optimization.

    Returns
    -------
    params: A dictionary of the parameters A_i and t_i and corresponding
            values. This is of the form {"A0": ..., "A{N-1}": ..., "t0": ...,
            "t{N-1}", ...}.
    """
    # Constraints
    N = pieces
    if N < 1:
        raise ValueError("pieces must be an integer >= 1")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if p_norm < 1:
        raise ValueError("p_norm must be >= 1")

    # Check if number of pieces is integer
    if not isinstance(N, (int, np.integer)):
        raise ValueError("pieces must be an integer")

    def objective(param_list):
        """Compute the Lp norm difference between the piecewise constant
        function and the Gaussian it is approximating.

        Parameters
        ----------
        param_list: The first N parameters are the aplitudes A_i and the
                    last N are the cutoff boundaries t_i of the constant
                    approximating function.

        Returns
        -------
        error: Lp norm discrepancy between the approximating piecewise
               constant function and the Gaussian.
        """
        As = param_list[:N]
        ts = param_list[N:]

        error = 0.0
        left_cutoff = 0.0
        # Error in each non-zero part of the approximating function
        for i in range(N):
            right_cutoff = ts[i]

            error += quad(
                lambda x: abs(As[i] - np.exp(-(x**2) / (2 * sigma**2)))
                ** p_norm,
                left_cutoff,
                right_cutoff,
            )[0]

            left_cutoff = right_cutoff
        # Error in the zero part of the approximating function
        error += quad(
            lambda x: np.exp(-p_norm * x**2 / (2 * sigma**2)),
            left_cutoff,
            np.inf,
        )[0]

        return error

    # Initial guess
    A0 = np.exp(-np.arange(N) / 2)
    t0 = sigma * np.sqrt(2 * np.arange(1, N + 1))
    params0 = np.concatenate([A0, t0])

    # Amplitudes are nonnegative, intervals are non-zero
    bounds = [(0, 1)] * N + [(ftol, None)] * N

    # Constrain t_{i+1} >= t_i
    constraints = [
        {"type": "ineq", "fun": lambda param_list: np.diff(param_list[N:])}
    ]

    # Solve
    result = minimize(
        objective,
        params0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": maxiter, "ftol": ftol},
    )
    if not result.success:
        raise RuntimeError(result.message)
    As_opt = result.x[:N]
    ts_opt = result.x[N:]

    # Get parameter dictionary
    params = {
        **{f"A{i}": a for i, a in enumerate(As_opt[:N])},
        **{f"t{i}": t for i, t in enumerate(ts_opt[:N])},
    }

    return params


# Tests approximating function parameters match the ones from the paper...
# ...and test the optimized approximating function method...
# ...(ts computed from As) matches the parameters produced by the...
# ...original method (As and ts both optimized).
def test_getting_approximating_function_parameters():
    # Known result from Ran's Matlab code
    L1_norm_target = {
        "A0": 0.9320,
        "t0": 0.7502,
        "A1": 0.5774,
        "t1": 1.3459,
        "A2": 0.2312,
        "t2": 2.0776,
    }
    L1_norm_params_optimized = get_approximating_function_parameters_optimized(
        p_norm=1, pieces=3, sigma=1
    )
    assert L1_norm_target.keys() == L1_norm_params_optimized.keys()
    assert all(
        np.isclose(L1_norm_target[k], L1_norm_params_optimized[k], atol=1e-3)
        for k in L1_norm_target
    )

    for p_norm in [1, 2, 10]:
        for pieces in [1, 2, 3]:
            for sigma in [1, np.e]:
                # Test the optimized method with half the parameters gives...
                # ...the same result
                params = _get_approximating_function_parameters(
                    p_norm=p_norm, pieces=pieces, sigma=sigma, ftol=1e-50
                )
                params_optimized = (
                    get_approximating_function_parameters_optimized(
                        p_norm=p_norm, pieces=pieces, sigma=sigma, ftol=1e-50
                    )
                )
                assert params.keys() == params_optimized.keys()
                assert all(
                    np.isclose(params[k], params_optimized[k], atol=1e-3)
                    for k in params
                )

    # Test the scaling of cutoffs t_i with sigma
    for p_norm in [1, 2]:
        for pieces in [1, 3, 5]:
            unscaled = get_approximating_function_parameters_optimized(
                p_norm=p_norm, pieces=pieces, sigma=1
            )
            for sigma in [np.e, np.pi, 10, 100]:
                scaled = get_approximating_function_parameters_optimized(
                    p_norm=p_norm, pieces=pieces, sigma=sigma
                )
                for i in range(pieces):
                    assert np.isclose(unscaled[f"A{i}"], scaled[f"A{i}"])
                    assert np.isclose(
                        sigma * unscaled[f"t{i}"], scaled[f"t{i}"]
                    )

    # Test that errors are thrown when p_norm<1, sigma<=0, pieces<1...
    # ...or pieces is not integer
    with pytest.raises(ValueError):
        get_approximating_function_parameters_optimized(
            p_norm=0, pieces=1, sigma=0.1
        )
    with pytest.raises(ValueError):
        get_approximating_function_parameters_optimized(
            p_norm=1, pieces=1, sigma=0
        )
    with pytest.raises(ValueError):
        get_approximating_function_parameters_optimized(
            p_norm=1, pieces=0, sigma=0.1
        )
    with pytest.raises(ValueError):
        get_approximating_function_parameters_optimized(
            p_norm=1, pieces=1.1, sigma=0.1
        )


# Test that the approximating function is computed...
# ...correctly from a distance list...
# ...comparing to what we expect analytically...
# ...tuples are the distance list, the decay parameter tau,...
# ...and the target, analytically computed, distance list.
af_cases = [
    # Case 1: empty list
    (
        np.empty((0, 2)),
        0,
        np.empty((0, 2)),
    ),
    # Case 2: peak at r=5, multiplicity 2
    (
        np.array([[5.0, 2.0]]),
        0,
        [[4.0, 1.0], [4.5, 2.0], [5.5, 1.0], [6.0, 0.0]],
    ),
    # Case 3: peak at r=5, multiplicity 2, decay parameter 1
    (
        np.array([[5.0, 2.0]]),
        1,
        [[4.0, 0.2], [4.5, 0.4], [5.5, 0.2], [6.0, 0.0]],
    ),
    # Case 4: (overlapping) peaks at rs=[5,6,7]...
    # ...with multiplicities ms=[1,2,1]
    (
        np.array([[5.0, 1.0], [6.0, 2.0], [7.0, 1.0]]),
        0,
        [
            [4.0, 0.5],
            [4.5, 1.0],
            [4.8, 2.0],
            [5.4, 3.0],
            [5.5, 2.5],
            [5.6, 3.0],
            [6.0, 2.5],
            [6.3, 3.0],
            [6.6, 2.0],
            [7.2, 1.0],
            [7.7, 0.5],
            [8.4, 0.0],
        ],
    ),
]


@pytest.mark.parametrize("distance_list, decay, target", af_cases)
def test_getting_approximating_function(distance_list, decay, target):
    af_params = {"A0": 1.0, "A1": 0.5, "t0": 0.1, "t1": 0.2}
    f = get_approximating_function(
        distance_list, af_params=af_params, decay=decay, p_norm=1
    )
    np.testing.assert_allclose(f, target, atol=1e-3)


# Test the computed parameters are saved in a file correctly.
def test_saving_params(tmp_path, monkeypatch):
    p_norms = [1, 2]

    monkeypatch.chdir(tmp_path)
    json_path = tmp_path / "approximating_function_params.json"
    json_path.write_text("{}")

    for idx, p_norm in enumerate(p_norms):
        get_approximating_function_from_distance_list(
            np.array([[1.0, 2.0], [1.633, 1.0]]),
            p_norm=p_norm,
            pieces=3,
            decay=0,
            sigma=1,
            save_params=True,
        )
        approximating_function_params = json.loads(json_path.read_text())
        assert len(approximating_function_params) == idx + 1
        for entry, p_norm_saved in zip(approximating_function_params, p_norms):
            assert entry["keys"] == {
                "p_norm": p_norm_saved,
                "pieces": 3,
                "decay": 0,
                "sigma": 1,
            }
            assert entry["params"] == pytest.approx(
                get_approximating_function_parameters_optimized(
                    p_norm_saved, 3, 1, 2500, 1e-8
                )
            )


@pytest.mark.parametrize("p_norm", [1, 2])
@pytest.mark.parametrize(
    # Test that the approximating function is computed...
    # ...correctly from a distance list in the user-facing function...
    # ...`get_approximating_function_from_distance_list()`...
    # ...comparing to what we expect in the already-tested...
    # ...`get_approximating_function()`.
    "distance_list",
    [
        # Case 1: water with 109.5 degree bond angle
        np.array([[1, 2], [2 * np.sin(np.radians(109.5) / 2), 1]]),
        # Case 2: water with 65 degree bond angle (to test overlapping peaks)
        np.array([[1.0, 2.0], [2 * np.sin(np.radians(65) / 2), 1.0]]),
        # Case 3: BCC cube
        np.array(
            [[np.sqrt(3) / 2, 8], [1, 12], [np.sqrt(2), 12], [np.sqrt(3), 4]]
        ),
        # Case 4: FCC cube
        np.array(
            [
                [np.sqrt(2) / 2, 36],
                [1, 15],
                [np.sqrt(6) / 2, 24],
                [np.sqrt(2), 12],
                [np.sqrt(3), 4],
            ]
        ),
    ],
)
def test_getting_f_approx_from_distance_list(
    p_norm, distance_list, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    pieces = 3
    sigma = 0.1
    params = get_approximating_function_parameters_optimized(
        p_norm, pieces, sigma
    )
    As = np.array([params[f"A{i}"] for i in range(pieces)])
    ts = np.array([params[f"t{i}"] for i in range(pieces)])
    rs, ms = distance_list.T

    # Build f_approx directly by applying the staircase function to each peak
    x_breaks = np.sort(
        np.outer(np.concatenate([1 - ts[::-1], 1 + ts]), rs).ravel()
    )
    x_centers = (x_breaks[:-1] + x_breaks[1:]) / 2
    y_unscaled = np.abs(x_centers[:, None] / rs - 1)
    y_scaled = np.select(
        [y_unscaled < ts[i] for i in range(pieces)], As, default=0.0
    )
    target = np.column_stack([x_breaks, np.append(y_scaled @ ms, 0.0)])

    f_approx = get_approximating_function_from_distance_list(
        distance_list, p_norm=p_norm, pieces=3, decay=0, sigma=0.1
    )
    np.testing.assert_allclose(f_approx, target, atol=1e-8)


@pytest.mark.parametrize("p_norm", [1, 2])
@pytest.mark.parametrize(
    # Check the approximating function obtained from the structure...
    # ...matches the one computed from the distance list.
    "ase_structure, distance_list",
    [
        # Case 1: H2O with 109.5 degree angle
        (
            Atoms(
                "H2O",
                positions=[
                    [0, 0, 0],
                    [1, 0, 0],
                    [np.cos(np.radians(109.5)), np.sin(np.radians(109.5)), 0],
                ],
            ),
            np.array([[1, 2], [2 * np.sin(np.radians(109.5) / 2), 1]]),
        ),
        # Case 2: H2O with 65 degree angle
        (
            Atoms(
                "H2O",
                positions=[
                    [0, 0, 0],
                    [1, 0, 0],
                    [np.cos(np.radians(65)), np.sin(np.radians(65)), 0],
                ],
            ),
            np.array([[1.0, 2.0], [2 * np.sin(np.radians(65) / 2), 1.0]]),
        ),
        # Case 3: BCC cube
        (
            Atoms(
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
            ),
            np.array(
                [
                    [np.sqrt(3) / 2, 8],
                    [1, 12],
                    [np.sqrt(2), 12],
                    [np.sqrt(3), 4],
                ]
            ),
        ),
        # Case 4: FCC cube
        (
            Atoms(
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
            ),
            np.array(
                [
                    [np.sqrt(2) / 2, 36],
                    [1, 15],
                    [np.sqrt(6) / 2, 24],
                    [np.sqrt(2), 12],
                    [np.sqrt(3), 4],
                ]
            ),
        ),
    ],
)
def test_getting_f_approx_from_structure(
    p_norm, ase_structure, distance_list, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    from_structure = get_approximating_function_from_structure(
        ase_structure,
        bin_decimals=8,
        p_norm=p_norm,
        pieces=3,
        decay=0,
        sigma=0.1,
    )
    from_list = get_approximating_function_from_distance_list(
        distance_list, p_norm=p_norm, pieces=3, decay=0, sigma=0.1
    )
    np.testing.assert_allclose(from_structure, from_list, atol=1e-8)
