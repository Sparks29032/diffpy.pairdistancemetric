import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize

from diffpy.pairdistancemetric.metric_functions import (  # noqa
    get_approximating_function,
    get_approximating_function_parameters_optimized,
)


def __get_approximating_function_parameters__(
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
                # Test the optimized method with half the parameters gives
                # the same result
                params = __get_approximating_function_parameters__(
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

    # Test that errors are thrown when p_norm<1, sigma<=0, pieces<1,
    # or pieces is not integer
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


get_af_cases = {
    "empty": (
        np.empty((0, 2)),
        0,
        np.empty((0, 2)),
    ),
    "peak at r=5, m=2": (
        np.array([[5.0, 2.0]]),
        0,
        [[4.0, 1.0], [4.5, 2.0], [5.5, 1.0], [6.0, 0.0]],
    ),
    "peak at r=5, m=2 with decay=1": (
        np.array([[5.0, 2.0]]),
        1,
        [[4.0, 0.2], [4.5, 0.4], [5.5, 0.2], [6.0, 0.0]],
    ),
    "(overlapping) peaks at rs=[5,6,7] with magnitude ms=[1,2,1]": (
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
}


@pytest.mark.parametrize("distance_list, decay, target", get_af_cases.values())
def test_getting_approximating_function(distance_list, decay, target):
    af_params = {"A0": 1.0, "A1": 0.5, "t0": 0.1, "t1": 0.2}
    f = get_approximating_function(
        distance_list, af_params=af_params, decay=decay, p_norm=1
    )
    np.testing.assert_allclose(f, target, atol=1e-3)
