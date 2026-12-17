#!/usr/bin/env python
##############################################################################
#
# (c) 2026 Contributors to diffpy.pairdistancemetric.
# All rights reserved.
#
# File coded by: Ran Gu, Andrew Yang and Contributors to the program.
#
# See GitHub contributions for a more detailed list of contributors.
# https://github.com/diffpy/diffpy.pairdistancemetric/graphs/contributors
#
# See LICENSE.rst for license information.
#
##############################################################################
"""Functions to compute and compare the distance list metric."""

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.spatial.distance import pdist


def get_approximating_function_parameters_optimized(
    p_norm, pieces: int, sigma, maxiter=2500, ftol=1e-8
):
    """Get the amplitudes A_i and interval cutoffs t_i of the constant
    approximating function for a Gaussian of width sigma. Optimization
    is only done over t_i as A_i can be obtained directly from t_i.
    Sigma scaling.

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

    def objective(ts):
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
        # Compute the A_i from t_i
        As = np.zeros(N)
        As[-1] = 2 * np.exp(-ts[-1] ** 2 / 2)

        for i in range(N - 2, -1, -1):
            As[i] = 2 * np.exp(-ts[i] ** 2 / 2) - As[i + 1]

        error = 0.0
        left_cutoff = 0.0
        # Error in each non-zero part of the approximating function
        for i in range(N):
            right_cutoff = ts[i]

            error += quad(
                lambda x: abs(As[i] - np.exp(-(x**2) / 2)) ** p_norm,
                left_cutoff,
                right_cutoff,
            )[0]

            left_cutoff = right_cutoff
        # Error in the zero part of the approximating function
        error += quad(
            lambda x: np.exp(-p_norm * x**2 / 2), left_cutoff, np.inf
        )[0]

        return error

    # Initial guess
    t0 = np.sqrt(2 * np.arange(1, N + 1))

    # Amplitudes are nonnegative, intervals are non-zero
    bounds = [(1e-8, None)] * N

    # Constrain t_{i+1} >= t_i
    constraints = [{"type": "ineq", "fun": lambda ts: np.diff(ts)}]

    # Solve
    result = minimize(
        objective,
        t0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": maxiter, "ftol": ftol},
    )
    if not result.success:
        raise RuntimeError(result.message)
    ts_opt = result.x
    As_opt = np.zeros(N)
    As_opt[-1] = 2 * np.exp(-ts_opt[-1] ** 2 / 2)
    for i in range(N - 2, -1, -1):
        As_opt[i] = 2 * np.exp(-ts_opt[i] ** 2 / 2) - As_opt[i + 1]
    # Scale t_i by sigma
    ts_opt = sigma * result.x

    # Get parameter dictionary
    params = {
        **{f"A{i}": a for i, a in enumerate(As_opt[:N])},
        **{f"t{i}": t for i, t in enumerate(ts_opt[:N])},
    }

    return params


def get_approximating_function(distance_list, af_params, decay, p_norm):
    """Given parameters for the approximating function at distance r=1,
    compute the full approximating function for the distance list.

    Parameters
    ----------
    distance_list: Two-column array of peak positions rs and
                   magnitudes ms.
    af_params: Dictionary of the parameters A_i and t_i given by
               get_approximating_function_parameters_optimized().
    decay: Weights the peak magnitudes by ms/rs^decay.
    p_norm: The Lp norm to normalize the magnitudes ms by.

    Returns
    -------
    f_approx: Two-column array of the discontinuities of the
              approximating function and the values it takes.
    """
    rs = distance_list[:, 0]
    ms = distance_list[:, 1]

    # Reweight and normalize multiplicities
    ms = ms / rs**decay

    # Construct the approximating function
    N = len(af_params.keys()) // 2
    As = np.array([af_params[f"A{i}"] for i in range(N)])
    ts = np.array([af_params[f"t{i}"] for i in range(N)])

    x_breaks = np.outer(np.concatenate([1.0 - ts[::-1], 1.0 + ts]), rs).ravel(
        order="F"
    )
    df_approx = np.outer(
        np.concatenate(
            [np.diff(As[::-1], prepend=0.0), np.diff(As, append=0.0)]
        ),
        ms,
    ).ravel(order="F")

    idx_sorted = np.argsort(x_breaks, kind="stable")
    f_approx = np.column_stack(
        [x_breaks[idx_sorted], np.cumsum(df_approx[idx_sorted])]
    )

    # Fix floating point errors
    f_approx[-1:, 1] = 0
    f_approx = np.maximum(f_approx, 0)
    return f_approx


# FIXME: Needs tests...
def get_approximating_function_from_distance_list(
    distance_list,
    p_norm=1,
    pieces=3,
    decay=2,
    sigma=1,
    save_params=False,
    maxiter=2500,
    rtol=1e-6,
    atol=1e-8,
):
    """Compute the full approximating function for the distance list.
    Each entry in the distance list is converted to a Gaussian, which is
    then approximated as a piecewise constant function.

    Parameters
    ----------
    distance_list: Two-column array of peak positions rs and
                   magnitudes ms.
    p_norm: The Lp norm the minimization for the approximating function
            is done over. Default 1.
    pieces: The number of pieces N is related to the number of
            discontinuities (2N) allowed in the approximating function.
            Default 3.
    decay: Weights the peak magnitudes by ms/rs^decay. Default 2.
    sigma: The width of the target Gaussian function at r=1. Default 1.
    save_params: Boolean flag for saving the computed approximating
                 function parameters. Default False.
    maxiter: The maximum number of iterations to use in the minimization.
             Default 2500.
    rtol: The relative tolerance for convergence. Default 1e-6.
    atol: The absolute tolerance for convergence. Default 1e-8.

    Returns
    -------
    f_approx: Two-column array of the discontinuities of the
              approximating function and the values it takes.
    """
    key_order = ["p_norm", "pieces", "decay", "sigma"]
    pieces = round_to_int(pieces, "pieces")

    params = None

    json_file_name = "saved_params.json"
    json_path = Path(json_file_name)
    json_path.touch(exist_ok=True)
    if json_path.stat().st_size == 0:
        json_path.write_text("{}")
    with open(json_file_name) as fh:
        d_json = json.load(fh)

        query = [p_norm, pieces, decay, sigma]
        match = next(
            (
                entry["params"]
                for entry in d_json
                if np.allclose(
                    [entry["keys"][key] for key in key_order],
                    query,
                    rtol=rtol,
                    atol=atol,
                )
            ),
            None,
        )

    if match is not None:
        params = match
    else:
        params = get_approximating_function_parameters_optimized(
            p_norm, pieces, sigma, maxiter, atol
        )

        if save_params:
            new_entry = [
                {"keys": {dict(zip(key_order, query))}, "params": params}
            ]
            d_json.update(new_entry)
            with open("saved_params.json", "w") as wf:
                json.dump(d_json, wf, indent=2)

    f_approx = get_approximating_function(
        distance_list, af_params=params, decay=decay, p_norm=p_norm
    )
    return f_approx


# FIXME: Needs tests...
def get_approximating_function_from_structure(
    ase_structure,
    bin_decimals=3,
    p_norm=1,
    pieces=3,
    decay=2,
    sigma=1,
    save_params=False,
    maxiter=2500,
    rtol=1e-6,
    atol=1e-8,
):
    """Compute the full approximating function for the structure.

    Each pair distance in the structure is converted to a Gaussian, which is
    then approximated as a piecewise constant function.

    Parameters
    ----------
    ase_structure: An Atoms object from the Atomic Simulation Environment
                   (ASE) package.
    bin_decimals: Distances separated by less than bin_decimals in the
                  structure are grouped in the same bin of distances.
                  Default 3 (i.e. 0.001).
    p_norm: The Lp norm the minimization for the approximating function
            is done over. Default 1.
    pieces: The number of pieces N is related to the number of
            discontinuities (2N) allowed in the approximating function.
            Default 3.
    decay: Weights the peak magnitudes by ms/rs^decay. Default 2.
    sigma: The width of the target Gaussian function at r=1. Default 1.
    save_params: Boolean flag for saving the computed approximating
                 function parameters. Default False.
    maxiter: The maximum number of iterations to use in the minimization.
             Default 2500.
    rtol: The relative tolerance for convergence. Default 1e-6.
    atol: The absolute tolerance for convergence. Default 1e-8.

    Returns
    -------
    f_approx: Two-column array of the discontinuities of the
              approximating function and the values it takes.
    """
    distance_list = get_distance_list_from_structure(
        ase_structure, bin_decimals
    )
    f_approx = get_approximating_function_from_distance_list(
        distance_list,
        p_norm=p_norm,
        pieces=pieces,
        decay=decay,
        sigma=sigma,
        save_params=save_params,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )
    return f_approx


# FIXME: Needs tests...
def get_metric_for_distance_lists(
    distance_list_1,
    distance_list_2,
    p_norm=1,
    pieces=3,
    decay=2,
    sigma=1,
    save_params=True,
    maxiter=2500,
    rtol=1e-6,
    atol=1e-8,
):
    """Compute distance list metric between the two distance lists.

    Parameters
    ----------
    distance_list_1: Two-column array of peak positions rs and
                     magnitudes ms.
    distance_list_2: Two-column array of peak positions rs and
                     magnitudes ms.
    p_norm: The Lp norm the distance list metric is computed in.
            The approximating function is also minimized using this norm.
            Default 1.
    pieces: The number of pieces N is related to the number of
            discontinuities (2N) allowed in the approximating function.
            Default 3.
    decay: Weights the peak magnitudes by ms/rs^decay. Default 2.
    sigma: The width of the target Gaussian function for the approximating
           function at r=1. Default 1.
    save_params: Boolean flag for saving the computed approximating
                 function parameters. Default False.
    maxiter: The maximum number of iterations to use in the minimization.
             Default 2500.
    rtol: The relative tolerance for convergence. Default 1e-6.
    atol: The absolute tolerance for convergence. Default 1e-8.

    Returns
    -------
    f_approx: Two-column array of the discontinuities of the
              approximating function and the values it takes.
    """
    f_approx_1 = get_approximating_function_from_distance_list(
        distance_list_1,
        p_norm=p_norm,
        pieces=pieces,
        decay=decay,
        sigma=sigma,
        save_params=save_params,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )
    f_approx_2 = get_approximating_function_from_distance_list(
        distance_list_2,
        p_norm=p_norm,
        pieces=pieces,
        decay=decay,
        sigma=sigma,
        save_params=save_params,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )

    # Get normalized integrand
    I1 = get_normalized_integrand(f_approx_1, p_norm)
    I2 = get_normalized_integrand(f_approx_2, p_norm)

    n1 = len(f_approx_1)
    n2 = len(f_approx_2)

    # S_\Phi is the discontinuity matrix and \Phi the flattened list
    log_SPhi = np.log(I1[:, 0])[None, :] - np.log(I2[::-1, 0])[:, None]
    idx_SPhi = np.argsort(log_SPhi.ravel(order="F"), kind="stable")
    log_Phi = log_SPhi.ravel(order="F")[idx_SPhi]

    # C vector weights contributions at each discontinuity
    Cright = np.tile(np.append(I1[::-1, 1], 0)[:, None], (1, n2 + 1))
    Cleft = np.tile(np.insert(I2[:, 1], 0, 0)[None, :], (n1 + 1, 1))
    C = np.diff(np.diff(np.abs(Cright - Cleft) ** p_norm, axis=1), axis=0)

    # Minimization of metric done at each discontinity
    J = np.cumsum(C.ravel(order="F")[idx_SPhi])
    Jmin = np.cumsum(np.concatenate([[2], J[:-1] * np.diff(log_Phi)])).min()
    metric = Jmin ** (1 / p_norm)
    return metric


# FIXME: Needs tests...
def get_metric_for_structures(
    ase_structure_1,
    ase_structure_2,
    bin_decimals=3,
    p_norm=1,
    pieces=3,
    decay=2,
    sigma=1,
    save_params=True,
    maxiter=2500,
    rtol=1e-6,
    atol=1e-8,
):
    """Compute distance list metric between the two distance lists.

    Parameters
    ----------
    ase_structure_1: An Atoms object from the Atomic Simulation Environment
                     (ASE) package.
    ase_structure_2: An Atoms object from the Atomic Simulation Environment
                     (ASE) package.
    bin_decimals: Distances separated by less than bin_decimals in the
                  structure are grouped in the same bin of distances.
                  Default 3 (i.e. 0.001).
    p_norm: The Lp norm the distance list metric is computed in.
            The approximating function is also minimized using this norm.
            Default 1.
    pieces: The number of pieces N is related to the number of
            discontinuities (2N) allowed in the approximating function.
            Default 3.
    decay: Weights the peak magnitudes by ms/rs^decay. Default 2.
    sigma: The width of the target Gaussian function for the approximating
           function at r=1. Default 1.
    save_params: Boolean flag for saving the computed approximating
                 function parameters. Default False.
    maxiter: The maximum number of iterations to use in the minimization.
             Default 2500.
    rtol: The relative tolerance for convergence. Default 1e-6.
    atol: The absolute tolerance for convergence. Default 1e-8.

    Returns
    -------
    f_approx: Two-column array of the discontinuities of the
              approximating function and the values it takes.
    """
    distance_list_1 = get_distance_list_from_structure(
        ase_structure_1, bin_decimals
    )
    distance_list_2 = get_distance_list_from_structure(
        ase_structure_2, bin_decimals
    )
    metric = get_metric_for_distance_lists(
        distance_list_1,
        distance_list_2,
        p_norm=p_norm,
        pieces=pieces,
        decay=decay,
        sigma=sigma,
        save_params=save_params,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
    )
    return metric


# FIXME: Needs tests...
def get_distance_list_from_structure(ase_structure, bin_decimals):
    """

    Parameters
    ----------
    ase_structure: An Atoms object from the Atomic Simulation Environment
                   (ASE) package.
    bin_decimals: Distances separated by less than bin_decimals in the
                  structure are grouped in the same bin of distances.
                  Default 3 (i.e. 0.001).

    Returns
    -------
    distance_list: Two-column array of peak positions rs and
                   magnitudes ms.
    """
    rs, ms = np.unique(
        np.round(pdist(ase_structure.get_positions()), bin_decimals),
        return_counts=True,
    )
    distance_list = np.column_stack([rs, ms])
    return distance_list


# FIXME: Needs tests...
def get_normalized_integrand(f_approx, p_norm):
    """Normalize the integrand f_approx(r)/r^(1/p) so its Lp norm is 1.

    Parameters
    ----------
    f_approx: The approximating function f_approx(r) as a two-column list
              of its discontinuities r and values taken (on right).
    p_norm: The Lp norm the normalization is taken over.

    Returns
    -------
    I_normed: The normalized integrand.
    """
    I_normed = f_approx.copy()
    I_normed[:, 1] = I_normed[:, 1] / (
        np.diff(np.log(I_normed[:, 0])) @ I_normed[:-1, 1] ** p_norm
    ) ** (1 / p_norm)
    return I_normed


# FIXME: Needs tests...
def round_to_int(param, param_name):
    param_rounded = int(np.rint(param))
    if param != param_rounded:
        warnings.warn(
            f"{param_name}={param} is not an integer; "
            f"rounded to {param_rounded}",
            stacklevel=2,
        )
    return param_rounded
