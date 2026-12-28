import warnings

import numpy as np
import pytest
from ase import Atoms

from diffpy.pairdistancemetric.metric_functions import (  # noqa
    get_distance_list_from_structure,
    get_normalized_integrand,
    round_to_int,
)


@pytest.mark.parametrize(
    # Check the distance list is computed from structure properly
    "elements, positions, target",
    [
        # Case 1: no atoms, no distance list
        ([], np.empty((0, 3)), np.empty((0, 2))),
        # Case 2: water with 109.5 degree bond angle and...
        # ... 1 (Angstrom) separation, two separated peaks
        (
            "H2O",
            [
                [0, 0, 0],
                [1, 0, 0],
                [np.cos(np.radians(109.5)), np.sin(np.radians(109.5)), 0],
            ],
            [[1.0, 2], [2 * np.sin(np.radians(109.5) / 2), 1]],
        ),
        # Case 3: water with 109.5 degree bond angle and...
        # ...1.0001 and 0.9999 (Angstrom) separation...
        # ...setting decimals=3 should bin them together, two peaks
        (
            "H2O",
            [
                [0, 0, 0],
                [1.0001, 0, 0],
                [
                    0.9999 * np.cos(np.radians(109.5)),
                    0.9999 * np.sin(np.radians(109.5)),
                    0,
                ],
            ],
            [[1.0, 2], [2 * np.sin(np.radians(109.5) / 2), 1]],
        ),
    ],
)
def test_get_distance_list_from_structure(elements, positions, target):
    atoms = Atoms(elements, positions=positions)
    np.testing.assert_allclose(
        get_distance_list_from_structure(atoms, bin_decimals=3),
        target,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    # Check the integrand (quantity compared in the metric)...
    # ...is normalized correctly per the Lp norm desired.
    "f_approx, p_norm, target",
    [
        # Case 1: L1 with discontinuities at e^0, e^1, e^2 (dlogx=1,1)...
        # ...normalization is just the L1 norm
        (
            np.column_stack([np.exp([0, 1, 2]), [3, 4, 0]]),
            1,
            [3 / 7, 4 / 7, 0],
        ),
        # Case 2: L2 with discontinuities at e^0, e^1, e^2 (dlogx=1,1)...
        # ...normalization is just the L2 norm
        (np.column_stack([np.exp([0, 1, 2]), [3, 4, 0]]), 2, [0.6, 0.8, 0]),
        # Case 3: L1 with discontinuities at e^0, e^1, e^3 (dlogx=1,2)...
        # ...and f_approx magnitudes of 3, 4, 0...
        # ...L1 norm is 3*1+4*2=11
        (
            np.column_stack([np.exp([0, 1, 3]), [3, 4, 0]]),
            1,
            [3 / 11, 4 / 11, 0],
        ),
        # Case 4: L2 with discontinuities at e^0, e^1, e^3 (dlogx=1,2)...
        # ...and f_approx magnitudes of 3, 4, 0...
        # ...L2 norm is sqrt(3^2*1+4^2*2)=sqrt(41)
        (
            np.column_stack([np.exp([0, 1, 3]), [3, 4, 0]]),
            2,
            [3 / np.sqrt(41), 4 / np.sqrt(41), 0],
        ),
    ],
)
def test_get_normalized_integrand(f_approx, p_norm, target):
    original = f_approx.copy()
    normed = get_normalized_integrand(f_approx, p_norm)
    # Abscissa unchanged
    np.testing.assert_allclose(normed[:, 0], original[:, 0])
    # Ordinate scaled
    np.testing.assert_allclose(normed[:, 1], target)
    np.testing.assert_array_equal(f_approx, original)  # input not modified


@pytest.mark.parametrize(
    # Test helper function to round to integer
    "param, target, warning_flag",
    [
        # Case 1: integer, no rounding
        (1, 1, False),
        # Case 2: integer, no rounding
        (1.0, 1, False),
        # Case 3: round down
        (1.1, 1, True),
        # Case 4: round up
        (1.6, 2, True),
    ],
)
def test_round_to_int(param, target, warning_flag):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = round_to_int(param, "param")
    assert result == target and isinstance(result, int)
    assert (len(caught) == 1) == warning_flag

    # Check content of warning message
    if warning_flag:
        with pytest.warns(
            UserWarning,
            match=f"param={param} is not an integer; rounded to {target}",
        ):
            round_to_int(param, "param")
