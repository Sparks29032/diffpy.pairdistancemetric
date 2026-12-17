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
"""A distance metric between two distance lists between pairs of point-
sets."""

from diffpy.pairdistancemetric.metric_functions import (  # noqa
    get_approximating_function,
    get_approximating_function_from_distance_list,
    get_approximating_function_from_structure,
    get_approximating_function_parameters_optimized,
    get_metric_for_distance_lists,
    get_metric_for_structures,
)

# package version
from diffpy.pairdistancemetric.version import __version__  # noqa

# silence the pyflakes syntax checker
assert __version__ or True

# End of file
