"""
Various functions written in C/Cython to improve performance.
"""

from bagpipes_extended.c_utils.array_ops import (
    calc_linear_stats,
    calc_scaling_and_chisq,
)

__all__ = ["calc_linear_stats", "calc_scaling_and_chisq"]
