"""
Model atlas generation and fast Bayesian grid fitting for `bagpipes`.
"""

from bagpipes_extended.atlas.fitter import AtlasFitter, inspect_atlas
from bagpipes_extended.atlas.generator import AtlasGenerator

__all__ = ["AtlasGenerator", "AtlasFitter", "inspect_atlas"]
