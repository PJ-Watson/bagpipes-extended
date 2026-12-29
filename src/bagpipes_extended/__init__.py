"""
A set of extensions for the `bagpipes` code (Carnall+18).
"""

import importlib
from typing import TYPE_CHECKING

from ._version import __version__, __version_tuple__

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "AtlasFitter": ("bagpipes_extended.atlas.fitter", "AtlasFitter"),
    "AtlasGenerator": ("bagpipes_extended.atlas.generator", "AtlasGenerator"),
    "inspect_atlas": ("bagpipes_extended.atlas.fitter", "inspect_atlas"),
    "BagpipesSpecGenerator": ("bagpipes_extended.specgen", "BagpipesSpecGenerator"),
    "ExtendedModelGalaxy": ("bagpipes_extended.specgen", "ExtendedModelGalaxy"),
    "ExtendedSFH": ("bagpipes_extended.specgen", "ExtendedSFH"),
    "air_to_vac": ("bagpipes_extended.specgen", "air_to_vac"),
    "ExtendedFitCatalogue": ("bagpipes_extended.catalogue", "ExtendedFitCatalogue"),
    "compute_contvz_bin_edges": ("bagpipes_extended.sfh", "compute_contvz_bin_edges"),
    "contvz": ("bagpipes_extended.sfh", "contvz"),
    "register_contvz": ("bagpipes_extended.sfh", "register_contvz"),
    "register_derived_quantities": (
        "bagpipes_extended.sfh",
        "register_derived_quantities",
    ),
    "register_extensions": ("bagpipes_extended.extensions", "register_extensions"),
    "mujy_summary_plot": ("bagpipes_extended.plotting", "mujy_summary_plot"),
    "setup_aanda_style": ("bagpipes_extended.plotting", "setup_aanda_style"),
    "load_photom_bagpipes": ("bagpipes_extended.io", "load_photom_bagpipes"),
    "load_lines_bagpipes": ("bagpipes_extended.io", "load_lines_bagpipes"),
    "generate_fit_params": ("bagpipes_extended.presets", "generate_fit_params"),
}

__all__ = [
    "__version__",
    "__version_tuple__",
    *_LAZY_IMPORTS.keys(),
]

if TYPE_CHECKING:
    from bagpipes_extended.atlas.fitter import AtlasFitter, inspect_atlas
    from bagpipes_extended.atlas.generator import AtlasGenerator
    from bagpipes_extended.catalogue import ExtendedFitCatalogue
    from bagpipes_extended.extensions import register_extensions
    from bagpipes_extended.io import load_lines_bagpipes, load_photom_bagpipes
    from bagpipes_extended.plotting import mujy_summary_plot, setup_aanda_style
    from bagpipes_extended.presets import generate_fit_params
    from bagpipes_extended.sfh import (
        compute_contvz_bin_edges,
        contvz,
        register_contvz,
        register_derived_quantities,
    )
    from bagpipes_extended.specgen import (
        BagpipesSpecGenerator,
        ExtendedModelGalaxy,
        ExtendedSFH,
        air_to_vac,
    )


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
