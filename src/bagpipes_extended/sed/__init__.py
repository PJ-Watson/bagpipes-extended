"""
A subpackage for spatially-resolved SED fitting.
"""

_SFH_DERIVED_VARS = (
    "stellar_mass",
    "formed_mass",
    "sfr",
    "ssfr",
    "nsfr",
    "mass_weighted_age",
    "tform",
    "tquench",
)
_SFH_DERIVED_SET = set(_SFH_DERIVED_VARS)
_DERIVED_VAR_TO_IDX = {name: i for i, name in enumerate(_SFH_DERIVED_VARS)}

_VALID_PHOT_UNITS = ("ergscma", "mujy")
