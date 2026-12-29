"""
Setup Cython modules.
"""

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    """Apply compiler-specific optimisation flags when building extensions."""

    def build_extensions(self) -> None:
        """Select MSVC or GCC/Clang optimisation flags for each extension."""
        opt_flags = ["/O2"] if self.compiler.compiler_type == "msvc" else ["-O3"]
        for ext in self.extensions:
            for flag in opt_flags:
                if flag not in ext.extra_compile_args:
                    ext.extra_compile_args.append(flag)
        super().build_extensions()


ext_kwargs = {
    "include_dirs": [numpy.get_include(), "src/bagpipes_extended/c_utils"],
    "define_macros": [
        ("_USE_MATH_DEFINES", "1"),
        ("NPY_NO_DEPRECATED_API", "NPY_2_0_API_VERSION"),
    ],
}
extensions = [
    Extension(
        "bagpipes_extended.c_utils.array_ops",
        sources=["src/bagpipes_extended/c_utils/array_ops.pyx"],
        **ext_kwargs,
    ),
]
extensions = cythonize(
    extensions,
    language_level=3,
)
setup(ext_modules=extensions, cmdclass={"build_ext": BuildExt})
