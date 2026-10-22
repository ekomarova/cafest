"""cafest: frequency-shift estimation from the cross-ambiguity function."""

from .core.api import Result, estimate  # noqa: F401
from .core.api import methods as list_methods  # noqa: F401
from .core.buildinfo import CONTRACT_VERSION, build_info, run_metadata  # noqa: F401
from .core.grid import GridSpec  # noqa: F401
from . import methods as _methods  # noqa: F401  (registers all methods)

__version__ = "0.1.0"
