"""Ultra-RNA-MSA: Unified RNA MSA orchestrator replacing Perl rMSA.pl."""

__version__ = "0.1.0"

from .config import AutoConfig, DatabaseConfig, FastConfig, StrictConfig, ToolPaths
from .auto_engine import run_auto
from .fast_engine import run_fast
from .strict_engine import run_strict

__all__ = [
    "__version__",
    "ToolPaths",
    "DatabaseConfig",
    "StrictConfig",
    "FastConfig",
    "AutoConfig",
    "run_strict",
    "run_fast",
    "run_auto",
]
