"""App layout builders (shell + registry-driven detail view)."""

from .detail import build_detail_view
from .shell import build_layout

__all__ = ["build_layout", "build_detail_view"]
