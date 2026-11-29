"""PostgreSQL persistence layer for TruthLens C3."""

from .models import Base
from .repository import TruthLensRepository

__all__ = ["Base", "TruthLensRepository"]
