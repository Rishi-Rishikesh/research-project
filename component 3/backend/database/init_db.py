"""Explicit, non-destructive schema initialization command."""

from .connection import make_engine
from .models import Base


def initialize_database(engine=None) -> None:
    engine = engine or make_engine()
    Base.metadata.create_all(engine)


if __name__ == "__main__":
    initialize_database()
