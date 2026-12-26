"""Build a terrain's layer tiles and world file from plain sources and a ``terrainbuilder.toml``."""
from .project import DEFAULT_FILE, TARGETS, ObjectLayer, Project, ProjectError

__all__ = ["Project", "ProjectError", "ObjectLayer", "DEFAULT_FILE", "TARGETS", "__version__"]
__version__ = "0.0.1"
