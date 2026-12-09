"""Shared test helpers: the library example's path and a module-scoped ``initialized_fastworkflow`` (one
``fastworkflow.init`` per module, the routing registry cleared after it)."""
from __future__ import annotations

import fastworkflow
import os
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")


@pytest.fixture(scope="module", autouse=True)
def initialized_fastworkflow():
    fastworkflow.init({})
    yield
    from fastworkflow.core.command_routing import RoutingRegistry

    RoutingRegistry.clear_registry()
