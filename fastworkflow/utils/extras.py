"""The optional ``training`` extra: which of its packages are missing, and the one message that says so.

A core install (``pip install fastworkflow``) runs workflows; training a workflow's intent model (``fastworkflow train``,
``fastworkflow learn``) needs ``fastworkflow[training]`` (bd fix-4njd.3). Standard library only, so every layer can
ask.
"""
from __future__ import annotations

import importlib.util

#: (module imported, distribution to install) of the packages training cannot run without.
TRAINING_REQUIRED: tuple[tuple[str, str], ...] = (
    ("sklearn", "scikit-learn"),
    ("torch", "torch"),
    ("transformers", "transformers"),
)

#: Installed by the extra too, but optional for ``fastworkflow train``: without ``datasets`` it trains from the seed
#: utterances alone (no generated utterances).
TRAINING_OPTIONAL: tuple[tuple[str, str], ...] = (
    ("datasets", "datasets"),
)

INSTALL_HINT = ('  pip install "fastworkflow[training]"\n'
                "  uv sync --extra training          (from a clone of this repo)")


def missing_training_packages(*, include_optional: bool = False) -> list[str]:
    """The distributions of the training extra that are not installed (required ones; with *include_optional*,
    ``datasets`` too), in declaration order."""
    wanted = TRAINING_REQUIRED + (TRAINING_OPTIONAL if include_optional else ())
    return [dist for module, dist in wanted if importlib.util.find_spec(module) is None]


def training_extra_message(what: str, missing: list[str]) -> str:
    """The message for *what* (``"fastworkflow train"``) when *missing* packages of the training extra are absent."""
    return (f"{what} needs the optional 'training' extra, which is not installed "
            f"(missing: {', '.join(missing)}). Install it with one of:\n{INSTALL_HINT}")
