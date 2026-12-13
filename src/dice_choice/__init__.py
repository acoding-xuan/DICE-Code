"""Canonical non-generative Direct Choice components."""

from .model import DecisionModel
from .objectives import choice_loss

__all__ = ["DecisionModel", "choice_loss"]
