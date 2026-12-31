"""Compatibility imports for PSSA and the original single-module release."""
from sampling_sensitivity import (
    assignments,
    assignment_accuracy,
    interaction,
    pair_constraints,
    paired_analysis,
    pssa,
    prototype_scores,
    select,
    subset_bounds,
    summarize,
)

__all__ = [
    "prototype_scores",
    "summarize",
    "interaction",
    "subset_bounds",
    "assignments",
    "assignment_accuracy",
    "pair_constraints",
    "select",
    "paired_analysis",
    "pssa",
]
