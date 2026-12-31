"""Paired Sampling Sensitivity Analysis (PSSA)."""
from .analysis import paired_analysis
from .prototype import prototype_scores
from .probability import interaction, summarize
from .selection import select
from .bounds import assignment_accuracy, assignments, pair_constraints, subset_bounds

pssa = paired_analysis

__all__ = [
    "pssa",
    "prototype_scores",
    "summarize",
    "interaction",
    "subset_bounds",
    "assignments",
    "assignment_accuracy",
    "pair_constraints",
    "select",
    "paired_analysis",
]
