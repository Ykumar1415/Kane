"""Helpers for soft labels, where π is the annotator vote share."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from typing import TypeVar

LabelT = TypeVar("T", bound=Hashable)


def vote_distribution(
    votes: Sequence[LabelT],
    *,
    labels: Sequence[LabelT] | None = None,
) -> dict[LabelT, float]:
    """Build the soft target π from annotator votes.

    - Several annotators produce a vote-share simplex.
    - Unanimous votes (or a single vote) produce a one-hot on that label.
    - When ``labels`` is supplied, every label appears (zero mass if unvoted)
      so the simplex spans a fixed support, such as a choice option set.

    Raises:
        ValueError: if ``votes`` is empty, or ``labels`` is empty / lacks voted keys.
    """
    if not votes:
        raise ValueError("votes must be non-empty")

    vote_counts: Counter[LabelT] = Counter(votes)
    vote_total = sum(vote_counts.values())

    if labels is not None:
        if not labels:
            raise ValueError("labels must be non-empty when provided")
        support = list(labels)
        if len(set(support)) != len(support):
            raise ValueError("labels must be unique")
        unknown_labels = set(vote_counts) - set(support)
        if unknown_labels:
            raise ValueError(f"votes contain labels outside labels=: {unknown_labels!r}")
        return {label: vote_counts.get(label, 0) / vote_total for label in support}

    # Keep first-seen vote order so the returned dicts stay stable.
    ordered_labels: list[LabelT] = []
    seen_labels: set[LabelT] = set()
    for vote in votes:
        if vote not in seen_labels:
            seen_labels.add(vote)
            ordered_labels.append(vote)
    return {label: vote_counts[label] / vote_total for label in ordered_labels}


def binary_vote_share(
    votes: Sequence[bool | int | str],
    *,
    affirmative_values: frozenset[object] = frozenset({True, 1, "yes", "Yes", "YES", "true"}),
) -> float:
    """Vote share P(yes) for a noul question; one-hot (0 or 1) when unanimous."""
    if not votes:
        raise ValueError("votes must be non-empty")
    yes_votes = sum(1 for vote in votes if vote in affirmative_values)
    return yes_votes / len(votes)
