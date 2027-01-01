"""Scoring helpers independent of model loading and generation."""

from collections import Counter

import torch


def last_token_embeddings(hidden_states, attention_mask):
    """Gather the last unmasked token of each answer, regardless of padding side."""
    mask = attention_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("Cannot extract an embedding from an all-padding answer")
    positions = torch.arange(mask.size(1), device=mask.device)
    last = positions.expand_as(mask).masked_fill(~mask, -1).max(dim=1).values
    return hidden_states[torch.arange(mask.size(0), device=mask.device), last]


def semantic_score(cluster_ids, matches):
    """Select by within-cluster match rate, then return the cluster's sample share."""
    if len(cluster_ids) != len(matches):
        raise ValueError("Expected one match decision per sampled answer")
    sizes = Counter(cluster_ids)
    votes = Counter(label for label, match in zip(cluster_ids, matches) if match)
    if not votes:
        return 0.001

    # For tied rates prefer stronger support. Equal sizes give the same score.
    winner = max(votes, key=lambda label: (votes[label] / sizes[label], sizes[label]))
    return sizes[winner] / len(cluster_ids)
