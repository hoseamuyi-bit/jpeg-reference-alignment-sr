"""Apply the common frozen peripheral tile gate."""
from itertools import product

import numpy as np

from .projection import project, shift

VERIFY_GUARD = 6
TILE_WIDTH = 13
MIN_ANCHOR_STD = 2.0
MIN_MOTION_HR = 0.25
MIN_ENERGY = 0.0002
MIN_TILES = 4
TILE_YX = np.asarray([
    (4 * (q // 2) + y, 4 * (q % 2) + x)
    for q in range(4) for y, x in product(range(4), repeat=2)
])
OUTER_TILES = ((TILE_YX == 0) | (TILE_YX == 7)).any(axis=1)


def quadrants(image):
    mid = image.shape[0] // 2
    return (image[:mid, :mid], image[:mid, mid:], image[mid:, :mid], image[mid:, mid:])


def tile_values(region):
    interior = region[VERIFY_GUARD:-VERIFY_GUARD, VERIFY_GUARD:-VERIFY_GUARD]
    n = interior.shape[0] // TILE_WIDTH
    return interior.reshape(n, TILE_WIDTH, n, TILE_WIDTH).transpose(0, 2, 1, 3).reshape(
        n * n, TILE_WIDTH * TILE_WIDTH)


def standardized_tiles(image, chosen=None):
    tiles = np.concatenate([tile_values(region) for region in quadrants(image)]).astype(np.float64)
    if chosen is None:
        chosen = np.flatnonzero(tiles.std(axis=1) >= MIN_ANCHOR_STD)
    tiles = tiles[chosen]
    tiles -= tiles.mean(axis=1, keepdims=True)
    tiles /= np.maximum(np.linalg.norm(tiles, axis=1, keepdims=True), 1e-6)
    return chosen, tiles


def tile_evidence(anchor, reference, projected, actions):
    chosen, fixed = standardized_tiles(anchor)
    _, original = standardized_tiles(projected, chosen)
    original_scores = (fixed * original).sum(axis=1).clip(-1, 1)
    evidence = {}
    for action in actions:
        _, corrected = standardized_tiles(project(shift(reference, action)), chosen)
        improved = (fixed * corrected).sum(axis=1).clip(-1, 1) - original_scores
        directional_energy = .5 * np.square(corrected - original).sum(axis=1)
        evidence[action] = dict(improvement=improved.tolist(), energy=directional_energy.tolist())
    return chosen, evidence


def verify(anchor, reference, projected, fits):
    actions = sorted({tuple(fit["action"]) for fit in fits.values()
                      if fit["valid"] and max(map(abs, fit["action"])) > MIN_MOTION_HR})
    chosen, evidence = tile_evidence(anchor, reference, projected, actions)
    votes = {}
    for vector, tiles in evidence.items():
        eligible = OUTER_TILES[chosen] & (np.asarray(tiles["energy"]) >= MIN_ENERGY)
        positive = np.asarray(tiles["improvement"]) > 0
        votes[vector] = int((eligible & positive).sum()), int(eligible.sum())

    decisions = {}
    for arm, fit in fits.items():
        positive, eligible = votes.get(tuple(fit["action"]), (None, None))
        if not fit["valid"]:
            reason = "invalid_candidate"
        elif max(map(abs, fit["action"])) <= MIN_MOTION_HR:
            reason = "negligible_motion"
        elif eligible < MIN_TILES:
            reason = "insufficient_tiles"
        elif 20 * positive < 9 * eligible:
            reason = "weak_support"
        else:
            reason = "executed"
        decisions[arm] = {
            "fit": fit, "positive_tiles": positive, "eligible_tiles": eligible,
            "reason": reason, "action_xy_hr": fit["action"] if reason == "executed" else [0.0, 0.0],
        }
    return decisions
