"""What a throw scored: OCR of the score readout before and after it."""
from collections import Counter
from pathlib import Path

from common.score_ocr import template_then_tesseract

read_score = template_then_tesseract(Path(__file__).parent / "assets" / "digit_templates")

# Stripe color → score-increment mapping (confirmed 2026-05-24 from user
# session reporting 3 red/bullseye hits + the +1/+2/+3/+5 stripe values
# in STRATEGY.md). Lookup is increment → color so log_throw can derive
# stripe_color directly from score_increment without OCR-color detection.
STRIPE_COLOR_BY_INCREMENT: dict[int, str] = {
    5: "red",     # bullseye, center stripe
    3: "green",
    2: "yellow",
    1: "gray",
}

# Valid post-throw score increments. Tesseract loves misreading the +5
# bullseye as e.g. 195 or -4 (and occasionally NULL); constraining the
# increment to this set lets us reject obviously wrong OCR reads and
# vote among candidates that pass the sanity check.
VALID_SCORE_INCREMENTS = frozenset(STRIPE_COLOR_BY_INCREMENT.keys())


def _pick_best_score_after(
    score_before_int: int | None,
    post_readings: list,
) -> tuple:
    """Choose (score_after_int, score_increment) from a list of OCR
    candidates by requiring the increment to be in VALID_SCORE_INCREMENTS.
    Vote among valid candidates by frequency; return (None, None) when
    nothing passes the sanity check (#78) — the score can only move by
    +1/+2/+3/+5 per throw, so an out-of-set reading (e.g. a doubled-digit
    10/20 misread) is a misread, not data. hit/miss is captured separately
    by the score-region diff, so dropping it loses nothing.

    Returns (best_after, best_increment). When score_before_int is None we
    can't compute an increment, so we return the last reading with
    increment None; otherwise either being None means no usable candidate.
    """
    if score_before_int is None:
        for c in reversed(post_readings):
            if c is not None:
                return c, None
        return None, None
    valid = [(c - score_before_int, c) for c in post_readings
             if c is not None and (c - score_before_int) in VALID_SCORE_INCREMENTS]
    if valid:
        incr_counts = Counter(t[0] for t in valid)
        best_incr = incr_counts.most_common(1)[0][0]
        best_after = next(a for i, a in valid if i == best_incr)
        return best_after, best_incr
    # No valid increment: an out-of-set reading (e.g. a doubled-digit
    # 10/20 misread) is untrustworthy, so return unknown for both rather
    # than logging a bogus increment (#78). hit/miss is unaffected — it's
    # read from the score-region diff (diff_changed), not this value.
    return None, None


def read_throw_score(score_before, flight_crops: list, score_after) -> dict:
    """OCR one throw's score crops (each may be None) into its score
    columns in the throws table."""
    # OCR the score crops — gives us the actual increment (+1/+2/+3/+5)
    # rather than just hit/miss. None when tesseract isn't installed
    # or the digit read fails.
    score_before_int = read_score(score_before)
    # Multi-pass: combine the last N flight crops (score should be
    # post-update by then) with the final score_after. _pick_best_*
    # filters readings to those producing an increment in {1,2,3,5}
    # and votes — directly addresses tesseract misreading +5 bullseyes
    # as 195/-4/null. No reading that passes means no score is logged
    # (#78).
    post_readings = [read_score(crop) for crop in flight_crops[-5:] + [score_after]]
    score_after_int, increment = _pick_best_score_after(score_before_int, post_readings)
    return {
        "score_before_int": score_before_int,
        "score_after_int": score_after_int,
        "score_increment": increment,
        # bullseye = score_increment of exactly 5 (per Throwy Darts'
        # +1/+2/+3/+5 stripe scoring). Used by future Nine-Dart-Finish
        # streak tightening.
        "bullseye": int(increment == 5) if increment is not None else None,
        "stripe_color": STRIPE_COLOR_BY_INCREMENT.get(increment),
    }
