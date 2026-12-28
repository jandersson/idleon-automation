"""What one fishing cast caught — pure functions, no IO.

Judges a cast from the fish seen around the landing before and after the lure
arrived, and from the PTS score delta, which is the game's own count.
"""
from minigames.fishing.cast_model import FISH_VALUE
from minigames.fishing.score import kind_from_delta


def _classify_catch(pre_fish: list[dict], post_fish: list[dict], landed_x: int,
                    radius: int) -> tuple[str, int]:
    """Classify a cast outcome from the fish near the landing BEFORE vs AFTER the
    lure arrives. A catch = a fish that was within `radius` of the landing just
    before is GONE after (the caught fish is consumed/vanishes); a fish still
    sitting there means the lure missed it. Returns (kind, made).

    This replaces the old 'is a fish at the landing now?' test, which scored
    every catch as a miss because the fish has already vanished by then (#58)."""
    near = sorted((f for f in pre_fish if abs(f["x"] - landed_x) <= radius),
                  key=lambda f: abs(f["x"] - landed_x))
    if not near:
        return "miss", 0          # nothing was there to catch
    if any(abs(f["x"] - landed_x) <= radius for f in post_fish):
        return "miss", 0          # a fish is still there -> not caught
    return near[0]["kind"], 1     # the nearest fish vanished -> caught


def vanished_fish(pre_fish: list[dict], post_fish: list[dict], landed_x: int,
                  radius: int, slide_budget: int) -> list[dict]:
    """Fish that were near the landing just before the lure arrived and are GONE
    after — the actual catch(es). The sliding mechanic converges several fish, so
    one cast can consume more than one; this returns a LIST (vs _classify_catch's
    single nearest). Pure.

    Matching is by kind AND POSITION: each near-landing pre fish is paired to the
    nearest still-unclaimed post fish of the SAME kind within `slide_budget` px (it
    moved, wasn't caught); a pre fish with no such match VANISHED -> caught. The
    position pairing (not kind-alone) is what stops a fish that merely SLID out of
    the landing radius from being miscounted as caught — fish routinely slide
    >radius between frames (docs), so kind-alone over-counts (#66, review-flagged).

    A caught fish that was UNDETECTED in `pre_fish` (e.g. an under-matched eel)
    simply isn't in the result — `attribute_catch` then cross-checks the vanished
    set's value-sum against the score delta and falls back to the delta's kind
    guess on any mismatch, so this can stay permissive. The rare residual it can't
    catch (an undetected catch whose value is offset by a flickered-out uncaught
    fish of equal value) only mis-labels data; points/made/streak-gating are
    unaffected."""
    near_pre = sorted((f for f in pre_fish if abs(f["x"] - landed_x) <= radius),
                      key=lambda f: abs(f["x"] - landed_x))
    remaining = list(post_fish)
    vanished: list[dict] = []
    for f in near_pre:
        match_i = match_d = None
        for i, p in enumerate(remaining):
            if p["kind"] != f["kind"]:
                continue
            d = abs(p["x"] - f["x"])
            if d <= slide_budget and (match_d is None or d < match_d):
                match_i, match_d = i, d
        if match_i is None:
            vanished.append(f)          # no same-kind post sighting nearby -> caught
        else:
            remaining.pop(match_i)      # paired to a post sighting -> slid, not caught
    return vanished


def attribute_catch(vanished: list[dict], delta: int | None
                    ) -> tuple[str | None, int | None]:
    """Name a measured catch's kind(s) and fish COUNT from the vanished set, but
    ONLY when their FISH_VALUE sum equals the score `delta` — the cross-check that
    rejects a detection flicker (a dropped/extra fish makes the sum mismatch).
    Returns ``(kind_label, n_fish)`` — a '+'-joined sorted label ('eel+squid', or
    just 'green' for a lone fish) and the fish count — or ``(None, None)`` when the
    set can't be trusted (nothing vanished, no positive delta, or the sum
    mismatches), so the caller keeps the score-delta's kind guess and a +1 streak.

    This disambiguates what the delta alone can't: a +2 is a lone eel OR two
    greens, a +5 ('multi') is eel+squid — naming the kinds on measured catches and
    giving the per-fish count the streak undercounts on converged catches
    (#66/#70). Far casts with no measured bobber pass `vanished=[]` and fall back.
    Pure.

    Only SCORING fish (FISH_VALUE > 0) count toward the label, sum, and count: a
    zero-value fish (megalodon, or any future non-scoring kind) must never inflate
    the streak count nor let the value-sum match coincidentally. (Today's detector
    leaves megalodon off, so the vanished set is already all-scoring — this keeps
    the guard from depending on that.)"""
    scoring = [f for f in vanished if FISH_VALUE.get(f["kind"], 0) > 0]
    if not scoring or not delta or delta <= 0:
        return None, None
    if sum(FISH_VALUE[f["kind"]] for f in scoring) != delta:
        return None, None
    return "+".join(sorted(f["kind"] for f in scoring)), len(scoring)


def _streak_after(streak: int, landed_kind: str | None, n_caught: int) -> int:
    """The streak after a catch. A Whale resets it to 1 (wiki) — tested against
    the '+'-split label so a CONVERGED catch containing a whale ('green+whale')
    resets too, not only the lone 'whale' (review-flagged). Otherwise the streak
    advances by the NUMBER OF FISH caught (the game counts per fish, so a converged
    multi-catch is +2/+3); n_caught is 1 when the count can't be measured (#70)."""
    if "whale" in (landed_kind or "").split("+"):
        return 1
    return streak + n_caught


def _resolve_catch(heuristic: tuple[str | None, int | None, str | None],
                   score_before: int | None, score_after: int | None
                   ) -> tuple[str | None, int | None, str | None]:
    """Final (landed_kind, made, detect_source) for a cast.

    The PTS score DELTA is the game's own count, used to rescue / correct the
    bobber-disappearance / eel-absence heuristic (#58/#63). `heuristic` is the
    (kind, made, source) detection produced (made None when the cast wasn't
    measured). The two reads are trusted ASYMMETRICALLY:

    - delta > 0 (a known fish value): AUTHORITATIVE catch — the score rose, so
      something was caught; this is the rescue for far-cast / eel catches that
      never settle a measurable bobber.
    - delta == 0 (a clean miss): the counter can lag the catch by an animation
      frame, so a zero read right after the landing may be STALE. Don't let it
      veto a catch the bobber/eel heuristic positively confirmed (that would
      fabricate a miss and reset the streak — the dangerous failure). Trust the
      zero as a miss only when the heuristic did NOT confirm a catch.
    - a None read (uncaptured digit / unreadable) or an ambiguous delta leaves
      the heuristic verdict in place.
    """
    _h_kind, h_made, _h_source = heuristic
    delta_catch = kind_from_delta(score_before, score_after)
    if delta_catch is None:
        return heuristic
    kind, _delta = delta_catch
    if kind != "miss":
        return (kind, 1, "score")          # delta>0: the score rose -> caught
    if h_made == 1:
        return heuristic                   # don't let a stale zero veto a catch
    return ("miss", 0, "score")            # zero confirms / records the miss
