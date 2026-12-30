# Cleanup backlog (historical)

Open follow-ups have moved to GitHub issues — see
[`label:area:cleanup`](https://github.com/jandersson/idleon-automation/issues?q=is%3Aissue+is%3Aopen+label%3A%22area%3Acleanup%22).
This file keeps the settled experiments and their conclusions so the
"why" survives in repo history.

## Hoops: click-position machinery

**Conclusion from experiments (2026-05-03):** click position has no
measurable effect on ball trajectory.

- click_y sweep (170 → 490, 320px range) → ball_x_at_rim variation: 24px
  (within the ~20px noise floor at fixed click).
- click_extreme (window corners + center vs at-hoop) — ran the experiment
  and didn't see meaningful trajectory differences either.

The earlier "click matters" reading was confounded by perturbation-sweep
luck and a small number of flukey makes. The clean isolation experiments
disproved it.

### Removed (2026-05-03)

- [x] `CLICK_STRATEGY` constants and all branches in `_pick_click_position`
- [x] `VARIED_CLICK_POSITIONS`, `CLICK_SWEEP_Y_OFFSETS`,
      `CLICK_EXTREME_POSITIONS` constants
- [x] `EXPERIMENT_MODE` env-var dispatch in `minigames/hoops/main.py`;
      removed the two click experiments from the hoops launcher entry
      (kept the general `experiments` slot for future use)
- [x] `tests/test_click_strategy.py` deleted
- [x] `_pick_click_position` inlined at the call site (was a one-liner)
- [x] Launcher's `experiments` config slot removed (was empty, plus
      its `extra_env` plumbing in `_start_bot` / `_spawn`)
- [x] Stopped logging `click_x` / `click_y` to `shots.db`. Removed from
      schema, migration, dump_shots query, and tests. Old DBs still
      have the columns sitting there harmlessly (no DROP COLUMN
      migration — they take ~16 bytes per row, not worth the churn).
- [x] **CLAUDE.md note** — added a "Hoops: established findings" section
      under Architecture covering click position, OCR + trajectory cross-
      check, and pre-shot OCR flakiness.

### Kept

- `click_x` / `click_y` columns in `shots.db` — still useful per-shot
  diagnostic info even if we don't vary them.
- Launcher's general `experiments` config slot — useful framework for
  future tests (just not these specific ones).

## Refactor: split predictors into their own module (done 2026-05-03)

- [x] New `common/predictor.py` holds `Predictor` protocol +
      `KnnPredictor` + `BivariatePredictor` + `fit_knn` + `fit_bivariate`
- [x] `common/shot_log.py` shrunk: removed `KnnPredictor` and
      `fit_target_predictor`. Added `fetch_makes(conn, dir)` which
      returns the rows; callers pick a predictor and fit themselves.
- [x] `minigames/hoops/main.py` has a `PREDICTOR_KIND` constant
      (`"knn"` or `"bivariate"`); call site picks the right `fit_*`.
- [x] `predictor_kind` column added to `shots.db` so per-shot history
      records which predictor produced the target_y.
- [x] Tests split: `tests/test_predictor.py` for the new module,
      `tests/test_shot_log.py` slimmed to just logging concerns.

## Chopping: bounce-vs-chop speed experiment (removed 2026-12-28)

**Conclusion (2026-06-11, 10:51 session, pauses after chops 5 and 10):**
per-sweep peak speed stayed flat inside both chop-free pauses, at low and mid
speed. Bounces don't ramp the leaf; chops do. The follow-up runs refined this
to a time-accumulated ramp applied at chop events (see `chopping_notes.md`).

- [x] `BOUNCE_EXPERIMENT_EVERY_N` / `BOUNCE_EXPERIMENT_PAUSE_S` and the
      fire-pause code in `minigames/chopping/main.py`, disabled since the
      result. To repeat it at high speed, start from 27c9768.

## Bot split: bugs found and fixed (2026-12-28)

Splitting each bot's loop into a run class (`DartsRun`, `FishingRun`, …) kept
these older bugs. They were fixed right after, each with a test that fails on
the old code (except the hoops tolerance, which changes nothing).

**Hoops**

- [x] `hoops-observe` logs nothing: `observe.py` unpacks two values from
      `find_rim`, which returns three, so every click raises and is swallowed.
- [x] Without a picked score region, `_log_shot_result` returns before
      counting the attempt. Every shot gets `shot_idx=1`, and the back-rim A/B
      (#97) always picks "control".
- [x] `max(Y_TOLERANCE, 6)` is meant to widen the window for clamped targets,
      but `Y_TOLERANCE` is already 6.

**Darts**

- [x] The game-over exit doesn't commit, so the polls since the last throw are
      lost when the DB closes.
- [x] Skipping a pass resets the no-pose timer, which also cancels the
      threshold adapted to that spawn. The next pass is held to the full
      threshold again. Possibly part of the stalls in #64.
- [x] `match_streak_len_before_fire` is 1 and `prev_match_y` NULL in all 1,185
      rows that have them: the streak only counts at a fire and is reset after.
- [x] A poll INSERT and a print run between the fire decision and the click.
- [x] Unreadable wind is printed as "calm". The DB row correctly gets NULL.
- [x] The calm-air A/B (#48) splits 3:4, not 50/50, because every eighth throw
      explores and always takes a band slot.

**Mining**

- [x] `--watch` clicks never get an outcome (all 35 human rows are NULL): the
      listener appends to a list that `settle` has already replaced.
- [x] A slam while the plank is lost for a frame clicks and then crashes,
      because `log_fired` subtracts from a missing `plank_y`.

**Found while fixing, still open** (each one gets an issue)

- [ ] #124 Mining: one death is often logged as several. In `_settle_outcomes`
      every click past the settle delay becomes 'died' once the cart is gone,
      not only the last one: 9 of the 15 bot runs with a death have two or
      three such rows (26 in all). `survival_rate_by_distance` reads too low.
- [ ] #125 Hoops: `hoops-observe` stores `made=0` when it can't read a score or no
      region is picked. It should be NULL. It reads with `read_score` only,
      while the bot tries the digit templates first.
- [ ] #126 Darts: `MIN_RELEASE_THRESHOLD` (0.55) is below what scenery scores
      (0.563-0.586), so an adapted threshold can throw on it. Two logged throws
      did. A floor of 0.59 stops that, but spawns that peak at 0.58-0.62 would
      no longer adapt.
- [ ] #127 Darts: at a window width of 959 px the wind speed can't be read (240 of
      373 throws in those sessions): the text is drawn stretched, so the exact
      digit match fails.
- [ ] #128 Darts: the delay from click to throw spread by 7 ms (4 to 41 ms),
      which caused nearly all misses late in a game (41 of the 43 measured).
      Found: the arm stands still for 20 ms at a time. The aim now picks one of
      those ticks and clicks in its middle. Open until a live game shows
      `throw_delay_ms` near 21 throughout. See `docs/darts_physics.md`.
- [ ] #129 All bots: `make_shot_dir` names folders by shot number and time of day,
      so a folder can repeat on another day and mix two shots' frames (hoops
      `shot_008_201559`, 2026-06-10 and 2026-06-15). Put the date in the name.
