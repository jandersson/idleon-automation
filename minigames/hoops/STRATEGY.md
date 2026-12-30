# Hoops strategy notes

What the bot assumes about the game and how each piece of the make-shot
pipeline fits together. Living document — update as we learn more.

## Cost and cadence (player budget)

Researched 2026-05-05 from idleon.wiki, idle-skilling.fandom.com, and
community guides. Numbers are rounded best-effort — public sources are
thin and the wiki returned 403 to scraping; spot-check in-game when
you care about specifics.

- **Daily scored attempts: 3.** After the third the game still lets you
  play freely in **practice mode** with no rewards. Practice resets at
  daily reset.
  [wiki](https://idleon.wiki/wiki/Hoops_Minigame),
  [oreateai](https://www.oreateai.com/blog/mastering-the-hoops-minigame-in-idleon-tips-and-tricks/01505c7236c123c6eafec083b8fe60b0)
- **No real-time cooldown** between games. Game over → results screen →
  immediate restart. Bot can spin sessions back-to-back.
- **No play cost.** Free attempts after the one-time unlock puzzle.
  No tickets, no energy.
- **Practical implication for this bot**: after the 3 daily scored
  tries are burned, **practice mode is an unlimited budget** for
  growing `shots.db` — no resource cost to building the prior. Run
  freely.
- **In-game difficulty escalation** within a single attempt (corrected
  2026-05-23 from live observation; the wiki's framing had the moving
  subject wrong):
  - Score ≥10 → hoop starts moving horizontally (subtle, between shots)
  - Score ≥20 → hoop pans more aggressively / further between shots
  - Score ≥30 → hoop moves on both axes between shots
  The platform's motion is purely vertical until the oval phase after
  20 makes, where it circles (#59). See "Open problems".
- **Reward thresholds** (gem-payout Hoops): trophy at a single-game
  score ≥40; Hoops pet at combined-3-try score ≥66; per-tier gem
  values not on any public page I could reach.
- **Variant note**: there's a newer **Swishy Hoops** (W7-era,
  [SteamDB patch notes](https://steamdb.info/patchnotes/20697793/))
  that uses **3 lives** per session and gives Ball Points instead of
  gems. The bot's `lives_diff` machinery suggests we're already
  targeting Swishy Hoops; the daily-3 rule may not apply there.
  Worth verifying in-game.
- **Extra plays per day**: the Gem Shop's "Daily Minigame Plays"
  upgrade reportedly applies to Catching, not Hoops. No Hoops-specific
  bribe / talent / shop entry surfaced in search. Unconfirmed.

## Game-physics assumptions (empirical)

- **Launch is fixed-power and fixed-direction.** Same platform Y at click +
  same hoop position → same trajectory. Tuning is therefore deterministic
  per shot: for any given hoop, there's exactly one optimal `platform_y`.
- **Click position has no measurable effect** on aim (verified May 3 with
  the click_sweep and click_extreme experiments — both produced ball
  trajectories within the ~20px noise floor regardless of click_x or
  click_y). The bot clicks at the hoop position because that's a sane
  default; it could click anywhere.
- **Hoop respawns only on a make**, at a random new (X, Y) for score
  0–19. Misses don't move it. This means every miss at the current
  hoop is "free" data (we'd be sitting on the same target anyway), and
  any strategy that *reduces* shot frequency is counterproductive —
  the bot has to fire something to make progress. Build the predictor
  by firing and logging, not by holding back when uncertain.
- **At score ≥10**, the hoop starts moving horizontally between shots
  (corrected 2026-05-23: the wiki claimed the platform was what moved;
  live observation showed otherwise). The bot re-reads the hoop as the
  platform nears the target (`DRIFT_SCORE_MIN`,
  `DRIFT_REDETECT_APPROACH_PX`) and carries the offset over.
- **At score ≥20**, the platform circles, and the hoop's slide keeps
  getting faster and wider.
- **At score ≥30**, the hoop moves on both axes.
- The exact formulas are in `docs/hoops_findings.md` ("The game's own
  physics"). The `physics` predictor handles all three stages; the others
  aim at where the hoop is at the click.

## Scoring

- Direct rim-touched make = **1 pt**.
- Nothing-but-net (ball through rim without touching rim or backboard) = **2 pts**.
- Trophy at single-trial score **40+**.
- Pet from combined score **66** across 3 trials.

## How a shot works (end to end)

1. **Detect rim** — `find_rim` in `detector.py` template-matches `rim.png`
   (its upper half) against the right 60% of the frame at multiple scales.
   Returns (hoop_x, hoop_y) at conf ≥ 0.8.
2. **Pick target** — `_Session._select_target` starts from the fitted
   per-direction predictor (`_compute_offset`) plus a perturbation if
   previous shots at this hoop missed (see below). With the default
   `make_prob`, the model then ranks the launch states seen in the live
   bob and picks the most makeable one, direction included. Free
   pre-game shots explore the bob range instead.
3. **Wait for platform** — sample `find_platform` until the platform
   crosses target_y in the target's direction within `Y_TOLERANCE=6` px.
4. **Fire** — `click(hoop_x, hoop_y)` (window-relative), with ±3 px
   positional jitter. Nothing runs between the decision and the click.
5. **Capture flight** — frames written to
   `assets/monitor/shot_NNN_<ts>/flight_*.png` for 4 seconds.
6. **Detect make/miss** (`make_detection.py`) — after the first make the
   hearts decide: a miss always costs one (`count_lives`). While no hearts
   show, a make needs the first three signals below to agree; the start prompt disappearing, the hoop
   respawning or a later score can also prove one:
   - **OCR** (`common.score_ocr.read_score`) — multi-pass tesseract
     voting on the score region, 4 passes (PSM 8, 10, inverted, dilated)
     require ≥ 2 agreement.
   - **Running score anchor** — make iff `score_after - session_score`
     is 1 or 2 (a real per-shot increment). The anchor advances even on
     ambiguous multi-shot OCR drops, so the live count stays accurate.
   - **Trajectory cross-check** —
     `abs(ball_x_at_rim_height - hoop_x) ≤ TRAJECTORY_MAKE_TOLERANCE (80 px)`.
     Rejects tesseract misreads where the ball clearly missed.
7. **Log** — one row to `assets/shots.db` with all the above plus
   diagnostic columns (predicted_offset, perturbation, code_commit,
   predictor_kind, ball_apex_y, etc.).
8. **Update perturbation tracking** — `_HoopTracking.after_shot` steps
   the sweep after a miss, unless the ball arrived in-band, where the
   same target is fired again.
9. **Snapshot + commit** — at session end, regenerate
   `assets/shots_snapshot.json` and auto-commit it with `shots.db`
   (pushed within `common.auto_commit.PUSH_WINDOW`).

## Predictor

`PREDICTOR_KIND` in `main.py` selects an implementation from
`common/predictor.py`. `make_prob` models the chance of a
make from the hoop position, platform height and platform velocity, and
falls back to a per-direction GP until enough shots carry a velocity.
The default, `physics`, simulates the shot with the game's own formulas instead
(`minigames/hoops/physics.py`) and falls back to `make_prob`.
The alternatives (`knn`, `bivariate`, `gp`, `trajectory_*`) are described
above the constant and in `docs/predictors.md`. Rows come from
`minigames/hoops/shot_log.py`.

## Perturbation sweep

Hoops only respawn after a make, so a stuck offset would burn every
life. After each consecutive miss at the same (hoop_x, hoop_y), the
next shot adds a perturbation to the predicted offset:

```
[0, -8, 8, -16, 16, -24, 24, -32, 32]
```

Steps grow with the predictor's uncertainty but stay within ±32 px, since
no bigger step had ever scored (#37). After a back-rim bounce-out the next
shot alternates between a shorter nudge and the normal sweep (#97).
Make or hoop-position change resets the counter. Each perturbed shot
gets logged with the perturbation, so makes from explored offsets feed
back into the predictor on next session.

## Tuning knobs (rarely touched)

| Constant | Purpose | When to revisit |
|---|---|---|
| `PREDICTOR_KIND` ("physics") | Which predictor aims | A/B comparing predictor variants |
| `Y_TOLERANCE` (6) | Px window around target_y to fire on `in_window` | If bot fires too often or never |
| `REQUIRED_DIRECTION` ("up") | Default platform direction at fire; `make_prob` picks its own, and hoops at y ≥ `LOW_HOOP_DOWN_THRESHOLD` default to "down" | Have not had reason to flip since the dir=up regime was found |
| `PERTURBATION_SEQUENCE` | Miss-driven offset sweep | If stuck regions need wider exploration |
| `TRAJECTORY_MAKE_TOLERANCE` (80) | Px window for ball-at-rim-x to count as a make | If real makes are getting rejected as overshoots |
| `COLD_START_OFFSET` (20) | Used until ≥4 makes are in the DB for the predictor to fit | New install, or DB wiped |

## Open problems

1. **Hoop drift during the flight** (#76) and the **oval phase after 20
   makes** (#59) — solved in `physics.py`, the default since
   2026-12-30 (51 of 51 in its first live game). With `make_prob` both
   still cost shots.
2. **`physics.py` only fits a 960x572 window.** Other sizes fall back to
   `make_prob`.
3. **Tesseract is unreliable on tiny pixel-art digits.** Multi-pass
   voting cuts most misreads but not all. The durable fix is template
   matching against pre-extracted digit PNGs (see
   `docs/metrics_backlog.md` "Higher cost").

## Aim-quality backlog

Open ideas for raising the per-session make rate, ordered by expected
value-per-effort. Drop entries as they ship.

- **Hoop-confidence gating.** Skip the shot when the rim template-match
  confidence is low (e.g. `hoop_conf < 0.85`) — the rim was probably
  misdetected and shooting wastes a life. Concrete data: 2026-05-04
  session 23:52 burned 4 lives on a hoop detected at conf=0.57 before a
  perturbation finally landed; skipping it would have given those 4
  lives back to good shots later in the session. Cheapest win on the
  list.
- **Directional perturbation from ball trajectory.** Current sweep is
  symmetric (`-8, +8, -16, +16, ...`) and ignores where the ball
  actually landed. Each miss already logs `ball_x_at_rim_height` and
  `ball_landing_x`; if the ball was short, push offset one way; if
  long, the other. Higher information yield per miss than blind
  sweeping. σ already scales the step; the trajectory would set its
  *sign*. The back-rim nudge (#97) tests this for one kind of miss.
- **Bigger sample base.** 58 clean makes (post-rattle filter,
  2026-05-05) train the GP. Every additional clean session shrinks the
  high-variance regions automatically; comes for free with play time.
  Not an action item, but worth remembering as the implicit baseline
  improvement against which other changes are measured.
