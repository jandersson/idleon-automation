# Darts strategy notes

What the bot assumes about the game and how each piece of the throw
pipeline fits together. Living document — update as we learn more.

**The rules are known exactly since 2026-12-30:** see
[`docs/darts_physics.md`](../../docs/darts_physics.md). Where this page
guesses at the arm, the wind, the board or the lives, that one is right.

## Cost and cadence (player budget)

Researched 2026-05-05; hypothesis "same as hoops" was **wrong**. Darts
uses a **real-time cooldown that grows with each play that day**, not
a per-day attempt cap. Resets at the daily boundary.

- **No daily attempt limit per se** — plays are gated by a real-time
  reset timer, not a counter. Game state tracks
  `Time until Darts Minigame resets` and
  `Number of Darts Minigame played today - makes successive reset timer longer`
  (OLA entry 440 per cheat-table dumps:
  [FearLess Revolution thread p586](https://fearlessrevolution.com/viewtopic.php?t=14407&start=8775)).
- **No unlimited practice mode** — unlike hoops, once the cooldown is
  active there's no free retry. You wait. Confirmed by absence in
  every public source consulted.
- **No play cost** in tickets/energy. The cooldown is the only gate.
- **No "extra plays" upgrade for darts** confirmed; the gem-shop
  /bribe "+attempts" items reportedly apply to the gathering
  minigames (mining/chopping/fishing/catching), not darts.
  ([Steam discussion](https://steamcommunity.com/app/1476970/discussions/0/3127163422371650124/))
- **Couldn't verify** (idleon.wiki returned 403 to scraping): exact
  base cooldown in seconds, the growth function per play, whether the
  daily reset zeroes the per-day counter back to the base cooldown.

### Verified from save file (2026-05-05)

`common.idleon_save.read_darts_cooldown()` reads the live cooldown
straight out of the LevelDB save. Mapping confirmed empirically by
diffing the OLA array across a 30s wait:

- `OLA[439]` = ticks of cooldown remaining (negative = playable)
- `OLA[440]` = number of plays today (matches the cheat-table)
- `OLA[442]` = base cooldown duration for the current play tier
- All cooldown values are in **5-tick-per-second** units (so 125 ticks
  = 25 seconds), verified by watching ola[439] decrement by exactly
  150 ticks over 30 seconds of wait.

Observed after 2 plays: cooldown was 25.0 seconds. Much shorter than
expected — the "grows per play" effect probably ramps up slowly. Run
the helper after a few more plays to chart the growth curve.

**Practical implication for this bot**: very different from hoops.
Each session consumes future play time. Don't spam-test like we can
with hoops practice mode — every spin-up extends the next cooldown.
Plan around it: capture monitor data deliberately, treat each session
as expensive, save offline analysis for between cooldowns.

## What this minigame is

In-game title: **"THROWY DARTS"** (visible top-right of the playfield).
On the wiki this is the **Nine Darter** minigame — the trophy goal is
**Nine Dart Finish: 9 bullseyes in a row**, awarding +50 Defence,
+9 Weapon Power, +9% Drop Rate Multi.
[wiki](https://idleon.wiki/wiki/Nine_Dart_Finish)

Visual layout (verified from `assets/monitor/throw_*/pre_throw.png`):

- Player stands on a small wooden platform, dart held high, arm
  sweeping vertically.
- Wall behind the player is divided into vertical colored **stripes**
  (not concentric rings — the wiki summary that says "rings" is
  wrong for this game).
- Right side of the playfield has a **column of 9 pole indicators** —
  presumably the Nine Dart Finish progress / consecutive-bullseye
  counter, but unverified.
- Top-left readout shows current "Throws" / "Now" totals; bot's
  `score` region targets the "Now" digits (the running point total).
- Top-right has a "Current Reward" number that ticks down over time
  or per non-bullseye — distinct from the score we read; not
  currently used by the bot.

Wind indicator (from `assets/wind_samples/`): a small blue arrow on a
wooden panel, with multiple discrete directional states observed
(up-left, up-right, down-right). Some samples are blank wood — wind
either disabled in those moments or the region drifts during scene
transitions.

## Within-session mechanics (confirmed 2026-05-24)

- **Startup phase**: bot has to make a successful throw to start the
  game. Misses during startup are **genuinely unlimited and free** —
  they don't consume a life and don't end the session. Bot keeps
  throwing forever (until either it scores, or until a real
  `GAME_OVER_NO_POSE_SEC` timeout fires because the scene actually
  changed).
- **Game phase**: after the first successful throw, the player has
  **3 lives**. Each miss costs a life; 3 misses = game over.
- **Safety implication**: with unlimited startup misses and the
  game-over template threshold at 0.85, a bot with 0% hit rate
  doesn't self-terminate cleanly — it'll keep throwing until the
  25s no-pose timeout, which won't fire if the release template
  keeps intermittently matching. Not currently a problem because the
  bot does score occasionally, but worth watching.
- **Total throws per session** therefore = N startup attempts + up
  to ~6 game-phase throws (3 hits + 3 misses interleaved). At the
  bot's current ~20% per-throw hit rate, startup phase dominates
  (averages ~5 attempts to land the first hit), so most session rows
  in `darts.db` are pre-startup-hit misses.
- **Implication for game-over detection**: a session with zero hits
  shouldn't legitimately end in game-over (still in startup). If
  `find_game_over` fires during an all-miss session, it's a false
  positive. The detector's threshold was bumped from 0.7 to 0.85
  after such an event (commit fixing this in detector.py).

## Stripe scoring (verified from monitor screenshots)

The badge row at the top of the playfield shows **+1, +2, +3, +5** —
the stripe values from outer to inner. Bullseye is **+5**. Confirmed
2026-05-05 by reading
`assets/monitor/throw_006_051203/post_throw.png`. This means the
score-magnitude approach for distinguishing bullseyes from regular
hits is viable: a bullseye throw should leave a notably larger
post-throw score increment than a +1 / +2 / +3 hit.

### Wall layout (corrected 2026-05-05 02:00 after misreading landing_x)

The actual scoring wall is the **vertical colored column on the
right side of the playfield**, around x ≈ 850-960, with horizontal
colored stripes:

  - **Blue** (top) — some +N value
  - **Yellow**
  - **Green**
  - **Red** = **bullseye (+5)**, middle of the column
  - **Green** (bottom)

Between stripes are thin **dividers** that count as a miss and cost a
life. The brown vertical-striped wall behind the player is **background
decor**, NOT the scoring wall — earlier analysis mistakenly treated it
as such.

#### What `trajectory.landing_x` actually means

The trajectory module's `landing_x` is the **last detected MOTION
frame's x** — it's roughly where the dart was a frame before it stuck
in the wall, not where it stuck. Once the dart sticks, motion masking
filters it out. So `landing_x ≈ 400-420` for *all* hits doesn't mean
"the bullseye is at x=410" — it means "we lose sight of the dart at
roughly the same x for any successful hit, which is just before
impact". The actual stick location is x ≈ 850-960 (the wall column).

#### What actually determines the stripe hit

The dart's **vertical position** (Y) at impact determines which stripe
it sticks in. That's a function of launch angle and arc shape —
**`apex_y` is the strongest signal** for which stripe was hit:

  - **Low apex_y** (very high arc, e.g. apex_y=188) → dart lands in
    upper stripes (blue / yellow)
  - **Higher apex_y** (flatter arc, e.g. apex_y=299) → dart lands in
    lower-middle stripes (**red bullseye** at apex_y ≈ 280-310)

Cross-checked: session 2026-05-05 01:45 had two hits — apex=188 went
into the yellow stripe (user-observed); apex=299 was OCR-confirmed
+5 bullseye (red stripe).

#### Misses vs hits (in landing_x terms)

`landing_x` IS still a useful proxy for hit-vs-miss because misses
fall short before reaching the wall:

  - Hits: `landing_x` ≈ 400-420 (dart reached the wall vicinity)
  - Misses: `landing_x` ≈ 370-390 (dart fell short, hit divider /
    ground / off-screen). All misses observed had
    `score_increment=0`, consistent with the "miss costs a life"
    mechanic.

So the predictor's feature stack is:
  - Hit-or-miss: predictable from landing_x / launch_angle
  - Bullseye-or-not: predictable from apex_y conditional on hit
  - Optimal release for bullseye: lower apex (~280-310), positive
    launch angle is bad (dart drops short), negative ~-10° good

## Open questions (in-game verification needed)

These can be answered by playing a session and watching, faster than
trawling wiki/Reddit:
- **Wind effect magnitude**: does each discrete wind state offset the
  dart's flight by a fixed pixel amount, and in which direction
  relative to the arrow?
- **Wind state cycle**: deterministic (every N throws) or random; how
  often it changes.
- **Sweep-speed escalation**: wiki says "sweep speed increases over
  time" — within a single session, or only across milestone scores?

## Game-physics assumptions (empirical)

- **Throw is fixed-power; aim is determined by the player's arm angle
  at click time.** The arm sweeps continuously through release angles;
  clicking freezes the arm and launches the dart along the angle it was
  passing through.
- **Wind shifts the dart's flight in some direction.** Visualised by
  the wind indicator in the top-right of the playfield. The wind state
  changes between throws. Currently we capture wind crops per throw but
  don't yet use them to correct aim.
- **Click position has no measurable effect on aim** beyond timing.
  Same principle as hoops; bot clicks in the middle of the window for
  convenience.

## How a throw works (end to end)

1. Watch for the player's arm to sweep into the captured release pose
   (template match, conf ≥ `RELEASE_THRESHOLD`).
2. Click *immediately* — `pyautogui.click` at window centre. Latency
   between pose detection and click landing drifts the arm a few
   degrees off the captured angle. Bookkeeping (score capture, wind
   crop/diff/save, monitor folder allocation) runs after the click.
3. Capture flight frames every `FLIGHT_POLL=50ms` during the cooldown
   so a later trajectory module can extract dart-landing position.
4. Read the score region post-cooldown; pixel-diff against the pre-throw
   crop tells us hit/miss.
5. Save pre/post screenshots, wind crop, flight frames, and `meta.txt`
   to a per-throw folder under `assets/monitor/`.

## Score detection

`common.score_diff.score_changed` runs Otsu binarization on the score
crop before/after each throw and flags a change if mean abs-diff > 3.
Spot-check across the last 30 throws (2026-05-05): 10 hits (diff 6–32,
clearly separated), 16 clean zero-diff misses, 2 borderline (diff
2.25 / 2.63 — just under threshold). Detector looks roughly fine but
the threshold has only ~1px of headroom against the borderline cases.

Limitations:

- **No score magnitude.** We only know "score changed", not by how
  much. Darts scoring is +1/+2/+3 depending on which ring; we'd need
  OCR or template-matched digits to log the actual increment.
- **Threshold could be ambiguous.** Two throws sat at diff=2.25 / 2.63
  — without ground truth we can't say whether those were real hits or
  background noise. OCR (next item) would resolve this.

## Open problems

1. **Bot fires at two distinct swing moments without distinguishing them.**
   Discovered 2026-05-24 from `launch_angle_deg` data on 11 labeled throws:
   - **Hits**: launch_angle -11.4° to -6.8° (forward-release moment)
   - **Misses**: launch_angle +23.7° to +24.8° (top-of-swing apex; dart
     launches upward, falls to bottom of screen — matches the user-visible
     "dart to bottom" failure mode)

   Zero overlap on launch_angle. The bot picks one or the other on each
   swing cycle based on which moment comes first after the cooldown ends.
   Template-match-rising-edge filter is a no-op (each cooldown ends with
   no prior match, so the first detection is by definition a rising edge).
   The discriminator is temporal: forward-release is a *transient* match
   (dart passes through release angle in 1-3 poll frames) while apex is a
   *sustained* match (dart pauses at the top of the swing for many frames).
   But we can't tell which we're seeing on the first matched frame — the
   distinction is only knowable from subsequent frames.

   **Apex-skip filter was tried and reverted (2026-05-24).** Hypothesis:
   apex match sustains for multiple bot-poll frames, forward release is
   transient. Implementation: wait one POLL_INTERVAL after first match,
   re-detect; skip if still matching. Result: zero `[apex-skip]` events
   across 10 live throws — both apex (+23° launches) and forward-release
   (-13° launches) matches are 1-frame at the 20ms poll rate.

   **What this rules out**: the discriminator is NOT match duration at
   bot-poll resolution. Both moments produce identical 1-frame
   template matches with overlapping conf distributions (hits 0.87-0.97,
   misses 0.71-0.98). Visual inspection of pre_throw.png for matched
   throws at near-identical release_pose (e.g. (427,324) miss vs (427,325)
   hit) shows visually indistinguishable frames.

   **Update 2026-05-24, finer sampling**: `darts-capture --interval 0.02`
   showed matches DO sustain across 5-7 polls (100-140ms) — the
   earlier "all 1-frame" finding was an artifact of the bot firing on
   frame 1 then cooldown-blocking the rest. Two streaks in one burst
   moved in opposite directions: streak 1 y=332→328 (decreasing y =
   arm ascending), streak 2 y=326→330 (increasing y = arm descending).
   The streaks also had different lead-up conf patterns: one gradual
   (0.61 → 0.68 → 0.68 → 0.87), one sudden (0.61 → 0.61 → 0.61 → 0.76).

   **Lead-up gate (commit da45a41) tried and reverted same day.** Built
   the rule "skip gradual, fire sudden" on the assumption that sudden
   onset = down-swing = hit. Live session fired 6 throws, ALL at
   launch_angle +20-23° (apex/up-swing/miss). Hypothesis was either
   backwards or didn't generalize to a different player spawn position
   (the captured streaks were observed without bot firing; we have no
   way to label which streak was hit vs miss from the capture alone).

   **What we now know with high confidence**:
   - Two distinct firing moments per swing cycle, both produce template
     matches lasting 100-140ms at 20ms sampling
   - launch_angle bimodally splits them: hits at -11..-7°, misses at
     +20..+25°
   - The visual frame at click time is indistinguishable between the two
   - Pre-fire signals tested so far (conf magnitude, sub-threshold
     lead-up, match streak length) don't reliably discriminate

   **Surviving paths (none cheap)**:
   - Label captured streaks against bot fires by running BOTH the
     bot and `darts-capture` concurrently, then correlate fire
     timestamps with capture frames. Builds the labeled dataset
     needed to train a real discriminator.
   - Tighter template specific to the down-swing dart angle (the dart
     may be at a slightly different rotation in the two moments;
     the current 9x40 px shaft+tip template is too generic).
   - Multi-template with explicit per-spawn templates so each
     player spawn gets its own calibrated release-pose.

   **Update 2026-05-24, arm-motion area gate shipped.** Per-poll motion-
   AND-white pixel count (`arm_pixel_count` in the polls table)
   discriminates cleanly on N=16 labeled fires:

       HIT  arm_pixel_count at fire: 174..197 (max 197)
       MISS arm_pixel_count at fire: 204..1665 (min 204)

   Physical interpretation: at top-of-swing apex (miss-firing moment)
   the arm is reversing direction so motion-AND-white captures more
   changed pixels. At mid-swing forward release (hit) the arm is
   moving steadily in one direction, fewer pixels change per frame.

   Gate: skip the fire when `arm_pixel_count > MAX_ARM_AREA_AT_FIRE`
   (defaulted to 210 — between observed max-hit 197 and min-miss 204,
   with safety margin). Implemented in `darts/main.py`.

   **Candidate next moves** (none cheap; all need user-driven captures or
   sub-poll-rate observation):
   - **Tighter template** that only matches the forward-release dart
     orientation. The current template is 9x40 px and apparently matches
     both swing moments. A template that includes some hand/arm context
     might disambiguate.
   - **Finer frame sampling** (sub-20ms) to see if apex is actually
     sustained when observed faster. `darts-capture` would need a
     different capture rate, and we'd need a non-firing observe-mode
     session to gather the data.
   - **Multi-template at fine dart rotations** — capture release-pose
     templates at e.g. dart rotations of -5°, 0°, +5°; fire only on the
     0° match. If apex has the dart at a slightly different rotation
     than forward release (within the current single template's
     tolerance), this would separate them.
   - **Use post-throw `launch_angle_deg` to mark training labels** —
     filter the predictor's training data to only the forward-release
     throws (launch_angle < 0). Doesn't fix the bot's firing, but
     prevents the polluted apex throws from contaminating any future
     predictor.

2. **Wind isn't yet a feature in any predictor.** Wind crops are saved
   per-throw but no model consumes them. The future release-angle
   predictor will need to encode wind state somehow (cluster by visual
   similarity, OCR the indicator if it's numeric, or feed the raw crop
   to a small CNN).
3. **No release-angle predictor at all yet.** Bot fires on any frame
   where the captured release pose template matches above threshold —
   meaning it always throws at the same arm angle, and corrections
   come only via swapping the captured release pose template. This is
   the eventual ML target.
4. **Game-over detection is heuristic.** Currently "no release pose
   matched in `GAME_OVER_NO_POSE_SEC=25s`" — fires when the dartboard
   scene is replaced. False fires possible during slow cycles; false
   negatives if the scene happens to keep matching.

## Bootstrapping order (2026-05-05)

The bot is currently in a chicken-and-egg state for any predictor
work. Hits drive variation; without hits there's no signal:

- **Bot misses → no teleport, no wind change → all `darts.db` rows
  share `(default_player_x, default_wind)` → predictor has nothing to
  fit on.**

So the priority order is forced:

1. **Get hit rate up.** Tight shaft+tip release template (shipped
   2026-05-05) was the first move — old wide template lost matches
   after the post-hit teleport, killing sessions after 1–2 throws.
   Validate with a real session: pre-fix runs were 1–2 throws then
   bail; the fix should keep sessions going for ≥10 throws.
2. **First predictor: 1D `(player_x) → optimal_release_angle`.**
   Player position varies after every successful hit. As soon as
   sessions produce 20–30 hits across varied teleport positions, fit
   a simple GP/KNN on this single feature. Wind not needed yet.
3. **Add wind as 2nd/3rd feature** when hit rate is high enough that
   wind actually changes within sessions. Until then the wind state
   is mostly the constant default and adds noise.

## Aim-quality backlog

Open ideas for raising the per-session hit rate, ordered by expected
value-per-effort. Drop entries as they ship.

- ~~**Trajectory module**~~ — shipped 2026-05-05 as
  `common.dart_trajectory`. Extracts `launch_angle_deg`, `apex_y`,
  `landing_x`, and `frames_seen` from a throw folder's flight frames
  via gray-pixel HSV mask + motion mask. Tested on synthetic frames;
  spot-checked on 3 real throws (angles -22.2°, +23.1°, -31.3°).
- ~~**Score OCR**~~ — now wired via `common.score_ocr.read_score`.
  Per-throw `score_increment` (the +1/+2/+3/+5 magnitude) is logged
  alongside the binary hit/miss diff. Template-matched digits would
  still be more reliable than tesseract; tracked under hoops'
  `metrics_backlog.md` "Higher cost" — same upgrade path applies here.
- ~~**shot_log SQLite parity with hoops**~~ — shipped 2026-05-05 as
  `minigames/darts/shot_log.py` writing to `assets/darts.db`. Schema
  has release pose, launch_angle/apex/landing, score increment, hit/
  bullseye flags, streak, code_commit. fetch_hits() returns the
  trajectory-and-outcome triples ready for predictor training.
- **Validate the new tight release template in a real session.**
  Auto-extracted shaft+tip template shipped 2026-05-05; we've tested
  it against 30 capture frames (clean separation: 0.79–1.00 at
  release angle, 0.61 elsewhere) but not yet in a live session. Run
  `uv run darts` and confirm sessions go ≥10 throws instead of
  bailing after 1–2. This is the single biggest hit-rate factor on
  the table right now.
- **1D `(player_x) → optimal_release_angle` predictor.** First
  useful predictor for darts because player position varies on every
  hit, even before wind matters. Reuses `common.predictor.GpPredictor`
  / `KnnPredictor` directly — they're 2D-input but a constant
  second arg works fine. Train against `darts.db` once we have ~20+
  hits with varied teleport positions. Doesn't need wind.
- **Continuous wind centroid features.** When wind starts changing
  within sessions (i.e. hit rate is high enough), encode wind as
  `(wind_blue_centroid_x, wind_blue_centroid_y)` — centroid of blue
  pixels in the wind crop, normalised to [-1, 1]. Plus
  `wind_blue_pixel_count` for "is wind active at all". Avoids
  enumerating discrete wind states (we don't know how many exist).
  GP interpolates naturally between observed centroids, including
  wind directions never seen before.
- **Wind-conditioned release angle.** Final form once both player_x
  and wind features are flowing. Predictor input becomes 3D:
  `(player_x, wind_centroid_x, wind_centroid_y) → optimal_release_angle`.
  Release pose is template-discrete rather than a continuous knob,
  so consuming the predicted angle takes one of:
    - (a) Multiple pre-captured templates at different angles; pick
      the closest match to predicted angle and fire on that template.
    - (b) Capture a single template at the predicted angle, swap it
      in, fire from there. Manual loop per prediction update.
- **Multi-template release matching.** Independent of predictors —
  capture release templates at e.g. 5 different sweep angles, fire
  on whichever matches first. Even before any predictor is fitted
  this gives the bot a wider effective firing window per sweep
  cycle, increasing throws-per-session and therefore data flow.
  Pairs with (a) above as the consumption path for a future
  predicted-angle output.
- **Variance-scaled adjustments** (port from hoops). When a darts
  predictor is fitted, use GP σ to decide how aggressive to be: high
  σ → either skip-the-shot-and-pick-a-different-angle or fall back
  to the captured default; low σ → trust the prediction. Less
  applicable in darts than hoops since darts lacks hoops' "hoop
  doesn't move on miss" constraint — players reset position on
  hits, so being picky about shots is less self-defeating here.
- **Click-timing audit on every minigame** — done for hoops and darts
  (2026-05-04 / 05). When adding a new minigame, audit the path from
  trigger detection to click landing for any disk writes or full-
  window grabs sneaking in. See AGENTS.md "Click timing".
- **Tighten 9-dart streak detection to bullseyes only.** With the
  +1/+2/+3/+5 stripe scoring confirmed, a bullseye gives a +5 score
  increment while regular stripes give +1/+2/+3. Once score-OCR is
  wired (next item), the streak counter can require `score_increment
  == 5` instead of any hit. Eliminates the false-fire concern on
  STEAM_SCREENSHOT_ON_NINE_DART.
- **Lift run-time toggles into the launcher GUI.** Constants like
  `STEAM_SCREENSHOT_ON_NINE_DART`, `MONITOR_FLIGHT`, `MONITOR_MODE`
  are user-facing options today only via editing source. Once there
  are 2+ such per-minigame toggles, expose them as launcher
  checkboxes / settings (alongside or replacing the existing per-bot
  buttons in `ui/launcher/bots_tab.py`). Same idea would apply to hoops'
  `RESCUE_ENABLED`, `PREDICTOR_KIND`, etc.
