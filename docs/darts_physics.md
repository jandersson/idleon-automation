# Darts: the game's own rules

Read from the game's script on 2026-12-30 and checked against recorded
throws. `minigames/darts/physics.py` implements them. Don't fit models to
anything on this page.

Units: game px (window y = game y + 32), degrees with + pointing down, ticks
of 10 ms. `h` = hits so far this game. The game clock `T` runs at 65 degrees
per second, the same clock as in hoops.

## The throw

- **Arm angle** = (38 + 15h/(h+30)) · sin(w·T + 255.6·score) − 20, with
  w = 1.5 + (2.1 + max(0, (h−50)/75)) · h/(h+25). A full swing takes 3.7 s at
  the start, 2.2 s after 25 hits, 1.9 s after 50 and 1.5 s after 100. The
  score term makes the arm jump when points come in.
- **A click throws at once**, along the arm, at 5.2 px per tick. The tip
  starts at (platform x + 117, platform y + 72·sin(angle) − 56).
- **Each tick:** x += vx, y += vy, vy += 0.033 + wind_y/750,
  vx = max(1, vx + wind_x/600).
- **It lands** at the first x ≥ 916. Off the board (y < 89 or > 495) is a miss.

## The board

| Game y | Stripe | Points | Counts as a miss after |
|---|---|---|---|
| below 161, above 423 | gray | 1 | 10 hits |
| 161–220, 364–423 | tan | 2 | 26 hits |
| 220–272, 312–364 | green | 3 | never |
| 272–312 | red | 5 | never |

A dart within 2 px of an edge between stripes bounces off one time in ten,
which is a miss.

- A game starts with 3 lives. A miss costs one, but not while the score is 0.
- Every third bullseye in a row: +5 points and a life. Every ninth: another
  +20 points, 2 lives and the Nine Dart trophy. The score then steps by 10
  or 30. All four +10 steps in the log follow two +5 steps (#78 had thrown
  them out as misreads).

## Between throws

- The platform moves on every hit and never on a miss (989 of 989 recorded
  throws). The bot counts hits by that, not by the score digits.
- Every 6 hits the wind changes: 60% a new one (always, if there was none),
  otherwise none. Each part of it is up to 30·h/(h+40) mph.
- The panel shows the wind speed rounded up. The wind blows **the way the
  arrow points**: 26 of 26 wind states in the recordings. `parse_wind` reports
  the opposite direction. The E[stripe] GP was trained on that, so it stays;
  the physics aim uses `physics.read_wind`.

## How well it fits

- 434 recorded flights: the path fits within 0.2 px (median; 95% within
  0.3 px).
- The stripe it calls is the one that scored in 378 of 398 throws. 19 of the
  other 20 landed within 4 px of a wire.
- Arm swing: 175 of 178 recorded swings fit. An early stretch of a swing
  predicts the later frames without bias.
- Simulated games with the script's own spawns, wind and lives, by how far
  off the clicks land (standard deviation):

| Click spread | Median score |
|---|---|
| 6–10 ms | games run past 600 throws |
| 16 ms | 1,046 |
| 20 ms | 715 |
| 30 ms | 334 |
| 45 ms | 150 |

The best game with the older aim is 171. A bullseye leaves about 59 ms to
click at the start, 29 ms after 25 hits and 18 ms after 100, so the click
timing decides how far a game goes. The bot measures the delay from click to
throw on each flight (`throw_delay_ms`) and corrects for it.

## Limits

- At a window width of 959 px the game draws its text stretched and the wind
  speed can't be read (240 of 373 throws in those sessions). Windy throws
  then use the older aim.
- Pixel constants are for the 960x572 window.
