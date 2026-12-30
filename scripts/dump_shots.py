"""Export an aggregated snapshot of shots.db to a tracked JSON file.

The DB is tracked in git too (since 2026-06-11, for cross-machine
work), but the snapshot remains useful as a human-readable aggregate:
reviewers see what data the predictor was fit on and how make rates
evolve without opening the binary DB.

Run: `uv run python scripts/dump_shots.py`
Writes: minigames/hoops/assets/shots_snapshot.json
"""
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
DB_PATH = ROOT / "minigames" / "hoops" / "assets" / "shots.db"
OUT_PATH = ROOT / "minigames" / "hoops" / "assets" / "shots_snapshot.json"

MAKE_COLUMNS = ("hoop_x", "hoop_y", "platform_y", "offset", "target_y",
                "clamped", "direction", "required_direction")
# Added to the schema over time: a DB opened before _migrate ran lacks them.
LATE_MAKE_COLUMNS = (
    "perturbation", "lives_diff",
    "ball_apex_y", "ball_x_at_rim_height", "ball_landing_x",
    "window_w", "window_h",
    "score_before_int", "score_after_int", "score_increment",
    "predicted_offset", "code_commit", "predictor_kind",
)


def _sessions(conn, cols: set[str], gameplay: str) -> list[dict]:
    # Explore shots (free-shot bob-range sampling while the start prompt
    # is up, #37) are deliberately wild — exclude-able counts let
    # reviewers compute a make rate that isn't diluted by
    # data-collection shots. NULL target_source (pre-2026-06-09 rows)
    # counts as non-explore.
    explore = "target_source = 'explore'" if "target_source" in cols else "0"
    return [
        {
            "started": row["session_started"],
            "shots": row["n"],
            "makes": int(row["makes"] or 0),
            "explore_shots": row["explore_shots"],
            "explore_makes": row["explore_makes"],
        }
        for row in conn.execute(
            "SELECT session_started, COUNT(*) AS n, SUM(made) AS makes, "
            f"SUM(CASE WHEN {explore} THEN 1 ELSE 0 END) AS explore_shots, "
            f"SUM(CASE WHEN {explore} AND made = 1 THEN 1 ELSE 0 END) AS explore_makes "
            f"FROM shots WHERE {gameplay} GROUP BY session_started ORDER BY session_started"
        )
    ]


def _makes(conn, cols: set[str], gameplay: str) -> list[dict]:
    wanted = [*MAKE_COLUMNS, *(c for c in LATE_MAKE_COLUMNS if c in cols)]
    select = ", ".join(f'"{c}"' for c in wanted)
    return [dict(row) for row in conn.execute(
        f"SELECT {select} FROM shots WHERE made = 1 AND {gameplay} "
        "ORDER BY hoop_x, hoop_y, platform_y"
    )]


def _buckets(conn, cols: set[str], gameplay: str) -> list[dict]:
    """Per-(hoop_x, hoop_y) bucket aggregate so reviewers can spot stuck
    positions without iterating raw rows. Buckets are ±5px. last_session
    is the most recent session that fired into the bucket — it lets a
    reviewer distinguish an actively-failing zone from an old 0-make
    bucket that simply hasn't been revisited (the cumulative shots/makes
    alone can't: a stale bucket and a stuck one look identical). See the
    #43 review false-alarms.

    shots/makes blend EVERY predictor the bucket was ever fired with —
    including the long-since-superseded trajectory_gp/knn/gp and pre-model
    NULL rows that make at ~14% in the hard mid-band. That makes a bucket
    look pesky even where the current default (make_prob) does ~64% (the
    2026-06-15 (588,340) "26%" false alarm). mp_shots/mp_makes count only
    make_prob and physics rows (the default aims since June 2026), so reviewers can read the CURRENT bot's make rate per
    bucket instead of the predictor-blended one. (0 when the DB predates
    the predictor_kind column.)"""
    kind = "predictor_kind" if "predictor_kind" in cols else "NULL AS predictor_kind"
    buckets: dict[tuple[int, int], dict] = {}
    for row in conn.execute(
        f"SELECT hoop_x, hoop_y, made, session_started, {kind} FROM shots "
        f"WHERE hoop_x IS NOT NULL AND {gameplay}"
    ):
        bx = (row["hoop_x"] // 10) * 10
        by = (row["hoop_y"] // 10) * 10
        b = buckets.setdefault((bx, by), {
            "hoop_x_bucket": bx, "hoop_y_bucket": by,
            "shots": 0, "makes": 0, "mp_shots": 0, "mp_makes": 0,
            "last_session": None})
        made = bool(row["made"])
        b["shots"] += 1
        b["makes"] += made
        if row["predictor_kind"] in ("make_prob", "physics"):
            b["mp_shots"] += 1
            b["mp_makes"] += made
        session = row["session_started"]
        if session and (b["last_session"] is None or session > b["last_session"]):
            b["last_session"] = session
    return [buckets[key] for key in sorted(buckets)]


def _vy_coverage(conn, cols: set[str], gameplay: str) -> list[dict]:
    """#38 data-readiness view: velocity-instrumented rows by firing
    direction x hoop region (region cuts mirror the direction-policy
    thresholds in minigames/hoops/main.py at time of writing). The
    make-probability model needs positives in the hard regions under
    dir=down before a fit is meaningful."""
    if "platform_vy" not in cols:
        return []
    return [
        {
            "required_direction": row["required_direction"],
            "region": row["region"],
            "shots": row["n"],
            "makes": int(row["makes"] or 0),
        }
        for row in conn.execute(
            "SELECT required_direction, "
            "CASE WHEN hoop_y >= 530 THEN 'low' "
            "     WHEN hoop_x <= 640 THEN 'band' "
            "     ELSE 'mid_far' END AS region, "
            "COUNT(*) AS n, SUM(made) AS makes "
            f"FROM shots WHERE platform_vy IS NOT NULL AND {gameplay} "
            "GROUP BY required_direction, region"
        )
    ]


def main() -> None:
    if not DB_PATH.exists():
        print(f"No DB at {DB_PATH} — nothing to dump.", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cols = {r[1] for r in conn.execute("PRAGMA table_info(shots)")}
    # Non-gameplay experiment rows (#8) must not dilute the snapshot's
    # make-rate or appear in the per-session/bucket views — the snapshot
    # is a gameplay aggregate. Guarded: older DBs may predate the column.
    gameplay = "experiment_label IS NULL" if "experiment_label" in cols else "1"

    total_shots, total_makes = conn.execute(
        f"SELECT COUNT(*), COUNT(CASE WHEN made = 1 THEN 1 END) FROM shots WHERE {gameplay}"
    ).fetchone()
    snapshot = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_shots": total_shots,
        "total_makes": total_makes,
        "make_rate": round(total_makes / total_shots, 3) if total_shots else 0,
        "sessions": _sessions(conn, cols, gameplay),
        "buckets": _buckets(conn, cols, gameplay),
        "makes": _makes(conn, cols, gameplay),
        "vy_coverage": _vy_coverage(conn, cols, gameplay),
    }
    OUT_PATH.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(f"Wrote {len(snapshot['makes'])} makes, {len(snapshot['sessions'])} sessions, "
          f"{len(snapshot['buckets'])} buckets to {OUT_PATH}")


if __name__ == "__main__":
    main()
