import random
from bisect import bisect_left
from datetime import datetime, timedelta, timezone

from types import SimpleNamespace

import pytest
from croniter import croniter
from pydantic import ValidationError

from sampling_scheduler import (
    DAY_S,
    ConflictTable,
    BusyRun,
    ExistingTask,
    SamplingScheduler,
    SchedulerConfig,
    UnsupportedInterval,
    generate_cron,
    seconds_of_day,
    supported_intervals,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 17, 11, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch):
    """No SAMPLING_* variables from the machine running the tests."""
    import os
    for name in list(os.environ):
        if name.upper().startswith("SAMPLING_"):
            monkeypatch.delenv(name)


def config(duration=1, **kw):
    return SchedulerConfig(duration_seconds=duration, _env_file=None, **kw)


def scheduler(duration=1, **kw):
    return SamplingScheduler(config(duration, **kw))


def record(tid, cron, hw, last=None):
    """Same shape as a record fetched from the DB."""
    return {"id": tid, "cron": cron, "last_process_time": last, "hardwares": [{"id": h} for h in hw]}


# --------------------------------------------------------------- brute-force oracle (croniter enumeration)
def windows(cron, duration, start, hours=50):
    it = croniter(cron, start - timedelta(seconds=1), second_at_beginning=True)
    end = start + timedelta(hours=hours)
    out = []
    while (t := it.get_next(datetime)) < end:
        out.append((t, t + timedelta(seconds=duration)))
    return out


def overlaps(a, b):
    events = sorted([(s, e, 0) for s, e in a] + [(s, e, 1) for s, e in b])
    last_end = {0: None, 1: None}
    for s, e, side in events:
        other = last_end[1 - side]
        if other is not None and s < other:
            return True
        last_end[side] = max(last_end[side] or e, e)
    return False


def assert_no_conflict(placement, duration, records, hw):
    start = NOW.replace(hour=0, minute=0)
    mine = windows(placement.cron, duration, start)
    for r in records:
        if {h["id"] for h in r["hardwares"]} & set(hw):
            assert not overlaps(mine, windows(r["cron"], duration, start)), (placement.cron, r["cron"])


def oracle_counts(interval, duration, records, new_hw):
    """Brute force: per offset, overlapping run pairs per day (total, per sensor)."""
    midnight = NOW.replace(hour=0, minute=0)
    per_task = []
    for r in records:
        shared = sorted({h["id"] for h in r["hardwares"]} & new_hw)
        if not shared:
            continue
        w = [((s - midnight).total_seconds(), (e - midnight).total_seconds())
             for s, e in windows(r["cron"], duration, midnight - timedelta(days=1), hours=72)]
        per_task.append(([a for a, _ in w], w, shared))
    out = []
    for phi in range(interval):
        total, hw = 0, {h: 0 for h in new_hw}
        for k in range(DAY_S // interval):
            s0 = phi + k * interval
            for starts, w, shared in per_task:
                i = bisect_left(starts, s0 - duration)
                while i < len(w) and w[i][0] < s0 + duration:
                    if w[i][1] > s0:
                        total += 1
                        for h in shared:
                            hw[h] += 1
                    i += 1
        out.append((total, hw))
    return out


# --------------------------------------------------------------- configuration (pydantic-settings)
def test_config_reads_environment(monkeypatch):
    monkeypatch.setenv("SAMPLING_DURATION_SECONDS", "30")
    monkeypatch.setenv("SAMPLING_WORST_HARDWARE_WEIGHT", "2")
    cfg = SchedulerConfig(_env_file=None)
    assert (cfg.duration_seconds, cfg.conflict_weight, cfg.worst_hardware_weight) == (30, 1, 2)


def test_config_reads_dotenv_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("SAMPLING_DURATION_SECONDS=45\n")
    assert SchedulerConfig(_env_file=env_file).duration_seconds == 45


def test_explicit_values_override_environment(monkeypatch):
    monkeypatch.setenv("SAMPLING_DURATION_SECONDS", "30")
    assert config(10).duration_seconds == 10


@pytest.mark.parametrize("value", [None, "", "abc", "0", "-5"])
def test_missing_or_invalid_duration_fails_loudly(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("SAMPLING_DURATION_SECONDS", value)
    with pytest.raises(ValidationError):
        SchedulerConfig(_env_file=None)


@pytest.mark.parametrize("bad", [{"conflict_weight": -1}, {"worst_hardware_weight": -0.5}])
def test_negative_weights_are_rejected(bad):
    with pytest.raises(ValidationError):
        config(10, **bad)


def test_config_is_immutable():
    with pytest.raises(ValidationError):
        config(10).duration_seconds = 3


def test_naive_last_process_time_is_utc():
    t = ExistingTask.model_validate(record("A", "0 0 3 * * *", ["H1"], last="2026-12-17T10:59:00"))
    assert t.last_process_time == datetime(2026, 12, 17, 10, 59, tzinfo=UTC)


def test_now_without_timezone_is_rejected():
    with pytest.raises(ValueError, match="time zone"):
        scheduler(5).plan(360, {"H1"}, [], datetime.now())


def test_first_run_is_after_now():
    now = datetime.now(UTC)
    p = scheduler(5).plan(360, {"H1"}, [], now)
    assert now < p.first_run <= now + timedelta(seconds=360)


def test_longer_duration_widens_the_blocked_range():
    runs = [BusyRun(second_of_day=220, task_id="A", shared_hardware=frozenset({"H1"}))]
    short = ConflictTable.build(360, runs, {"H1"}, duration_s=1)
    long = ConflictTable.build(360, runs, {"H1"}, duration_s=150)
    assert [phi for phi in range(360) if short.total[phi]] == [220]
    # 220-150+1 = 71 .. 220+150-1 = 369 -> 71..359 and 0..9
    assert [phi for phi in range(360) if long.total[phi]] == list(range(0, 10)) + list(range(71, 360))


# --------------------------------------------------------------- DB records (pydantic validation)
def test_record_parsing():
    rec = record("A", "0 * * * * *", ["H1", "H2"], last="2026-12-17T10:00:00")
    rec["unrelated_column"] = 123                       # extra DB columns are ignored
    t = ExistingTask.model_validate(rec)
    assert t.hardware_ids == {"H1", "H2"}
    assert t.last_process_time == datetime(2026, 12, 17, 10, tzinfo=UTC)


def test_orm_objects_are_accepted():
    row = SimpleNamespace(id=7, cron="0 * * * * *", last_process_time=None,
                          hardwares=[SimpleNamespace(id="H1")])
    p = scheduler().plan(60, {"H1"}, [row], NOW)
    assert p.score == 0 and p.offset_s != 0           # second 0 is taken by the ORM row


def test_integer_hardware_ids():
    tasks = [{"id": 1, "cron": "0 * * * * *", "hardwares": [{"id": 10}, {"id": 11}]}]
    p = scheduler(5).plan(60, {10}, tasks, NOW)
    assert p.score == 0 and set(p.conflicts_per_hardware) == {10}
    assert 5 <= p.offset_s <= 55                      # 56..59 and 0..4 collide with second 0


@pytest.mark.parametrize("bad", [
    {"id": 1, "cron": "0 * * * * *"},                              # hardwares missing
    {"id": 1, "cron": "0 * * * * *", "hardwares": [{"name": "H1"}]},  # hardware without id
    {"cron": "0 * * * * *", "hardwares": [{"id": "H1"}]},          # task without id
])
def test_invalid_db_records_raise_validation_error(bad):
    with pytest.raises(ValidationError):
        ExistingTask.model_validate(bad)


def test_placement_serialises_to_json():
    p = scheduler(30).plan(360, {"H1"}, [record("A", "40 3/6 * * * *", ["H1"])], NOW)
    assert '"cron":"' in p.model_dump_json()


def test_only_tasks_sharing_hardware_are_considered():
    # B shares nothing with {H1, H3}; if it were counted, every second would collide
    tasks = [record("A", "0 * * * * *", ["H1", "H2"]),
             record("B", "* * * * * *", ["H2", "H4"]),
             record("C", "30 * * * * *", ["H3"])]
    p = scheduler().plan(60, {"H1", "H3"}, tasks, NOW)
    assert p.score == 0 and p.offset_s not in (0, 30)


def test_unrelated_hardware_never_blocks():
    tasks = [record("X", "* * * * * *", ["H7"])]  # saturates H7 only
    p = scheduler().plan(60, {"H1"}, tasks, NOW)
    assert p.score == 0 and p.conflicts_per_hardware == {"H1": 0}


# --------------------------------------------------------------- cron helpers
@pytest.mark.parametrize("cron", [
    "40 3/6 * * * *", "0 4/6 * * * *", "0 3/7 * * * *",
    "*/20 * * * * *", "0 0/15 9-17 * * *", "5 59 23 * * *",
])
def test_profile_matches_croniter_enumeration(cron):
    midnight = datetime(2026, 1, 1, tzinfo=UTC)
    brute = [(t - midnight).seconds for t, _ in windows(cron, 1, midnight, hours=24)]
    assert seconds_of_day(cron) == brute


def test_uneven_legacy_step_is_modelled_exactly():
    mins = sorted({s // 60 % 60 for s in seconds_of_day("0 3/7 * * * *")})
    assert mins == [3, 10, 17, 24, 31, 38, 45, 52, 59]


def test_generate_cron_shapes():
    assert generate_cron(360, 220) == "40 3/6 * * * *"
    assert generate_cron(60, 7) == "7 * * * * *"
    assert generate_cron(15, 4) == "4/15 * * * * *"
    assert generate_cron(7200, 3600 + 125) == "5 2 1/2 * * *"
    assert generate_cron(86400, 3 * 3600) == "0 0 3 * * *"


def test_duration_longer_than_interval_is_rejected():
    with pytest.raises(ValueError, match="exceeds"):
        scheduler(90).plan(60, {"H1"}, [], NOW)


def test_unsupported_interval_suggests_nearest():
    with pytest.raises(UnsupportedInterval) as err:
        scheduler().plan(7 * 60, {"H1"}, [], NOW)
    assert err.value.suggestions == [360, 600]
    assert 420 not in supported_intervals()


# --------------------------------------------------------------- placement
def test_brief_example_20s_gap_is_a_conflict_with_30s_runs():
    tasks = [record("A", "40 3/6 * * * *", ["H1"])]
    p = scheduler(30).plan(360, {"H1"}, tasks, NOW)
    assert p.score == 0 and p.cron != "0 4/6 * * * *"
    assert_no_conflict(p, 30, tasks, {"H1"})


def test_different_intervals():
    tasks = [record("A", "0 0/10 * * * *", ["H1"]),
             record("B", "30 1/4 * * * *", ["H1", "H9"])]
    p = scheduler(20).plan(360, {"H1"}, tasks, NOW)
    assert p.score == 0
    assert_no_conflict(p, 20, tasks, {"H1"})


def test_run_crossing_midnight():
    tasks = [record("A", "50 59 23 * * *", ["H1"])]  # busy 23:59:50 -> 00:00:10
    p = scheduler(20).plan(60, {"H1"}, tasks, NOW)
    assert p.offset_s == 20                           # free 10..30 -> middle
    assert_no_conflict(p, 20, tasks, {"H1"})


def test_saturated_hardware_still_places_at_lowest_score():
    tasks = [record("A", "0/2 * * * * *", ["H1"])]   # no conflict-free second exists
    p = scheduler(2).plan(60, {"H1"}, tasks, NOW)
    assert p.conflicts_per_day == 1440 and p.worst_hardware == "H1"
    assert p.offset_s % 2 == 0                        # even seconds hit 1 run, odd ones hit 2


# With 30 s runs on a 60 s interval:
#   offset 0  -> A, B, C : 3 conflicts spread over H1, H2, H3 (worst sensor 1)
#   offset 30 -> D, E    : 2 conflicts, both on H1           (worst sensor 2)
#   any other offset hits all five
SPREAD_VS_CONCENTRATED = [
    record("A", "0 * * * * *", ["H1"]),
    record("B", "0 * * * * *", ["H2"]),
    record("C", "0 * * * * *", ["H3"]),
    record("D", "30 * * * * *", ["H1"]),
    record("E", "30 * * * * *", ["H1"]),
]


def test_worst_sensor_weight_prefers_spreading_conflicts():
    p = scheduler(30, conflict_weight=1, worst_hardware_weight=2).plan(
        60, {"H1", "H2", "H3"}, SPREAD_VS_CONCENTRATED, NOW)
    # spread: 3*1440 + 2*1440 = 7200   vs   concentrated: 2*1440 + 2*2880 = 8640
    assert p.offset_s == 0 and p.score == 7200
    assert p.conflicts_per_hardware == {"H1": 1440, "H2": 1440, "H3": 1440}


def test_conflict_count_only_prefers_fewer_conflicts():
    p = scheduler(30, conflict_weight=1, worst_hardware_weight=0).plan(
        60, {"H1", "H2", "H3"}, SPREAD_VS_CONCENTRATED, NOW)
    assert p.offset_s == 30 and p.conflicts_per_day == 2880 and p.worst_hardware == "H1"


# --------------------------------------------------------------- last_process_time
def test_overdue_task_pushes_first_run_back():
    # A runs daily at 03:00 but was last processed 2 days ago -> catch-up assumed at now for 20 s
    now = NOW + timedelta(seconds=15)
    tasks = [record("A", "0 0 3 * * *", ["H1"], last=NOW - timedelta(days=2))]
    p = scheduler(20).plan(60, {"H1"}, tasks, now)
    assert p.cron == "30 * * * * *"                   # free 20..40 -> middle
    # 11:00:30 overlaps the catch-up run 11:00:15-11:00:35 -> skip to 11:01:30
    assert p.first_run == NOW + timedelta(seconds=90)


def test_up_to_date_task_does_not_delay_start():
    tasks = [record("A", "0 0 3 * * *", ["H1"], last=(NOW - timedelta(minutes=1)).isoformat())]
    p = scheduler(20).plan(60, {"H1"}, tasks, NOW + timedelta(seconds=15))
    assert p.first_run == NOW + timedelta(seconds=30)


# --------------------------------------------------------------- randomised check against brute force
def test_randomised_lowest_score_against_bruteforce():
    rng = random.Random(7)
    steps = [2, 3, 4, 5, 6, 7, 10, 12, 15, 20, 30]
    for _ in range(12):
        hw_pool = ["H1", "H2", "H3", "H4"]
        tasks = [
            record(f"T{i}", f"{rng.randrange(60)} {rng.randrange(s)}/{s} * * * *",
                   rng.sample(hw_pool, rng.randint(1, 2)))
            for i, s in enumerate(rng.choices(steps, k=rng.randint(1, 10)))
        ]
        new_hw = set(rng.sample(hw_pool, rng.randint(1, 2)))
        interval = rng.choice([60, 120, 180, 300, 360])
        duration = rng.randint(1, min(45, interval))

        p = scheduler(duration, worst_hardware_weight=2).plan(interval, new_hw, tasks, NOW)
        oracle = oracle_counts(interval, duration, tasks, new_hw)
        scores = [tot + 2 * max(hw.values()) for tot, hw in oracle]

        assert p.score == min(scores)
        assert (p.conflicts_per_day, p.conflicts_per_hardware) == oracle[p.offset_s]
        if p.conflicts_per_day == 0:
            assert_no_conflict(p, duration, tasks, new_hw)


def test_db_shape_with_sensor_id_and_lastprocesstime():
    rec = {"id": 101, "name": "temperature", "cron": "40 3/6 * * * *", "lastprocesstime": "2026-12-19T10:27:40",
           "hardware": [{"sensor_id": 1, "name": "thermo-A"}, {"sensor_id": 2, "name": "thermo-B"}]}
    t = ExistingTask.model_validate(rec)
    assert t.hardware_ids == {1, 2}
    assert t.last_process_time == datetime(2026, 12, 19, 10, 27, 40, tzinfo=UTC)
