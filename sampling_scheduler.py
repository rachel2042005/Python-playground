"""
Server-side cron generation for sampling tasks.

The client sends an interval (e.g. "every 6 minutes"). The server picks the
offset inside that interval (which second of each window to start at) with the
lowest conflict score against existing tasks that share hardware, and
generates the 6-field cron itself
(SECOND MINUTE HOUR DAY_OF_MONTH MONTH DAY_OF_WEEK).

Every supported interval P divides one day evenly, so every window of P seconds
looks the same. An existing run collides with a contiguous range of offsets
modulo P. Count, for each offset, how many runs it collides with (in total and
per sensor), score it, and pick the lowest.

Usage
-----
    scheduler = SamplingScheduler(SchedulerConfig())   # reads SAMPLING_* env vars
    placement = scheduler.plan(
        interval_s=6 * 60,
        hardware_ids={"H1", "H3"},
        existing_tasks=tasks_from_db,
        now=datetime.now(timezone.utc),
    )
    placement.cron        # e.g. "20 2/6 * * * *"

Times are UTC: a last_process_time stored without a time zone is read as UTC.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from croniter import croniter
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DAY_S = 86_400


class UnsupportedInterval(ValueError):
    """The interval cannot be written as an evenly spaced cron (e.g. 7 minutes)."""

    def __init__(self, interval_s: int, suggestions: Sequence[int]):
        self.interval_s = interval_s
        self.suggestions = list(suggestions)
        super().__init__(
            f"Interval {interval_s}s cannot be expressed as an evenly spaced cron. "
            f"Nearest supported intervals: {self.suggestions}"
        )


# =========================================================================== cron helpers
def supported_intervals() -> list[int]:
    """Intervals (seconds) that divide a minute, an hour or a day evenly."""
    secs = [s for s in range(1, 60) if 60 % s == 0]
    mins = [m * 60 for m in range(1, 61) if 60 % m == 0]
    hours = [h * 3600 for h in range(2, 25) if 24 % h == 0]
    return sorted(set(secs + mins + hours))


def validate_interval(interval_s: int) -> None:
    allowed = supported_intervals()
    if interval_s not in allowed:
        below = [a for a in allowed if a < interval_s][-1:]
        above = [a for a in allowed if a > interval_s][:1]
        raise UnsupportedInterval(interval_s, below + above)


def generate_cron(interval_s: int, offset_s: int) -> str:
    """Cron for 'every interval_s seconds, starting offset_s seconds into each window'."""
    sec, minute, hour = offset_s % 60, (offset_s // 60) % 60, offset_s // 3600
    if interval_s < 60:
        return f"{sec}/{interval_s} * * * * *"
    if interval_s == 60:
        return f"{sec} * * * * *"
    if interval_s <= 3600:
        return f"{sec} {minute}/{interval_s // 60} * * * *"
    if interval_s < DAY_S:
        return f"{sec} {minute} {hour}/{interval_s // 3600} * * *"
    return f"{sec} {minute} {hour} * * *"


def seconds_of_day(cron: str) -> list[int]:
    """
    All seconds-of-day at which a seconds-first cron fires. Day fields are
    ignored on purpose: treating a task as running every day can only make the
    result more cautious.
    """
    expanded = croniter(cron, second_at_beginning=True).expanded
    # croniter stores the fields as [minute, hour, dom, month, dow, second]
    minutes = _field_values(expanded[0], range(60))
    hours = _field_values(expanded[1], range(24))
    seconds = _field_values(expanded[5], range(60))
    return sorted(h * 3600 + m * 60 + s for h in hours for m in minutes for s in seconds)


def _field_values(values: Sequence[Any], full: range) -> list[int]:
    return list(full) if list(values) == ["*"] else sorted(int(v) for v in values)


# =========================================================================== configuration
class SchedulerConfig(BaseSettings):
    """
    Read from environment variables (or .env):
        SAMPLING_DURATION_SECONDS=30          required
        SAMPLING_CONFLICT_WEIGHT=1            optional
        SAMPLING_WORST_HARDWARE_WEIGHT=1      optional
    """
    model_config = SettingsConfigDict(frozen=True, env_prefix="SAMPLING_", env_file=".env", extra="ignore")

    duration_seconds: int = Field(ge=1)           # how long one sampling run occupies its hardware
    conflict_weight: float = Field(default=1.0, ge=0)
    worst_hardware_weight: float = Field(default=1.0, ge=0)


# =========================================================================== domain objects
class HardwareRef(BaseModel):
    """One entry of a task's hardware list: {"sensor_id": 1, ...}. Other keys are ignored."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: str | int = Field(validation_alias=AliasChoices("sensor_id", "id"))


class ExistingTask(BaseModel):
    """An existing sampling task from the DB (dict or ORM object). Its cron is assumed valid."""
    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: Any
    cron: str
    last_process_time: datetime | None = Field(
        default=None, validation_alias=AliasChoices("lastprocesstime", "last_process_time")
    )
    hardwares: tuple[HardwareRef, ...] = Field(validation_alias=AliasChoices("hardware", "hardwares"))

    @field_validator("last_process_time")
    @classmethod
    def _naive_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    @property
    def hardware_ids(self) -> frozenset[str | int]:
        return frozenset(h.id for h in self.hardwares)

    def next_due(self) -> datetime | None:
        """First scheduled run after the last processed one (None if never processed)."""
        if self.last_process_time is None:
            return None
        return croniter(self.cron, self.last_process_time, second_at_beginning=True).get_next(datetime)


class BusyRun(BaseModel):
    """One daily run of an existing task, as seen by the new task."""
    model_config = ConfigDict(frozen=True)

    second_of_day: int
    task_id: Any
    shared_hardware: frozenset[str | int]


class ConflictTable(BaseModel):
    """Conflicts per day for every offset in [0, period): in total and per shared sensor."""
    model_config = ConfigDict(frozen=True)

    period: int
    total: list[int]
    per_hardware: dict[str | int, list[int]]

    @classmethod
    def build(
        cls, period: int, runs: Iterable[BusyRun], hardware_ids: Iterable[str | int], duration_s: int
    ) -> ConflictTable:
        """
        A new run starting at offset phi overlaps an existing run starting at e
        (both lasting duration_s) when e - duration < phi < e + duration, i.e. a
        range of 2*duration - 1 offsets. Each range is marked in a difference
        array; one prefix sum then gives the count for every offset.
        """
        d_total = [0] * (period + 1)
        d_hw = {h: [0] * (period + 1) for h in sorted(set(hardware_ids), key=str)}

        length = 2 * duration_s - 1
        for run in runs:
            start = run.second_of_day - duration_s + 1
            cls._add_circular(d_total, start, length, period)
            for h in run.shared_hardware:
                cls._add_circular(d_hw[h], start, length, period)

        return cls(
            period=period,
            total=cls._prefix_sum(d_total, period),
            per_hardware={h: cls._prefix_sum(d, period) for h, d in d_hw.items()},
        )

    def worst(self, phi: int) -> tuple[str | int | None, int]:
        """The sensor with the most conflicts at offset phi, and that count."""
        if not self.per_hardware:
            return None, 0
        hw = max(self.per_hardware, key=lambda h: self.per_hardware[h][phi])
        return hw, self.per_hardware[hw][phi]

    def score(self, phi: int, config: SchedulerConfig) -> float:
        return config.conflict_weight * self.total[phi] + config.worst_hardware_weight * self.worst(phi)[1]

    def best_ranges(self, config: SchedulerConfig) -> tuple[float, list[tuple[int, int]]]:
        """Lowest score and the inclusive offset ranges that achieve it."""
        scores = [self.score(phi, config) for phi in range(self.period)]
        best = min(scores)
        ranges, run_start = [], None
        for phi, s in enumerate(scores + [None]):
            if s == best and run_start is None:
                run_start = phi
            elif s != best and run_start is not None:
                ranges.append((run_start, phi - 1))
                run_start = None
        return best, ranges

    @staticmethod
    def _add_circular(diff: list[int], start: int, length: int, period: int) -> None:
        """Add 1 to `length` consecutive offsets from `start`, wrapping around the circle."""
        full, rest = divmod(length, period)
        if full:
            diff[0] += full
            diff[period] -= full
        if rest:
            start %= period
            end = start + rest
            diff[start] += 1
            if end <= period:
                diff[end] -= 1
            else:
                diff[period] -= 1
                diff[0] += 1
                diff[end - period] -= 1

    @staticmethod
    def _prefix_sum(diff: list[int], period: int) -> list[int]:
        out, acc = [], 0
        for v in diff[:period]:
            acc += v
            out.append(acc)
        return out


class Placement(BaseModel):
    """The scheduler's answer for one new task."""
    model_config = ConfigDict(frozen=True)

    cron: str
    offset_s: int                          # seconds into each interval window
    first_run: datetime                    # first sampling time after `now`
    score: float                           # lowest score found (0 = conflict-free)
    conflicts_per_day: int
    conflicts_per_hardware: dict[str | int, int]
    worst_hardware: str | int | None       # None if no conflicts


# =========================================================================== service
class SamplingScheduler:
    """Chooses a cron for a new sampling task."""

    def __init__(self, config: SchedulerConfig):
        self._config = config

    def plan(
        self, interval_s: int, hardware_ids: Iterable[str | int], existing_tasks: Iterable[Any], now: datetime
    ) -> Placement:
        """
        Always places the task at the lowest score:
            score = conflict_weight       * conflicts per day (all shared sensors)
                  + worst_hardware_weight * conflicts per day on the most-hit sensor
        Among equal scores, the middle of the widest range wins (furthest from others).
        `now` must carry a time zone, e.g. datetime.now(timezone.utc).
        """
        cfg = self._config
        validate_interval(interval_s)
        if cfg.duration_seconds > interval_s:
            raise ValueError("sampling duration exceeds the interval")
        if now.tzinfo is None:
            raise ValueError("now must have a time zone, e.g. datetime.now(timezone.utc)")

        new_hw = frozenset(hardware_ids)
        tasks = [t for t in map(ExistingTask.model_validate, existing_tasks) if t.hardware_ids & new_hw]

        table = ConflictTable.build(interval_s, self._busy_runs(tasks, new_hw), new_hw, cfg.duration_seconds)
        best_score, best_ranges = table.best_ranges(cfg)

        offset = self._middle_of_widest(best_ranges, interval_s)
        cron = generate_cron(interval_s, offset)
        first_run = self._first_clear_run(cron, now, self._catch_up_windows(tasks, now))
        worst_hw, _ = table.worst(offset)

        return Placement(
            cron=cron,
            offset_s=offset,
            first_run=first_run,
            score=best_score,
            conflicts_per_day=table.total[offset],
            conflicts_per_hardware={h: counts[offset] for h, counts in table.per_hardware.items()},
            worst_hardware=worst_hw if table.total[offset] else None,
        )

    # ------------------------------------------------------------------ steps
    @staticmethod
    def _busy_runs(tasks: Iterable[ExistingTask], new_hw: frozenset[str | int]) -> list[BusyRun]:
        return [
            BusyRun(second_of_day=second, task_id=task.id, shared_hardware=task.hardware_ids & new_hw)
            for task in tasks
            for second in seconds_of_day(task.cron)
        ]

    @staticmethod
    def _middle_of_widest(ranges: Sequence[tuple[int, int]], period: int) -> int:
        """Middle of the widest range; a range touching both ends continues around the circle."""
        gaps = [(lo, hi - lo + 1) for lo, hi in ranges]  # (start, length)
        if len(gaps) > 1 and ranges[0][0] == 0 and ranges[-1][1] == period - 1:
            last_start, last_len = gaps.pop()
            _, first_len = gaps.pop(0)
            gaps.append((last_start, last_len + first_len))
        start, length = max(gaps, key=lambda g: (g[1], -g[0]))
        return (start + (length - 1) // 2) % period

    def _catch_up_windows(self, tasks: Iterable[ExistingTask], now: datetime) -> list[tuple[datetime, datetime]]:
        """A task that is behind is assumed to run one catch-up immediately, keeping its hardware busy."""
        duration = timedelta(seconds=self._config.duration_seconds)
        return [(now, now + duration) for t in tasks if (due := t.next_due()) is not None and due <= now]

    def _first_clear_run(self, cron: str, now: datetime, blocked: Sequence[tuple[datetime, datetime]]) -> datetime:
        duration = timedelta(seconds=self._config.duration_seconds)
        runs = croniter(cron, now, second_at_beginning=True)
        while True:
            start = runs.get_next(datetime)
            if all(not (start < b_end and b_start < start + duration) for b_start, b_end in blocked):
                return start
