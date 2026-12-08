"""Replay synthetic activity streams to produce causal pause features."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import math
from typing import Mapping, Sequence

US_PER_SECOND = 1_000_000


def seconds_to_us(value: object) -> int:
    """Convert decimal seconds to integer microseconds without rounding."""
    if isinstance(value, bool):
        raise ValueError("A boolean is not a timestamp")
    try:
        number = Decimal(str(value)) * US_PER_SECOND
    except (InvalidOperation, ValueError) as error:
        raise ValueError("Invalid timestamp") from error
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError("Time must be finite, nonnegative and exact to the microsecond")
    return int(number)


def validate_us(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Internal times must be nonnegative integer microseconds")


@dataclass(frozen=True)
class ActivityObservation:
    """A confirmed two-channel event with distinct source, confirmation and availability times."""
    event_id: str
    session_id: str
    occurred_at_us: int
    confirmed_at_us: int
    available_at_us: int
    active: tuple[bool, bool] | None
    kind: str = "activity"

    def __post_init__(self) -> None:
        if not self.event_id or not self.session_id:
            raise ValueError("Event and session identifiers must be nonempty")
        for value in (self.occurred_at_us, self.confirmed_at_us, self.available_at_us):
            validate_us(value)
        if not self.occurred_at_us <= self.confirmed_at_us <= self.available_at_us:
            raise ValueError("Event, confirmation and availability times must be ordered")
        if self.kind not in {"activity", "mask", "eof"}:
            raise ValueError("Unknown observation kind")
        if self.kind == "activity":
            if (not isinstance(self.active, tuple) or len(self.active) != 2
                    or any(type(x) is not bool for x in self.active)):
                raise ValueError("Activity requires a boolean for each of two channels")
        elif self.active is not None:
            raise ValueError("Boundary and end events carry no activity state")


@dataclass(frozen=True)
class Prior:
    """A fixed engineering prior kept separate from observed pauses."""
    mean_s: float = 0.5
    variance_s2: float = 0.04
    strength: float = 2.0

    def __post_init__(self) -> None:
        for value in (self.mean_s, self.variance_s2, self.strength):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Prior values must be finite and nonnegative")
        if self.strength == 0:
            raise ValueError("The cold-start prior must have positive weight")


@dataclass
class Moments:
    """Welford sample statistics kept separately from the prior."""
    n: int = 0
    mean_s: float = 0.0
    m2_s2: float = 0.0
    last_available_at_us: int | None = None
    last_updated_at_us: int | None = None

    def add(self, duration_s: float, available_at_us: int, updated_at_us: int) -> None:
        if (isinstance(duration_s, bool) or not math.isfinite(duration_s)
                or duration_s <= 0):
            raise ValueError("Pause duration must be finite and positive")
        validate_us(available_at_us)
        validate_us(updated_at_us)
        if updated_at_us < available_at_us:
            raise ValueError("State cannot update before the event is available")
        if self.last_available_at_us is not None and available_at_us < self.last_available_at_us:
            raise ValueError("State updates cannot backdate history")
        new_n = self.n + 1
        difference = duration_s - self.mean_s
        new_mean = self.mean_s + difference / new_n
        new_m2 = self.m2_s2 + difference * (duration_s - new_mean)
        if not math.isfinite(new_mean) or not math.isfinite(new_m2) or new_m2 < 0:
            raise ValueError("Invalid or overflowing statistics")
        self.n, self.mean_s, self.m2_s2 = new_n, new_mean, new_m2
        self.last_available_at_us = available_at_us
        self.last_updated_at_us = updated_at_us

    def snapshot(self, prior: Prior) -> dict:
        return {
            "n": self.n,
            "empirical_mean_s": self.mean_s if self.n else None,
            "sample_variance_s2": self.m2_s2 / (self.n - 1) if self.n >= 2 else None,
            "m2_s2": self.m2_s2,
            "prior_mean_s": prior.mean_s,
            "prior_variance_s2": prior.variance_s2,
            "effective_mean_s": (prior.strength * prior.mean_s + self.n * self.mean_s)
                                / (prior.strength + self.n),
            "last_available_at_us": self.last_available_at_us,
            "last_updated_at_us": self.last_updated_at_us,
        }


@dataclass(frozen=True)
class PendingPause:
    user_key: str
    start_us: int
    offset_confirmed_at_us: int
    offset_available_at_us: int


@dataclass(frozen=True)
class CompletedPause:
    event_id: str
    user_key: str
    start_us: int
    end_us: int
    confirmed_at_us: int
    available_at_us: int


class CausalReplay:
    """Consume available two-speaker activity. Callers synchronize channel watermarks."""
    def __init__(self, session_id: str, users: tuple[str, str] = ("A", "B"),
                 prior: Prior | None = None) -> None:
        self.prior = prior or Prior()
        self.reset(session_id, users)

    def reset(self, session_id: str, users: tuple[str, str] | None = None) -> None:
        selected = users if users is not None else getattr(self, "users", ("A", "B"))
        if (not isinstance(session_id, str) or not session_id
                or not isinstance(selected, tuple) or len(selected) != 2
                or any(not isinstance(x, str) or not x for x in selected)
                or selected[0] == selected[1]):
            raise ValueError("A session identifier and two distinct speaker keys are required")
        self.session_id, self.users = session_id, selected
        self._stats = {u: Moments() for u in selected}
        self._seen: dict[str, ActivityObservation] = {}
        self._completed_ids: set[str] = set()
        self._active: tuple[bool, bool] | None = None
        self._pending: PendingPause | None = None
        self._observed_through_us: int | None = None
        self._last_arrival_us: int | None = None
        self._last_observation: ActivityObservation | None = None
        self._last_prediction_us: int | None = None
        self._closed = False

    def state(self, user_key: str) -> dict:
        """Return a diagnostic snapshot of current state. Use step to predict."""
        return self._stats[user_key].snapshot(self.prior)

    def step(self, prediction_at_us: int, observations: Sequence[ActivityObservation] = (),
             predict_users: Sequence[str] | None = None) -> dict:
        """Process a tick atomically. Combine same-tick speaker queries in one call."""
        validate_us(prediction_at_us)
        if self._last_prediction_us is not None and prediction_at_us <= self._last_prediction_us:
            raise ValueError("Processing ticks must increase strictly. Combine queries at the same tick")
        selected = tuple(self.users if predict_users is None else predict_users)
        if len(set(selected)) != len(selected) or any(u not in self.users for u in selected):
            raise ValueError("Duplicate or unknown speaker")
        staged = deepcopy(self)
        result = staged._step(prediction_at_us, tuple(observations), selected)
        self.__dict__.update(staged.__dict__)
        return result

    def _ingest(self, obs: ActivityObservation, now: int, audit: list[dict]) -> CompletedPause | None:
        if not isinstance(obs, ActivityObservation):
            raise ValueError("Expected an ActivityObservation")
        if obs.session_id != self.session_id or obs.available_at_us > now:
            raise ValueError("Wrong session or observation unavailable at this tick")
        if obs.event_id in self._seen:
            if self._seen[obs.event_id] != obs:
                raise ValueError("Conflicting payload for an existing event identifier")
            audit.append({"action": "duplicate_ignored", "event_id": obs.event_id, "at_us": now})
            return None
        if self._closed:
            raise ValueError("Reset the engine before processing events after end of stream")
        if self._last_arrival_us is not None and obs.available_at_us < self._last_arrival_us:
            raise ValueError("Observations must arrive in availability order")
        if self._observed_through_us is not None:
            if obs.occurred_at_us < self._observed_through_us:
                raise ValueError("Source times must increase. Synchronize channel watermarks upstream")
            if obs.occurred_at_us == self._observed_through_us:
                last = self._last_observation
                if last is None or (last.kind, last.active) != (obs.kind, obs.active):
                    raise ValueError("Conflicting activity at the same source timestamp")
        self._seen[obs.event_id] = obs
        self._last_arrival_us = obs.available_at_us
        self._observed_through_us = obs.occurred_at_us
        self._last_observation = obs
        audit.append({"action": "observation", **asdict(obs), "ingested_at_us": now})
        if obs.kind in {"mask", "eof"}:
            if self._pending is not None:
                audit.append({"action": "pause_censored", "reason": obs.kind,
                              "user_key": self._pending.user_key, "at_us": now})
            self._pending, self._active = None, None
            self._closed = obs.kind == "eof"
            return None
        old, new = self._active, obs.active
        self._active = new
        if old is None:
            return None  # Initial silence has no observed exclusive-speech offset.
        if new == (False, False):
            if sum(old) == 1:
                user = self.users[old.index(True)]
                self._pending = PendingPause(user, obs.occurred_at_us,
                                             obs.confirmed_at_us, obs.available_at_us)
            return None
        pending = self._pending
        self._pending = None
        if old != (False, False) or pending is None:
            return None
        if sum(new) != 1:
            audit.append({"action": "pause_excluded", "reason": "overlap", "at_us": now})
            return None
        resumed = self.users[new.index(True)]
        if resumed != pending.user_key:
            audit.append({"action": "gap_not_implemented", "response_user": resumed,
                          "previous_user": pending.user_key, "at_us": now})
            return None
        if obs.occurred_at_us <= pending.start_us:
            raise ValueError("A completed pause must have positive duration")
        return CompletedPause("P:" + obs.event_id, resumed, pending.start_us,
                              obs.occurred_at_us,
                              max(pending.offset_confirmed_at_us, obs.confirmed_at_us),
                              max(pending.offset_available_at_us, obs.available_at_us))

    def _commit(self, pause: CompletedPause, now: int, phase: str, audit: list[dict]) -> None:
        if pause.event_id in self._completed_ids:
            raise ValueError("Pause already committed")
        duration = (pause.end_us - pause.start_us) / US_PER_SECOND
        self._stats[pause.user_key].add(duration, pause.available_at_us, now)
        self._completed_ids.add(pause.event_id)
        audit.append({"action": "state_update", **asdict(pause), "duration_s": duration,
                      "state_updated_at_us": now, "phase": phase,
                      "n_after": self._stats[pause.user_key].n})

    def _step(self, now: int, observations: tuple[ActivityObservation, ...], users: tuple[str, ...]) -> dict:
        audit: list[dict] = []
        completed = []
        for obs in observations:
            pause = self._ingest(obs, now, audit)
            if pause is not None:
                completed.append(pause)
        for pause in completed:
            if pause.available_at_us < now:
                self._commit(pause, now, "before_prediction", audit)
        inputs = []
        for user in users:
            stats = self.state(user)
            last = stats["last_available_at_us"]
            if last is not None and not last < now:
                raise ValueError("Prediction accessed history before it was eligible")
            pending = self._pending
            elapsed = None
            if pending is not None and pending.user_key == user and self._observed_through_us is not None:
                elapsed = (self._observed_through_us - pending.start_us) / US_PER_SECOND
            inputs.append({"session_id": self.session_id, "user_key": user,
                           "prediction_at_us": now, "state_read_at_us": now,
                           "observed_through_us": self._observed_through_us,
                           "observed_pause_elapsed_s": elapsed,
                           "active": self._active, "session_closed": self._closed,
                           "state": stats})
        for pause in completed:
            if pause.available_at_us == now:
                self._commit(pause, now, "after_prediction", audit)
        self._last_prediction_us = now
        return {"processing_at_us": now, "prediction_inputs": inputs, "audit": audit,
                "states_after": {u: self.state(u) for u in self.users}}


def load_synthetic_online(fixture: Mapping) -> tuple[CausalReplay, list[ActivityObservation], list[int]]:
    """Load only the session, online events and query ticks from a synthetic fixture."""
    session = fixture["session"]
    engine = CausalReplay(session["id"], tuple(session["users"]))
    events = []
    required = {"event_id", "occurred_s", "confirmed_s", "available_s", "kind", "active"}
    for row in fixture["online_events"]:
        if set(row) != required:
            raise ValueError("Online event schema forbids extra fields")
        active = tuple(row["active"]) if row["active"] is not None else None
        events.append(ActivityObservation(row["event_id"], engine.session_id,
                      seconds_to_us(row["occurred_s"]), seconds_to_us(row["confirmed_s"]),
                      seconds_to_us(row["available_s"]), active, row["kind"]))
    ticks = [seconds_to_us(x) for x in fixture["prediction_times_s"]]
    return engine, events, ticks


def replay(engine: CausalReplay, events: Sequence[ActivityObservation], ticks: Sequence[int]) -> list[dict]:
    """Replay observations at their availability time and issue queries at the requested ticks."""
    if any(events[i].available_at_us > events[i + 1].available_at_us for i in range(len(events) - 1)):
        raise ValueError("Input events must be in availability order")
    for tick in ticks:
        validate_us(tick)
    if len(ticks) != len(set(ticks)):
        raise ValueError("Duplicate prediction tick. Combine speaker queries in one step")
    schedule = sorted(set(ticks) | {e.available_at_us for e in events})
    tick_set, index, records = set(ticks), 0, []
    for now in schedule:
        batch = []
        while index < len(events) and events[index].available_at_us == now:
            batch.append(events[index])
            index += 1
        records.append(engine.step(now, batch, engine.users if now in tick_set else ()))
    return records
