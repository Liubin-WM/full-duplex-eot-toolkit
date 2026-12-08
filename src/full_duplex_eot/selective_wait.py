"""Replay a score stream under different turn-commit policies."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


NS = 1_000_000_000
REFRACTORY_NS = 2 * NS
DEFAULT_BASE = 0.7


def _ns(value):
    if not np.isfinite(value) or value < 0:
        raise ValueError('invalid clock')
    return round(value * NS)


@dataclass
class Segment:
    channel: int
    segment_id: int
    stop: int  # exclusive; at an exactly simultaneous restart VAD wins
    times: np.ndarray
    probs: np.ndarray
    silence: np.ndarray
    indices: np.ndarray


@dataclass
class Session:
    alias: str
    segments: list
    duration_ns: int


def prepare(cache, requests, policy_service_ns=0):
    """Replay observed VAD publication times once. A request is usable only for its original silent segment."""
    if type(policy_service_ns) is not int or policy_service_ns < 0:
        raise ValueError('policy_service_ns must be a nonnegative integer')
    if isinstance(requests, dict):
        requests = requests['requests']
    if len(requests) != len(cache['rows']):
        raise ValueError('cache/request count differs')
    end_session = int(cache['duration_ns'])
    spans = {}
    # In the original engine the heap preserves input order for simultaneous VAD messages.
    boundaries = sorted(((_ns(m['available_at']), i, m) for i, m in enumerate(cache['vad_messages'])
                         if m.get('event') in ('start', 'end')), key=lambda item: (item[0], item[1]))
    segment = [0, 0]
    speaking = [False, False]
    for tick, _, msg in boundaries:
        if tick > end_session:
            break
        c = msg['channel']
        if msg['event'] == 'start':
            if speaking[c]:
                raise ValueError('duplicate VAD start')
            previous = (c, segment[c])
            if previous in spans:
                spans[previous][1] = tick
            segment[c] += 1
            speaking[c] = True
        else:
            if not speaking[c]:
                raise ValueError('VAD end with no active turn')
            speaking[c] = False
            spans[c, segment[c]] = [tick, end_session + 1]

    buckets = defaultdict(list)
    base_last = [-1, -1]
    gate_last = [-1, -1]
    for i, (request, row) in enumerate(zip(requests, cache['rows'])):
        c, sid = request['channel'], request['segment_id']
        grid = _ns(request['request_at'])
        if (c, sid, grid) != (row['channel'], row['segment_id'], _ns(row['source_time'])):
            raise ValueError('cache/request ordering or segment differs')
        base_tick = _ns(request['complete_at'])
        if base_tick < grid or base_tick <= base_last[c]:
            raise ValueError('invalid serialized completion clock')
        base_last[c] = base_tick
        tick = max(gate_last[c], base_tick) + policy_service_ns
        gate_last[c] = tick
        window = spans.get((c, sid))
        if window is None or tick < window[0] or tick >= window[1]:
            continue
        prob = float(request['score'])
        if not 0 <= prob <= 1:
            raise ValueError('invalid base probability')
        # Use the evidence at the original request, never infer silence by peeking at the next VAD event.
        silence = float(row['source_time']) - float(row['segment_end'])
        if silence < 0:
            raise ValueError('negative observed silence')
        buckets[c, sid].append((tick, prob, silence, i))
    segments = []
    for (c, sid), rows in sorted(buckets.items()):
        ticks, probs, silence, indices = zip(*rows)
        segments.append(Segment(c, sid, spans[c, sid][1], np.asarray(ticks, dtype=np.int64),
                                np.asarray(probs), np.asarray(silence), np.asarray(indices, dtype=np.int64)))
    return Session(cache.get('alias', ''), segments, end_session)


@dataclass
class Options:
    X: np.ndarray
    channel: np.ndarray
    segment_id: np.ndarray
    immediate: np.ndarray
    defer: np.ndarray
    k2: np.ndarray
    k3: np.ndarray
    windows: dict
    source_indices: np.ndarray


def _intervals(segment, mask):
    # Intervals are half-open. An expiry simultaneous with a lower head or a VAD start is cancelled.
    if not np.any(mask):
        return (), ()
    edges = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    rising = mask[edges]
    starts = edges[rising].tolist()
    ends = edges[~rising].tolist()
    if mask[0]:
        starts.insert(0, 0)
    left = tuple(int(segment.times[i]) for i in starts)
    right = tuple(int(segment.times[i]) for i in ends)
    if mask[-1]:
        right += (segment.stop,)
    if len(left) != len(right):
        raise AssertionError('invalid intervals')
    return left, right


def options(session, theta, base_theta=DEFAULT_BASE):
    """Per-segment legal commit windows and first-candidate causal features. Source order is channel then segment."""
    if not 0 <= theta <= 1 or not 0 <= base_theta <= 1:
        raise ValueError('invalid threshold')
    mask_routes = ('immediate','defer','k2','k3')
    windows = {key: [] for key in mask_routes}
    first = {key: [] for key in mask_routes}
    channels, ids, feats, indices = [], [], [], []
    for seg in session.segments:
        high = seg.probs >= theta
        above = np.flatnonzero(high)
        if not len(above):
            continue
        j = int(above[0])
        p = seg.probs
        # Missing past scores carry zero change. Prefixes never cross the current target segment.
        d1 = p[j]-p[j-1] if j else 0.0
        d2 = p[j-1]-p[j-2] if j >= 2 else 0.0
        feats.append((p[j], seg.silence[j], d1, d2))
        channels.append(seg.channel)
        ids.append(seg.segment_id)
        indices.append(int(seg.indices[j]))
        two = high.copy()
        two[0] = False
        two[1:] &= high[:-1]
        three = two.copy()
        three[1:] &= two[:-1]
        deferred = p >= base_theta
        deferred[:j+1] = False
        if j+1 < len(p):
            deferred[j+1] = high[j+1]
        for key, mask in zip(mask_routes, (high, deferred, two, three)):
            left, right = _intervals(seg, mask)
            first[key].append(left[0] if left else -1)
            windows[key].append((left, right))
    vec = lambda arr: np.asarray(arr, dtype=np.int64)
    return Options(np.asarray(feats, dtype=float).reshape(-1, 4), vec(channels), vec(ids),
                   vec(first['immediate']), vec(first['defer']), vec(first['k2']), vec(first['k3']),
                   windows, vec(indices))


def replay(op, mode, waitmask=None):
    """First eligible release in a segment, including expiry inside a still-positive interval."""
    if mode == 'selective':
        if waitmask is None or len(waitmask) != len(op.channel):
            raise ValueError('one wait decision per candidate is required')
    elif mode not in op.windows:
        raise ValueError('unrecognized strategy')
    clear_at = [-1, -1]
    commits = []
    for i, c in enumerate(op.channel):
        route = ('defer' if waitmask[i] else 'immediate') if mode == 'selective' else mode
        left, right = op.windows[route][i]
        j = bisect_right(right, clear_at[c])
        if j == len(left):
            continue
        tick = max(left[j], clear_at[c])
        clear_at[c] = tick + REFRACTORY_NS
        commits.append({'channel': int(c), 'segment_id': int(op.segment_id[i]), 'time_s': tick/NS})
    return sorted(commits, key=lambda action: (action['time_s'], action['channel']))
