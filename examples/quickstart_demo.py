from full_duplex_eot.causal_replay import ActivityObservation, CausalReplay
from full_duplex_eot.selective_wait import options, prepare, replay
from full_duplex_eot.tail_prosody import smoke


def main() -> None:
    engine = CausalReplay("demo")
    events = [(0, (True, False)), (500_000, (False, False)), (850_000, (True, False))]
    for i, (tick, active) in enumerate(events):
        observation = ActivityObservation(str(i), "demo", tick, tick, tick, active)
        engine.step(tick, [observation])
    print("Speaker A after a confirmed 350 ms pause", engine.state("A"))
    print("Pitch contour checks", smoke())

    cache = {
        "duration_ns": 2_000_000_000,
        "vad_messages": [
            {"channel": 0, "event": "start", "available_at": 0},
            {"channel": 0, "event": "end", "available_at": 0.5},
        ],
        "rows": [
            {"channel": 0, "segment_id": 1, "source_time": t, "segment_end": 0.5}
            for t in (0.6, 0.7)
        ],
    }
    requests = [
        {"channel": 0, "segment_id": 1, "request_at": t, "complete_at": t + 0.01, "score": p}
        for t, p in [(0.6, 0.78), (0.7, 0.82)]
    ]
    candidates = options(prepare(cache, requests), theta=0.75)
    print("Immediate", replay(candidates, "immediate"))
    print("Selective", replay(candidates, "selective", [True]))


if __name__ == "__main__":
    main()
