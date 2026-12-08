# Full-duplex end-of-turn toolkit

A small Python toolkit for replaying two-speaker activity and testing when a streaming system is eligible to commit to an end-of-turn decision.

~~~mermaid
flowchart LR
    A[Activity messages] --> C[Causal pause replay]
    B[Mono PCM tail] --> D[Pitch contour features]
    S[Score completion stream] --> W[Selective wait simulation]
    C --> O[Per-speaker state snapshots]
    D --> P[Semitone change and voicing]
    W --> T[Timestamped commits]
~~~

## Quickstart

Use Python 3.10 or newer.

~~~bash
python -m pip install -r requirements.txt
python examples/quickstart_demo.py
python -m pytest -v
~~~

The demo builds a two-speaker stream, measures pitch on an in-memory waveform and replays immediate versus selective commits. It reports one confirmed 350 ms pause, approximately 4.8 semitones on the synthetic glide, and commit times of 0.61 s and 0.71 s on the example scores.

## Interfaces

| Module | Contract |
| --- | --- |
| [Causal replay](src/full_duplex_eot/causal_replay.py) | Use exact integer microseconds for source, confirmation and availability. Keep Welford pause statistics per speaker and session. Reject conflicting event IDs and out-of-order inputs without changing state. |
| [Tail prosody](src/full_duplex_eot/tail_prosody.py) | Read at most the final 300 ms of a completed span from mono PCM. Estimate F0 with normalized autocorrelation and parabolic interpolation. Report semitone displacement, voiced coverage and contour support. |
| [Selective waiting](src/full_duplex_eot/selective_wait.py) | Replay VAD publication and score-completion timing on a nanosecond clock. Compare immediate, one-score defer, two- and three-score confirmation, and per-candidate selective waiting. |

The replay layer takes already detected activity. Upstream callers synchronize the two channels and pass observations only after they become available. The wait simulator accepts caller-selected thresholds. The tests use synthetic activity, score sequences and PCM and measure engineering behavior only.

## Verification

Validated on Windows with Python 3.12. **46 tests passed**, with 15 additional passing subtests. These cover causal prefix invariance, offline label isolation, atomic failure handling, expiry ordering, and four PCM sample widths.
