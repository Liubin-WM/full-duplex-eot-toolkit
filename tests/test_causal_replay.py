"""Verify causal replay invariants with synthetic events."""
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import statistics
import unittest

from full_duplex_eot.causal_replay import (ActivityObservation, CausalReplay, Moments, Prior,
                           load_synthetic_online, replay, seconds_to_us)


def obs(eid, at, active, available=None, confirmed=None, kind="activity", session="s"):
    available = at if available is None else available
    confirmed = available if confirmed is None else confirmed
    return ActivityObservation(eid, session, seconds_to_us(at), seconds_to_us(confirmed),
                               seconds_to_us(available), active, kind)


def seed_pause(engine, user="A", start=1, end=2):
    active = (user == "A", user == "B")
    engine.step(seconds_to_us(start - 1), [obs("start" + str(start), start - 1, active)])
    engine.step(seconds_to_us(start), [obs("off" + str(start), start, (False, False))])
    return engine.step(seconds_to_us(end), [obs("on" + str(start), end, active)])


class CausalTests(unittest.TestCase):
    def test_01_unfinished_pause_cannot_use_final_duration(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("on", 0, (True, False))])
        engine.step(1_000_000, [obs("off", 1, (False, False))])
        r = engine.step(1_300_000, [obs("quiet", 1.3, (False, False))])
        x = r["prediction_inputs"][0]
        self.assertEqual(x["state"]["n"], 0)
        self.assertIsNone(x["state"]["empirical_mean_s"])
        self.assertEqual(x["observed_pause_elapsed_s"], 0.3)

    def test_02_ended_but_unconfirmed_does_not_update(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("on", 0, (True, False))])
        engine.step(1_000_000, [obs("off", 1, (False, False))])
        # Speech resumes at 2.0 s and becomes observable at 2.3 s.
        x = engine.step(2_100_000)["prediction_inputs"][0]
        self.assertEqual(x["state"]["n"], 0)
        arrival = obs("resume", 2, (True, False), available=2.3, confirmed=2.2)
        r = engine.step(2_300_000, [arrival])
        self.assertEqual(r["prediction_inputs"][0]["state"]["n"], 0)
        self.assertEqual(r["states_after"]["A"]["n"], 1)
        later = engine.step(2_400_000)["prediction_inputs"][0]
        self.assertEqual(later["state"]["n"], 1)
        self.assertGreater(later["state_read_at_us"], later["state"]["last_available_at_us"])

    def test_03_future_changes_leave_prefix_inputs_identical(self):
        prefix = [obs("a", 0, (True, False)), obs("off", 1, (False, False)),
                  obs("quiet", 1.3, (False, False))]
        r1 = replay(CausalReplay("s"), prefix + [obs("future", 2, (True, False))], [1_300_000])
        r2 = replay(CausalReplay("s"), prefix + [obs("future", 5, (False, True))], [1_300_000])
        self.assertEqual([r for r in r1 if r["processing_at_us"] <= 1_300_000],
                         [r for r in r2 if r["processing_at_us"] <= 1_300_000])

    def test_04_user_switch_preserves_separate_states(self):
        engine = CausalReplay("s")
        seed_pause(engine)
        self.assertEqual(engine.state("A")["n"], 1)
        r = engine.step(3_000_000, predict_users=("B",))
        self.assertEqual(r["prediction_inputs"][0]["state"]["n"], 0)
        self.assertEqual(engine.state("A")["n"], 1)

    def test_05_session_reset_discards_all_history_pending_and_ids(self):
        engine = CausalReplay("s")
        seed_pause(engine)
        engine.step(3_000_000, [obs("pending", 3, (False, False))])
        engine.reset("s2")
        for user in ("A", "B"):
            self.assertEqual(engine.state(user)["n"], 0)
        r = engine.step(0, [obs("start1", 0, (True, False), session="s2")])
        self.assertIsNone(r["prediction_inputs"][0]["observed_pause_elapsed_s"])
        self.assertEqual(r["prediction_inputs"][0]["session_id"], "s2")

    def test_06_repeated_replay_is_deterministic(self):
        fixture = json.loads((Path(__file__).parent / "synthetic_events.json").read_text(encoding="utf-8"))
        e1, a1, t1 = load_synthetic_online(fixture)
        e2, a2, t2 = load_synthetic_online(fixture)
        self.assertEqual(replay(e1, a1, t1), replay(e2, a2, t2))

    def test_07_empty_and_single_sample_variance_is_undefined(self):
        engine = CausalReplay("s")
        before = engine.state("A")
        self.assertEqual(before["effective_mean_s"], 0.5)
        self.assertEqual(before["n"], 0)
        self.assertIsNone(before["sample_variance_s2"])
        seed_pause(engine)
        after = engine.state("A")
        self.assertEqual(after["empirical_mean_s"], 1)
        self.assertIsNone(after["sample_variance_s2"])
        self.assertEqual(after["m2_s2"], 0)
        self.assertAlmostEqual(after["effective_mean_s"], 2 / 3)

    def test_08_welford_matches_independent_batch_statistics(self):
        stats = Moments()
        values = [0.8, 1.2, 0.4, 2.0, 0.6]
        for i, value in enumerate(values):
            stats.add(value, i, i)
        self.assertAlmostEqual(stats.mean_s, statistics.mean(values), places=14)
        self.assertAlmostEqual(stats.snapshot(Prior())["sample_variance_s2"],
                               statistics.variance(values), places=14)

    def test_09_welford_large_offset_remains_numerically_stable(self):
        values = [1_000_000_000 + x for x in (0.125, 0.25, 0.375, 0.5, 0.625)]
        stats = Moments()
        for i, x in enumerate(values):
            stats.add(x, i, i)
        self.assertAlmostEqual(stats.mean_s, statistics.mean(values), places=7)
        self.assertAlmostEqual(stats.m2_s2 / 4, statistics.variance(values), places=12)

    def test_10_duplicate_event_id_is_idempotent(self):
        engine = CausalReplay("s")
        seed_pause(engine)
        r = engine.step(3_000_000, [obs("on1", 2, (True, False))])
        self.assertEqual(engine.state("A")["n"], 1)
        self.assertEqual(r["audit"][0]["action"], "duplicate_ignored")

    def test_11_conflicting_duplicate_id_rejected_atomically(self):
        engine = CausalReplay("s")
        seed_pause(engine)
        before = deepcopy(engine.__dict__)
        with self.assertRaises(ValueError):
            engine.step(3_000_000, [obs("on1", 2, (False, True))])
        self.assertEqual(engine.__dict__, before)

    def test_12_same_timestamp_same_state_is_redundant_not_new_pause(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("a", 0, (True, False)), obs("a2", 0, (True, False))])
        self.assertEqual(engine.state("A")["n"], 0)

    def test_13_same_timestamp_conflicting_activity_rejected(self):
        engine = CausalReplay("s")
        before = deepcopy(engine.__dict__)
        with self.assertRaises(ValueError):
            engine.step(0, [obs("a", 0, (True, False)), obs("b", 0, (False, False))])
        self.assertEqual(engine.__dict__, before)

    def test_14_duplicate_prediction_timestamp_rejected(self):
        engine = CausalReplay("s")
        engine.step(0)
        with self.assertRaises(ValueError):
            engine.step(0)

    def test_15_eof_censors_unfinished_pause(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("a", 0, (True, False))])
        engine.step(1_000_000, [obs("off", 1, (False, False))])
        r = engine.step(4_000_000, [obs("eof", 4, None, kind="eof")])
        self.assertEqual(engine.state("A")["n"], 0)
        self.assertTrue(any(x["action"] == "pause_censored" for x in r["audit"]))
        with self.assertRaises(ValueError):
            engine.step(5_000_000, [obs("late", 5, (True, False))])

    def test_16_mask_does_not_bridge_gap_into_pause(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("a", 0, (True, False))])
        engine.step(1_000_000, [obs("off", 1, (False, False))])
        engine.step(2_000_000, [obs("mask", 2, None, kind="mask")])
        engine.step(3_000_000, [obs("a2", 3, (True, False))])
        self.assertEqual(engine.state("A")["n"], 0)

    def test_17_invalid_timestamp_nan_inf_negative_bool_submicrosecond(self):
        for bad in ("nan", "inf", -1, True, "0.0000001", "oops"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                seconds_to_us(bad)

    def test_18_confirmation_and_availability_order_validated(self):
        for values in ((2, 1, 2), (1, 2, 1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ActivityObservation("x", "s", *values, (True, False))

    def test_19_future_or_wrong_session_message_rejected(self):
        engine = CausalReplay("s")
        for event in (obs("future", 2, (True, False)), obs("foreign", 0, (True, False), session="other")):
            with self.subTest(event=event), self.assertRaises(ValueError):
                engine.step(0, [event])
        self.assertEqual(engine.state("A")["n"], 0)

    def test_20_new_pause_updates_only_its_owner(self):
        engine = CausalReplay("s")
        seed_pause(engine, user="B")
        self.assertEqual(engine.state("A")["n"], 0)
        self.assertEqual(engine.state("B")["n"], 1)

    def test_21_gold_changes_cannot_change_any_online_output(self):
        fixture = json.loads((Path(__file__).parent / "synthetic_events.json").read_text(encoding="utf-8"))
        changed = deepcopy(fixture)
        changed["offline_gold_DO_NOT_PASS_TO_ENGINE"] = {"future_label": "Shift", "pause_A_final_s":999}
        e1, a1, t1 = load_synthetic_online(fixture)
        e2, a2, t2 = load_synthetic_online(changed)
        self.assertEqual(replay(e1, a1, t1), replay(e2, a2, t2))

    def test_22_gold_access_tripwire_never_triggered(self):
        class Guarded(dict):
            def __getitem__(self, key):
                if key not in {"session", "online_events", "prediction_times_s"}:
                    raise AssertionError("Offline label access")
                return super().__getitem__(key)
        fixture = Guarded(json.loads((Path(__file__).parent / "synthetic_events.json").read_text(encoding="utf-8")))
        engine, events, ticks = load_synthetic_online(fixture)
        self.assertTrue(replay(engine, events, ticks))

    def test_23_gold_field_inside_online_schema_is_rejected(self):
        fixture = json.loads((Path(__file__).parent / "synthetic_events.json").read_text(encoding="utf-8"))
        fixture["online_events"][0]["future_gold"] = "Hold"
        with self.assertRaises(ValueError):
            load_synthetic_online(fixture)

    def test_24_overlap_and_partner_response_do_not_create_P(self):
        for resumed in ((True, True), (False, True)):
            engine = CausalReplay("s")
            engine.step(0, [obs("a", 0, (True, False))])
            engine.step(1_000_000, [obs("off", 1, (False, False))])
            engine.step(2_000_000, [obs("r", 2, resumed)])
            self.assertEqual(engine.state("A")["n"], 0)
            self.assertEqual(engine.state("B")["n"], 0)

    def test_25_initial_silence_and_overlap_end_do_not_invent_offset(self):
        for first in ((False, False), (True, True)):
            engine = CausalReplay("s")
            engine.step(0, [obs("init", 0, first)])
            engine.step(1_000_000, [obs("quiet", 1, (False, False))])
            engine.step(2_000_000, [obs("a", 2, (True, False))])
            self.assertEqual(engine.state("A")["n"], 0)

    def test_26_late_source_order_is_rejected_not_retroactively_repaired(self):
        engine = CausalReplay("s")
        engine.step(2_000_000, [obs("new", 2, (True, False))])
        with self.assertRaises(ValueError):
            engine.step(3_000_000, [obs("old", 1, (False, False), available=3)])

    def test_27_statistics_reject_bad_duration_without_mutating(self):
        stats = Moments()
        for bad in (0, -1, math.nan, math.inf, True):
            before = deepcopy(stats)
            with self.subTest(value=bad), self.assertRaises(ValueError):
                stats.add(bad, 0, 0)
            self.assertEqual(stats, before)

    def test_28_unknown_user_and_old_clock_rejected(self):
        engine = CausalReplay("s")
        with self.assertRaises(ValueError):
            engine.step(0, predict_users=("C",))
        engine.step(1_000_000)
        with self.assertRaises(ValueError):
            engine.step(0)

    def test_29_elapsed_does_not_extrapolate_unobserved_silence(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("a", 0, (True, False))])
        engine.step(1_000_000, [obs("off", 1, (False, False))])
        x = engine.step(2_000_000)["prediction_inputs"][0]
        self.assertEqual(x["observed_pause_elapsed_s"], 0)
        self.assertEqual(x["observed_through_us"], 1_000_000)

    def test_30_randomized_prefix_invariance_and_batch_moments(self):
        rng = random.Random(314159)
        for case in range(40):
            lengths = [rng.randint(1, 2000) * 1000 for _ in range(8)]
            engine = CausalReplay("s")
            events = [obs("init", 0, (True, False))]
            clock = 0
            values = []
            for i, length in enumerate(lengths):
                clock += 1_000_000
                events.append(ActivityObservation(f"off{i}", "s", clock, clock, clock, (False, False)))
                clock += length
                events.append(ActivityObservation(f"on{i}", "s", clock, clock, clock, (True, False)))
                values.append(length / 1_000_000)
            cutoff = events[7].available_at_us
            full = replay(engine, events, [cutoff + 1])
            prefix_events = [e for e in events if e.available_at_us <= cutoff]
            prefix = replay(CausalReplay("s"), prefix_events, [cutoff + 1])
            self.assertEqual([r for r in full if r["processing_at_us"] <= cutoff + 1], prefix)
            self.assertAlmostEqual(engine.state("A")["empirical_mean_s"], statistics.mean(values), places=12)
            self.assertAlmostEqual(engine.state("A")["sample_variance_s2"], statistics.variance(values), places=12)


    def test_31_batched_available_history_waits_until_after_prediction(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("init", 0, (True, False))])
        batch = [obs("off1", 1, (False, False), available=3),
                 obs("on1", 2, (True, False), available=3),
                 obs("off2", 2.2, (False, False), available=3),
                 obs("on2", 2.7, (True, False), available=3)]
        result = engine.step(3_000_000, batch)
        self.assertEqual(result["prediction_inputs"][0]["state"]["n"], 0)
        self.assertEqual(result["states_after"]["A"]["n"], 2)
        self.assertAlmostEqual(engine.state("A")["empirical_mean_s"], 0.75)
        self.assertAlmostEqual(engine.state("A")["sample_variance_s2"], 0.125)
        self.assertTrue(all(x["phase"] == "after_prediction" for x in result["audit"]
                            if x["action"] == "state_update"))

    def test_32_already_available_batch_commits_before_read_with_explicit_phase(self):
        engine = CausalReplay("s")
        engine.step(0, [obs("init", 0, (True, False))])
        engine.step(1_000_000, [obs("off", 1, (False, False))])
        result = engine.step(3_000_000, [obs("on", 2, (True, False),
                                           confirmed=2.1, available=2.2)])
        item = result["prediction_inputs"][0]
        self.assertEqual(item["state"]["n"], 1)
        self.assertLess(item["state"]["last_available_at_us"], item["state_read_at_us"])
        update = next(x for x in result["audit"] if x["action"] == "state_update")
        self.assertEqual(update["phase"], "before_prediction")
        self.assertEqual(update["state_updated_at_us"], item["state_read_at_us"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
