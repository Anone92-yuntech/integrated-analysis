import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_windows as audit


class VerifyWindowsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.frames_path = self.directory / "run_frames.csv"
        self.windows_path = self.directory / "run_windows.csv"

    def frames(self, count=5, target=7, generation=2, start=0, index=0):
        return [dict(frame_index=index + i, time_seconds=start + i / 10,
                     target_id=target, selection_generation=generation,
                     toy_trigger=1, emotion=1, **dict.fromkeys(audit.BODY_NAMES, "active"))
                for i in range(count)]

    def window(self, count=5, target=7, generation=2, first=0, last=.4, index=0,
               bucket=0, primary=1):
        # Explicit fixture: every frame is positive, toy-triggering and body-active;
        # all samples are in the one source-second bucket supplied here.
        second = int(first)
        row = dict(window_start_seconds=bucket * 5, window_end_seconds=(bucket + 1) * 5,
                   target_id=target, selection_generation=generation,
                   toy_interaction=0, emotion=primary,
                   observed_start_seconds=first, observed_end_seconds=last,
                   observed_span_seconds=last - first,
                   first_source_frame_index=index, last_source_frame_index=index + count - 1,
                   frame_count=count, Partial_Window=True, selection_partial=False,
                   unselected=False, source_gap=False, observation_segments_json="[]",
                   toy_trigger_frames=count, toy_valid_frames=count, toy_unknown_frames=0,
                   toy_interactive_seconds=int(count >= 3),
                   toy_second_counts_json=json.dumps({str(second): {
                       "trigger_frames": count, "valid_frames": count,
                       "unknown_frames": 0, "interactive": int(count >= 3)}}),
                   emotion_neutral_frames=0, emotion_positive_frames=count,
                   emotion_valid_frames=count, emotion_missing_frames=0, emotion_valid_ratio=1.0)
        for name in audit.BODY_NAMES:
            row.update({name: primary, name + "_active_frames": count,
                        name + "_valid_frames": count, name + "_unknown_frames": 0})
        return row

    def write(self, frames, windows):
        seat_frame_fields = [name for name in (*audit.SEAT_FRAME_FIELDS, *audit.DUAL_LOSS_FRAME_FIELDS)
                             if any(name in frame for frame in frames)]
        if any("table_rest_detail" in frame for frame in frames):
            seat_frame_fields.append("table_rest_detail")
        seat_window_fields = [name for name in (*audit.SEAT_VALUE_FIELDS, *audit.DUAL_LOSS_VALUE_FIELDS)
                              if any(name in row for row in windows)]
        with self.frames_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*audit.FRAME_FIELDS, *seat_frame_fields])
            writer.writeheader()
            writer.writerows(frames)
        with self.windows_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*audit.WINDOW_FIELDS,
                "Partial_Window", "source_gap", "observation_segments_json", *seat_window_fields])
            writer.writeheader()
            writer.writerows(windows)

    def verify(self, frames=None, windows=None):
        self.write(self.frames() if frames is None else frames,
                   [self.window()] if windows is None else windows)
        return audit.verify_windows(self.frames_path, self.windows_path)

    def test_explicit_fixture_passes_and_inputs_are_unchanged(self):
        self.write(self.frames(), [self.window()])
        before = self.frames_path.read_bytes(), self.windows_path.read_bytes()
        result = audit.verify_windows(self.frames_path, self.windows_path)
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["checked_frame_rows"], 5)
        self.assertEqual(result["checked_window_rows"], 1)
        self.assertEqual(before, (self.frames_path.read_bytes(), self.windows_path.read_bytes()))

    def test_single_height_confirmed_frame_marks_only_table_rest(self):
        frames = self.frames(count=1, start=5)
        window = self.window(count=1, first=5, last=5, bucket=1, primary=0)
        window['table_rest'] = 1
        for detail in ('head_below_baseline_confirmed', 'head_near_toy_board_confirmed'):
            frames[0]['table_rest_detail'] = detail
            self.assertEqual(self.verify(frames, [window])['status'], 'passed')
        frames[0]['table_rest_detail'] = 'suspected_table_rest'
        self.assertEqual(self.verify(frames, [window])['status'], 'failed')

    def test_optional_coverage_column_accepts_valid_or_missing_and_rejects_out_of_range(self):
        for value, status in (('', 'passed'), ('0', 'passed'), ('.5', 'passed'), ('1', 'passed'),
                              ('1.1', 'failed'), ('-0.1', 'failed'), ('nan', 'failed')):
            with self.subTest(value=value):
                self.write(self.frames(), [self.window()])
                with self.frames_path.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                for row in rows:
                    row['seat_coverage'] = value
                with self.frames_path.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                self.assertEqual(audit.verify_windows(self.frames_path, self.windows_path)['status'], status)

    def test_optional_partial_posture_diagnostics_are_validated(self):
        for head,partial,status in (('', '0','passed'),('0','1','passed'),('10','1','passed'),
                                    ('11','1','failed'),('-1','0','failed'),('7','True','failed')):
            with self.subTest(head=head,partial=partial):
                self.write(self.frames(),[self.window()])
                with self.frames_path.open(encoding='utf-8-sig',newline='') as stream:
                    rows=list(csv.DictReader(stream))
                for row in rows:
                    row.update(table_rest_head_index=head,table_rest_partial_pose=partial)
                with self.frames_path.open('w',encoding='utf-8-sig',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                    writer.writeheader();writer.writerows(rows)
                self.assertEqual(audit.verify_windows(self.frames_path,self.windows_path)['status'],status)

    def test_nine_frames_one_second_cannot_make_toy_interaction(self):
        frames = self.frames(count=9)
        row = self.window(count=9, last=.8)
        self.assertEqual(self.verify(frames, [row])["status"], "passed")
        row["toy_interaction"] = 1
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any(error.get("field") == "toy_interaction" for error in result["errors"]))

    def test_three_seconds_each_three_frames_make_toy_interaction(self):
        frames = self.frames(count=9)
        for i, frame in enumerate(frames):
            frame["time_seconds"] = i // 3 + i % 3 / 10
        row = self.window(count=9, last=2.2)
        row.update(toy_interaction=1, toy_interactive_seconds=3,
                   toy_second_counts_json=json.dumps({str(s): {
                       "trigger_frames": 3, "valid_frames": 3,
                       "unknown_frames": 0, "interactive": 1} for s in range(3)}))
        self.assertEqual(self.verify(frames, [row])["status"], "passed")

    def test_exact_half_missing_beats_five_positive_frames(self):
        frames = self.frames(count=10)
        for frame in frames[5:]:
            frame["emotion"] = 2
        row = self.window(count=10, last=.9)
        row.update(emotion=2, emotion_positive_frames=5, emotion_missing_frames=5,
                   emotion_valid_frames=5, emotion_valid_ratio=.5)
        self.assertEqual(self.verify(frames, [row])["status"], "passed")
        row["emotion"] = 1
        self.assertEqual(self.verify(frames, [row])["status"], "failed")

    def test_more_than_half_valid_with_only_four_positives_is_neutral(self):
        frames = self.frames(count=10)
        for i, frame in enumerate(frames):
            frame["emotion"] = 1 if i < 4 else 0 if i < 6 else 2
        row = self.window(count=10, last=.9)
        row.update(emotion=0, emotion_positive_frames=4, emotion_neutral_frames=2,
                   emotion_missing_frames=4, emotion_valid_frames=6, emotion_valid_ratio=.6)
        self.assertEqual(self.verify(frames, [row])["status"], "passed")

    def test_five_positive_frames_have_priority_over_many_neutral(self):
        frames = self.frames(count=10)
        for frame in frames[5:]:
            frame["emotion"] = 0
        row = self.window(count=10, last=.9)
        row.update(emotion=1, emotion_positive_frames=5, emotion_neutral_frames=5)
        self.assertEqual(self.verify(frames, [row])["status"], "passed")

    def test_generations_never_pool_their_frame_counts(self):
        first = self.frames(count=3)
        second = self.frames(count=3, generation=3, start=.3, index=3)
        rows = [self.window(count=3, last=.2, primary=0),
                self.window(count=3, generation=3, first=.3, last=.5, index=3, primary=0)]
        for row in rows:
            row["selection_partial"] = True
        self.assertEqual(self.verify(first + second, rows)["status"], "passed")
        rows[0]["emotion"] = 1
        self.assertEqual(self.verify(first + second, rows)["status"], "failed")

    def test_different_ids_have_separate_denominators(self):
        frames = self.frames() + self.frames(target=8, start=.5, index=5)
        for frame in frames[5:]:
            frame["emotion"] = 2
        rows = [self.window(), self.window(target=8, first=.5, last=.9, index=5)]
        for row in rows:
            row["selection_partial"] = True
        rows[1].update(emotion=2, emotion_positive_frames=0, emotion_missing_frames=5,
                       emotion_valid_frames=0, emotion_valid_ratio=0)
        self.assertEqual(self.verify(frames, rows)["status"], "passed")

    def test_source_five_second_boundary_has_separate_windows(self):
        frames = self.frames(count=2, start=4.8) + self.frames(count=3, start=5, index=2)
        rows = [self.window(count=2, first=4.8, last=4.9, primary=0),
                self.window(count=3, first=5, last=5.2, index=2, bucket=1, primary=0)]
        self.assertEqual(self.verify(frames, rows)["status"], "passed")

    def test_body_valid_unknown_counts_and_both_wave_are_independent(self):
        frames = self.frames()
        for frame, state in zip(frames, ("active", "normal", "unknown", "calibrating", "candidate")):
            frame["both_wave"] = state
        row = self.window()
        row.update(both_wave=0, both_wave_active_frames=1,
                   both_wave_valid_frames=2, both_wave_unknown_frames=3)
        self.assertEqual(self.verify(frames, [row])["status"], "passed")

    def test_unselected_input_evidence_is_excluded(self):
        frames = self.frames(target=None)
        row = self.window(target=None)
        row.update(emotion=2, toy_trigger_frames=0, toy_valid_frames=0, toy_unknown_frames=5,
                   toy_interactive_seconds=0, emotion_positive_frames=0, emotion_valid_frames=0,
                   emotion_missing_frames=5, emotion_valid_ratio=0, unselected=True,
                   selection_partial=True,
                   toy_second_counts_json=json.dumps({"0": {"trigger_frames": 0,
                       "valid_frames": 0, "unknown_frames": 5, "interactive": 0}}))
        for name in audit.BODY_NAMES:
            row.update({name: 0, name + "_active_frames": 0,
                        name + "_valid_frames": 0, name + "_unknown_frames": 5})
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["unselected_evidence_discarded_frames"], 5)

    def test_duplicate_or_out_of_order_source_frames_fail(self):
        for field, value in (("frame_index", 0), ("time_seconds", 0), ("frame_index", -1)):
            frames = self.frames()
            frames[1][field] = value
            with self.subTest(field=field, value=value):
                self.assertEqual(self.verify(frames)["status"], "failed")

    def test_invalid_input_labels_fail(self):
        for field, value in (("emotion", 3), ("toy_trigger", 2),
                             ("head_shake", "yes"), ("time_seconds", "nan")):
            frames = self.frames()
            frames[0][field] = value
            with self.subTest(field=field):
                self.assertEqual(self.verify(frames)["status"], "failed")

    def test_wrong_primary_and_diagnostic_values_are_detected(self):
        for field in ("toy_interaction", "emotion", *audit.BODY_NAMES, *audit.COUNT_FIELDS,
                      "first_source_frame_index", "last_source_frame_index",
                      "emotion_valid_ratio", "observed_end_seconds"):
            row = self.window()
            row[field] += 1
            with self.subTest(field=field):
                self.assertEqual(self.verify(windows=[row])["status"], "failed")

    def test_wrong_per_second_counts_are_detected(self):
        row = self.window()
        per_second = json.loads(row["toy_second_counts_json"])
        per_second["0"]["trigger_frames"] = 4
        row["toy_second_counts_json"] = json.dumps(per_second)
        self.assertEqual(self.verify(windows=[row])["status"], "failed")

    def test_missing_duplicate_and_extra_window_rows_fail(self):
        for rows in ([], [self.window(), self.window()],
                     [self.window(), self.window(target=99)]):
            with self.subTest(rows=len(rows)):
                self.assertEqual(self.verify(windows=rows)["status"], "failed")

    def test_window_alignment_must_be_exact(self):
        row = self.window()
        row["window_start_seconds"] = .1
        self.assertEqual(self.verify(windows=[row])["status"], "failed")

    def test_empty_inputs_are_valid_without_synthetic_rows(self):
        result = self.verify([], [])
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["expected_window_rows"], 0)

    def test_missing_input_is_json_failure(self):
        result = audit.verify_windows(self.frames_path, self.windows_path)
        self.assertEqual(result["status"], "failed")
        self.assertGreater(result["error_count"], 0)

    def test_missing_columns_are_reported(self):
        self.verify()
        self.frames_path.write_text("frame_index,time_seconds\n0,0\n", encoding="utf-8")
        result = audit.verify_windows(self.frames_path, self.windows_path)
        self.assertEqual(result["status"], "failed")
        self.assertIn("missing CSV columns", result["errors"][0]["message"])

    def test_cli_stdout_only_and_failure_exit_code(self):
        self.verify()
        before = sorted(self.directory.iterdir())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = audit.main([str(self.frames_path), str(self.windows_path)])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "passed")
        self.assertEqual(sorted(self.directory.iterdir()), before)
        self.windows_path.write_text("bad\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main([str(self.frames_path), str(self.windows_path)]), 1)

    def test_report_is_exclusive_and_limited_to_own_logs(self):
        self.verify()
        logs = self.directory / "logs"
        report = logs / "audit.json"
        args = [str(self.frames_path), str(self.windows_path), "--report", str(report)]
        with mock.patch.object(audit, "LOGS_ROOT", logs):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit.main(args), 0)
            original = report.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit.main(args), 1)
            self.assertEqual(report.read_bytes(), original)
            outside = self.directory / "outside.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit.main([*args[:-1], str(outside)]), 1)
            self.assertFalse(outside.exists())

    def seat_frames(self, frames):
        empty = dict(seat_reselect_band_seconds=0, seat_reselect_history_seconds=0,
                     seat_reselect_sample_count=0, seat_reselection_count=0,
                     seat_last_reselection_time_seconds="", seat_last_reselection_sample_count=0,
                     seat_last_reselection_roi="null", seat_reselection_event="",
                     seat_departure_event="")
        for frame in frames:
            frame.update(empty)
        return frames

    def seat_window(self, row):
        row.update(seat_reselect_band_seconds=0, seat_reselect_history_seconds=0,
                   seat_reselect_sample_count=0, seat_reselection_count=0,
                   seat_last_reselection_time_seconds="", seat_last_reselection_sample_count=0,
                   seat_last_reselection_roi="null", seat_reselection_events_json="[]",
                   seat_departure_events_json="[]")
        return row

    def seat_fixture(self):
        frames = self.seat_frames(self.frames())
        event = dict(source_time_seconds=.2, sample_count=100, new_roi=[10, 20, 110, 220])
        fields = dict(seat_reselect_band_seconds=0, seat_reselect_history_seconds=10,
                      seat_reselect_sample_count=100, seat_reselection_count=1,
                      seat_last_reselection_time_seconds=.2, seat_last_reselection_sample_count=100,
                      seat_last_reselection_roi=json.dumps(event["new_roi"]))
        for frame in frames[2:]:
            frame.update(fields)
        frames[2]["seat_reselection_event"] = json.dumps(event)
        frames[2]["seat_reselect_band_seconds"] = 5
        row = self.seat_window(self.window())
        row.update(fields, seat_reselection_events_json=json.dumps([event]))
        return frames, row

    def test_seat_diagnostics_recomputed_independently(self):
        frames, row = self.seat_fixture()
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertTrue(result["seat_diagnostics_recomputed"])
        self.assertTrue(set(audit.SEAT_VALUE_FIELDS) <= set(result["compared_fields"]))

    def test_wrong_seat_counts_times_roi_and_events_are_detected(self):
        cases = {
            "seat_reselect_band_seconds": 5,
            "seat_reselect_history_seconds": 9,
            "seat_reselect_sample_count": 99,
            "seat_reselection_count": 2,
            "seat_last_reselection_time_seconds": .3,
            "seat_last_reselection_sample_count": 99,
            "seat_last_reselection_roi": "[0,0,1,1]",
            "seat_reselection_events_json": "[]",
            "seat_departure_events_json": '[{"source_time_seconds":0}]',
        }
        for field, wrong in cases.items():
            frames, row = self.seat_fixture()
            row[field] = wrong
            with self.subTest(field=field):
                result = self.verify(frames, [row])
                self.assertEqual(result["status"], "failed", result)
                self.assertTrue(any(error.get("field") == field for error in result["errors"]))

    def test_departure_confirmation_time_is_not_candidate_start(self):
        frames = self.seat_frames(self.frames(count=5, start=1.8))
        for frame in frames[:2]:
            frame["seat_leave"] = "candidate"
        event = dict(source_time_seconds=2.0, condition_start_seconds=0.0, iou=.4)
        frames[2]["seat_departure_event"] = json.dumps(event)
        row = self.seat_window(self.window(first=1.8, last=2.2))
        row.update(seat_leave=0, seat_leave_active_frames=3, seat_leave_valid_frames=3,
                   seat_leave_unknown_frames=2, seat_departure_events_json=json.dumps([event]),
                   toy_interactive_seconds=1, toy_second_counts_json=json.dumps({
                       "1": {"trigger_frames": 2, "valid_frames": 2, "unknown_frames": 0, "interactive": 0},
                       "2": {"trigger_frames": 3, "valid_frames": 3, "unknown_frames": 0, "interactive": 1}}))
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        stale = dict(event, source_time_seconds=0.0)
        frames[2]["seat_departure_event"] = json.dumps(stale)
        self.assertEqual(self.verify(frames, [row])["status"], "failed")

    def test_legacy_frames_explicitly_do_not_verify_new_seat_columns(self):
        row = self.seat_window(self.window())
        row["seat_reselection_count"] = 999
        result = self.verify(self.frames(), [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertFalse(result["seat_diagnostics_recomputed"])
        self.assertTrue(set(audit.SEAT_VALUE_FIELDS) <= set(result["not_recomputed"]))
        self.assertFalse(set(audit.SEAT_VALUE_FIELDS) & set(result["compared_fields"]))

    def test_legacy_window_also_marks_diagnostics_not_recomputed(self):
        result = self.verify(self.seat_frames(self.frames()), [self.window()])
        self.assertEqual(result["status"], "passed", result)
        self.assertFalse(result["seat_diagnostics_recomputed"])

    def test_seat_events_remain_separate_across_window_boundary(self):
        frames = self.seat_frames(self.frames(count=2, start=4.8) + self.frames(count=3, start=5, index=2))
        event = dict(source_time_seconds=5.0, new_roi=[10, 20, 110, 220], sample_count=100)
        rows = [self.seat_window(self.window(count=2, first=4.8, last=4.9, primary=0)),
                self.seat_window(self.window(count=3, first=5, last=5.2, index=2, bucket=1, primary=0))]
        frames[2]["seat_reselection_event"] = json.dumps(event)
        rows[1]["seat_reselection_events_json"] = json.dumps([event])
        self.assertEqual(self.verify(frames, rows)["status"], "passed")
        rows[0]["seat_reselection_events_json"] = json.dumps([event])
        self.assertEqual(self.verify(frames, rows)["status"], "failed")

    def test_seat_event_lists_do_not_mix_ids_or_generations(self):
        first, first_row = self.seat_fixture()
        second = self.seat_frames(self.frames(target=8, start=.5, index=5))
        third = self.seat_frames(self.frames(generation=3, start=1, index=10))
        event = dict(source_time_seconds=.7, sample_count=100, new_roi=[20, 30, 120, 230])
        history = dict(seat_reselect_history_seconds=10, seat_reselect_sample_count=100,
                       seat_reselection_count=2, seat_last_reselection_time_seconds=.7,
                       seat_last_reselection_sample_count=100,
                       seat_last_reselection_roi=json.dumps(event["new_roi"]))
        for frame in second[2:] + third:
            frame.update(history)
        second[2]["seat_reselection_event"] = json.dumps(event)
        rows = [first_row, self.seat_window(self.window(target=8, first=.5, last=.9, index=5)),
                self.seat_window(self.window(generation=3, first=1, last=1.4, index=10))]
        for row in rows:
            row["selection_partial"] = True
        rows[1].update(history, seat_reselection_events_json=json.dumps([event]))
        rows[2].update(history)
        result = self.verify(first + second + third, rows)
        self.assertEqual(result["status"], "passed", result)
        rows[2]["seat_reselection_events_json"] = json.dumps([event])
        self.assertEqual(self.verify(first + second + third, rows)["status"], "failed")

    def loss_frames(self, frames):
        for frame in frames:
            frame.update(seat_dual_loss_seconds=0, seat_dual_loss_active=0,
                         seat_invalidation_count=0, seat_invalidation_event="")
        return frames

    def loss_window(self, row):
        row.update(seat_dual_loss_seconds=0, seat_dual_loss_active=0,
                   seat_invalidation_count=0, seat_invalidation_events_json="[]")
        return row

    def loss_fixture(self):
        frames, row = self.seat_fixture()
        self.loss_frames(frames)
        self.loss_window(row)
        event = dict(source_time_seconds=.2, previous_roi=[1, 2, 3, 4],
                     reason="tracking_and_pose_lost")
        for frame in frames[2:]:
            frame.update(seat_dual_loss_seconds=1.6, seat_dual_loss_active=1,
                         seat_invalidation_count=1)
        frames[2]["seat_invalidation_event"] = json.dumps(event)
        row.update(seat_dual_loss_seconds=1.6, seat_dual_loss_active=1,
                   seat_invalidation_count=1, seat_invalidation_events_json=json.dumps([event]))
        return frames, row

    def test_dual_loss_diagnostics_recomputed_alongside_previous_seat_fields(self):
        frames, row = self.loss_fixture()
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertTrue(result["seat_diagnostics_recomputed"])
        self.assertTrue(result["dual_loss_diagnostics_recomputed"])
        self.assertTrue(set(audit.DUAL_LOSS_VALUE_FIELDS) <= set(result["compared_fields"]))

    def test_november9_inputs_still_verify_old_fields_and_skip_only_new_fields(self):
        frames, row = self.seat_fixture()
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertTrue(result["seat_diagnostics_recomputed"])
        self.assertFalse(result["dual_loss_diagnostics_recomputed"])
        self.assertTrue(set(audit.DUAL_LOSS_VALUE_FIELDS) <= set(result["not_recomputed"]))
        self.assertFalse(set(audit.SEAT_VALUE_FIELDS) & set(result["not_recomputed"]))
        row["seat_reselection_count"] = 999
        self.assertEqual(self.verify(frames, [row])["status"], "failed")

    def test_dual_loss_can_be_verified_without_previous_seat_frame_columns(self):
        frames = self.loss_frames(self.frames())
        row = self.loss_window(self.window())
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertFalse(result["seat_diagnostics_recomputed"])
        self.assertTrue(result["dual_loss_diagnostics_recomputed"])

    def test_corrupt_dual_loss_snapshot_and_event_fields_are_detected(self):
        cases = {"seat_dual_loss_seconds": 1.5, "seat_dual_loss_active": 0,
                 "seat_invalidation_count": 2, "seat_invalidation_events_json": "[]"}
        for field, wrong in cases.items():
            frames, row = self.loss_fixture()
            row[field] = wrong
            with self.subTest(field=field):
                result = self.verify(frames, [row])
                self.assertEqual(result["status"], "failed", result)
                self.assertTrue(any(error.get("field") == field for error in result["errors"]))

    def test_stale_or_nonfinite_invalidation_events_are_rejected(self):
        for event in (dict(source_time_seconds=0),
                      dict(source_time_seconds=.2, duration_seconds=float("nan"))):
            frames, row = self.loss_fixture()
            frames[2]["seat_invalidation_event"] = json.dumps(event)
            with self.subTest(event=event):
                self.assertEqual(self.verify(frames, [row])["status"], "failed")

    def test_unselected_loss_event_is_kept_but_target_specific_events_are_ignored(self):
        frames = self.loss_frames(self.seat_frames(self.frames(target=None, start=1.4)))
        event = dict(source_time_seconds=1.6, loss_start_seconds=0,
                     previous_roi=[1, 2, 3, 4], duration_seconds=1.6)
        for i, frame in enumerate(frames):
            frame.update(toy_trigger="", emotion=2,
                         **dict.fromkeys(audit.BODY_NAMES, "unknown"),
                         seat_dual_loss_seconds=1.4+i/10, seat_dual_loss_active=1,
                         seat_invalidation_count=int(i >= 2))
        frames[2]["seat_invalidation_event"] = json.dumps(event)
        frames[2]["seat_reselection_event"] = json.dumps(dict(source_time_seconds=1.6))
        row = self.loss_window(self.seat_window(self.window(target=None, first=1.4, last=1.8)))
        row.update(emotion=2, emotion_positive_frames=0, emotion_missing_frames=5,
                   emotion_valid_frames=0, emotion_valid_ratio=0,
                   toy_trigger_frames=0, toy_valid_frames=0, toy_unknown_frames=5,
                   toy_interactive_seconds=0, selection_partial=True, unselected=True,
                   toy_second_counts_json=json.dumps({"1": {"trigger_frames": 0,
                       "valid_frames": 0, "unknown_frames": 5, "interactive": 0}}),
                   seat_dual_loss_seconds=1.8, seat_dual_loss_active=1,
                   seat_invalidation_count=1, seat_invalidation_events_json=json.dumps([event]))
        for name in audit.BODY_NAMES:
            row.update({name: 0, name+"_active_frames": 0, name+"_valid_frames": 0,
                        name+"_unknown_frames": 5})
        result = self.verify(frames, [row])
        self.assertEqual(result["status"], "passed", result)
        self.assertTrue(result["dual_loss_diagnostics_recomputed"])

    def test_invalidation_events_are_separate_across_generation_and_window(self):
        frames = self.loss_frames(self.frames(count=2, start=4.8)
                                  + self.frames(count=3, start=5, index=2, generation=3))
        event = dict(source_time_seconds=5, previous_roi=[1, 2, 3, 4])
        frames[2]["seat_invalidation_event"] = json.dumps(event)
        rows = [self.loss_window(self.window(count=2, first=4.8, last=4.9, primary=0)),
                self.loss_window(self.window(count=3, generation=3, first=5,
                                             last=5.2, index=2, bucket=1, primary=0))]
        rows[1]["seat_invalidation_events_json"] = json.dumps([event])
        result = self.verify(frames, rows)
        self.assertEqual(result["status"], "passed", result)
        rows[0]["seat_invalidation_events_json"] = json.dumps([event])
        self.assertEqual(self.verify(frames, rows)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
