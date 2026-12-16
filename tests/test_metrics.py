import unittest
from copy import deepcopy

from evaluation.metrics import (
    SlotResult,
    aggregate_metrics,
    latency_metrics,
    normalise_value,
    score_sample,
    score_slot,
    values_match,
)


class MatchingTests(unittest.TestCase):
    def test_normalisation(self):
        cases = [
            ("personal", "title", "  THE   Cafe\u0301\tStraße  ", "café strasse"),
            ("personal", "due", "by Thursday", "thursday"),
            ("personal", "date", "يوم الخميس", "الخميس"),
            ("personal", "time", "at ٣:۴۵pm", "3:45pm"),
            ("personal", "date", "on Monday", "monday"),
            ("personal", "duration", "for 30 minutes", "30 minutes"),
            ("personal", "person_role", "from", "from"),
            ("personal", "title", "the", "the"),
            ("site", "radius", "٠١٢٣٤٥٦٧٨٩", "0123456789"),
            ("site", "radius", "۰۱۲۳۴۵۶۷۸۹", "0123456789"),
        ]
        for dataset, slot, value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(normalise_value(value, slot_name=slot, dataset=dataset), expected)

    def test_equivalences_are_symmetric_and_only_normalised(self):
        cases = [
            ("personal", "date", "الخميس", "خميس"),
            ("site", "city", "لمكة", "مكة"),
            ("site", "place", "للعليا", "العليا"),
            ("site", "place", "بالعليا", "العليا"),
            ("site", "places", "والملقا", "الملقا"),
            ("site", "place", "عند حي النزهة", "النزهة"),
            ("site", "place", "في حي الصحافة", "الصحافة"),
            ("site", "place", "near Al Olaya district", "Al Olaya"),
            ("site", "business_type", "Coffee Shop", "coffee"),
            ("site", "business_type", "book store", "book"),
            ("site", "radius", "٣ كم", "3 كم"),
            ("personal", "title", "  Prepare   SLIDES ", "prepare slides"),
        ]
        for dataset, slot, a, b in cases:
            with self.subTest(a=a, b=b):
                options = {"dataset": dataset, "slot_name": slot}
                self.assertTrue(values_match(a, b, **options, mode="normalised"))
                self.assertTrue(values_match(b, a, **options, mode="normalised"))
                self.assertFalse(values_match(a, b, **options, mode="strict"))

    def test_free_text_and_repeated_prefixes(self):
        for slot, text, shortened in [
            ("title", "On call", "call"),
            ("title", "For sale", "sale"),
            ("subject", "At risk", "risk"),
            ("content", "By design", "design"),
            ("notes", "يوم جميل", "جميل"),
            ("title", "the the report", "report"),
            ("date", "on on Monday", "Monday"),
            ("place", "near near the mall", "mall"),
        ]:
            with self.subTest(text=text):
                dataset = "site" if slot == "place" else "personal"
                self.assertFalse(values_match(text, shortened, slot_name=slot, dataset=dataset, mode="normalised"))

    def test_arabic_initial_letters_in_gold_names_and_free_text(self):
        for slot in ("person", "people", "title"):
            for gold, truncated in [("وليد", "ليد"), ("باسم", "اسم"), ("ليلى", "يلى")]:
                with self.subTest(slot=slot, gold=gold):
                    self.assertFalse(values_match(gold, truncated, slot_name=slot, dataset="personal", mode="normalised"))

    def test_clitics_attached_to_predicted_people(self):
        for gold, predicted in [("عمر", "وعمر"), ("ليلى", "وليلى"), ("خالد", "لخالد"), ("سارة", "بسارة")]:
            with self.subTest(gold=gold):
                options = {"dataset": "personal", "slot_name": "people"}
                self.assertTrue(values_match(gold, predicted, **options, mode="normalised"))
                self.assertFalse(values_match(gold, predicted, **options, mode="strict"))

    def test_preserve_meaningful_differences(self):
        cases = [
            ("site", "place", "Riyadh Park mall", "Riyadh"),
            ("site", "place", "24.71, 46.67", "2471 4667"),
            ("site", "brand", "Barn's", "Barns"),
            ("site", "figures", "SAR 100,000", "SAR 100000"),
            ("site", "brand", "coffee shop", "coffee"),
            ("personal", "business_type", "coffee shop", "coffee"),
            ("personal", "title", "near the mall", "mall"),
            ("personal", "people", "Sara Hassan", "Sara"),
            ("personal", "time", "3pm", "15:00"),
            ("personal", "person", "وسارة", "بسارة"),
            ("personal", "person", "ليلى", "ليلا"),
            ("personal", "date", "Thursday", "next Thursday"),
        ]
        for dataset, slot, a, b in cases:
            with self.subTest(a=a, b=b):
                self.assertFalse(values_match(a, b, dataset=dataset, slot_name=slot, mode="normalised"))

    def test_url_path_and_query(self):
        options = {"dataset": "site", "slot_name": "place", "mode": "normalised"}
        url = "https://maps.app.goo.gl/x7Lq2KpZ9?id=Ab"
        self.assertTrue(values_match(url, url.replace("maps", "MAPS"), **options))
        self.assertFalse(values_match(url, url.lower(), **options))
        self.assertFalse(values_match(url, url.replace("Ab", "ab"), **options))
        self.assertFalse(values_match(f"({url})", f"({url.lower()})", **options))


class SlotTests(unittest.TestCase):
    def test_multiple_values(self):
        gold = ["Omar", "Sara Hassan"]
        cases = [
            (gold, SlotResult(2, 0, 0, "exact")),
            (gold[::-1], SlotResult(2, 0, 0, "incorrect")),
            (["Omar"], SlotResult(1, 0, 1, "incorrect")),
            (["Omar", "Omar"], SlotResult(1, 1, 1, "incorrect")),
            (["Omar", "Layla"], SlotResult(1, 1, 1, "incorrect")),
            (gold + ["Layla"], SlotResult(2, 1, 0, "incorrect")),
            (None, SlotResult(0, 0, 2, "missing")),
        ]
        for mode in ("strict", "normalised"):
            for predicted, expected in cases:
                with self.subTest(predicted=predicted, mode=mode):
                    slot = score_slot(gold, predicted, dataset="personal", slot_name="people", mode=mode)
                    self.assertEqual(slot, expected)

    def test_duplicate_gold_values(self):
        slot = score_slot(["Omar", "Omar"], "Omar", dataset="personal", slot_name="people", mode="strict")
        self.assertEqual(slot, SlotResult(1, 0, 1, "incorrect"))

    def test_maximum_matching_reassigns_first_match(self):
        # The first value can take either prediction. The second can only take the first.
        slot = score_slot(
            ["سارة", "وسارة"], ["وسارة", "بسارة"],
            dataset="personal", slot_name="people", mode="normalised",
        )
        self.assertEqual(slot, SlotResult(2, 0, 0, "incorrect"))

    def test_singleton_list_and_string(self):
        for mode in ("strict", "normalised"):
            result = score_sample(
                {"people": ["Layla"]}, {"people": "Layla"}, [], dataset="personal", mode=mode
            )
            status = "exact" if mode == "normalised" else "incorrect"
            self.assertEqual(result.slots["people"], SlotResult(1, 0, 0, status))
            self.assertEqual(result.exact_match, mode == "normalised")

    def test_scalar_type_can_have_multiple_spans(self):
        gold = {"floor_area": ["90 m²", "150 m²", "60 m²"]}
        actual = {"floor_area": ["٩٠ m²", "150 m²", "60 m²"]}
        originals = deepcopy((gold, actual))
        result = score_sample(gold, actual, [], dataset="site", mode="normalised")
        self.assertTrue(result.exact_match)
        self.assertEqual(result.slots["floor_area"].tp, 3)
        self.assertEqual((gold, actual), originals)
        actual["floor_area"].reverse()
        reversed_result = score_sample(gold, actual, [], dataset="site", mode="normalised")
        self.assertFalse(reversed_result.exact_match)
        self.assertEqual(reversed_result.slots["floor_area"].tp, 3)


class SampleTests(unittest.TestCase):
    def test_raw_counts(self):
        options = {"dataset": "personal", "mode": "strict"}
        results = [
            score_sample({"people": ["A", "B"], "date": "Monday", "time": "3pm"},
                         {"people": ["A", "B"], "date": "Sunday"}, ["title"], **options),
            score_sample({"time": "3pm"}, None, ["title"], **options),
            score_sample({}, None, ["date"], **options),
            score_sample({}, {}, ["date"], **options),
            score_sample({}, {"date": "today", "other": "extra"}, ["date"], **options),
            score_sample({"time": "3pm"}, {}, [], **options),
        ]
        expected = {
            "expected_slot_count": 5,
            "exact_slot_count": 1,
            "missing_slot_count": 2,
            "incorrect_slot_count": 1,
            "failed_populated_slot_count": 1,
            "observed_absent_slot_count": 3,
            "unexpected_slot_count": 1,
            "exact_sample_count": 1,
            "inference_failure_count": 2,
            "expected_empty_sample_count": 3,
            "correct_empty_sample_count": 1,
            "false_empty_sample_count": 1,
        }
        metrics = aggregate_metrics(results)
        empty = aggregate_metrics([])
        for key, count in expected.items():
            self.assertEqual(metrics[key], count, key)
            self.assertEqual(empty[key], 0, key)
        self.assertEqual(metrics["absent_slot_fpr"], 1 / 3)
        self.assertEqual(metrics["exact_slot_accuracy"], 1 / 5)

    def test_perfect_overlapping_spans(self):
        gold = {"date": "tomorrow", "time": "3pm", "duration": "from 3pm to 5pm"}
        result = score_sample(gold, gold, ["title", "recurrence"], dataset="personal", mode="strict")
        metrics = aggregate_metrics([result])
        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["absent_slot_fpr"], 0)
        for key in ("micro_precision", "micro_recall", "micro_f1", "exact_slot_accuracy",
                    "sample_exact_match_accuracy"):
            self.assertEqual(metrics[key], 1)

    def test_wrong_slot_assignments(self):
        result = score_sample(
            {"event_date": "today", "event_time": "3pm"}, {"date": "today", "time": "3pm"},
            ["date", "time"], dataset="personal", mode="strict",
        )
        metrics = aggregate_metrics([result])
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (0, 2, 2))
        self.assertEqual(metrics["absent_slot_fpr"], 1)
        self.assertEqual(metrics["missing_slot_rate"], 1)
        self.assertFalse(result.exact_match)

    def test_absent_and_unrequested_slots(self):
        result = score_sample(
            {"place": "Riyadh Park mall"},
            {"place": "Riyadh Park mall", "city": ["Riyadh", "Jeddah"], "other": "mall"},
            ["city", "radius"], dataset="site", mode="strict",
        )
        metrics = aggregate_metrics([result])
        self.assertEqual(result.slots["city"].status, "unexpected")
        self.assertEqual(result.slots["other"].status, "unrequested")
        self.assertEqual(metrics["unrequested_slot_count"], 1)
        self.assertEqual(metrics["fp"], 3)
        self.assertEqual(metrics["absent_slot_fpr"], 0.5)
        self.assertEqual(metrics["exact_slot_accuracy"], 1)
        self.assertFalse(result.exact_match)

    def test_micro_pooling_missing_and_incorrect_values(self):
        options = {"dataset": "personal", "mode": "strict"}
        results = [
            score_sample({"date": "Sunday", "time": "11"}, {"time": "12"}, [], **options),
            score_sample({"people": ["A", "B"]}, {"people": ["A", "B"]}, [], **options),
        ]
        metrics = aggregate_metrics(iter(results))
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (2, 1, 2))
        self.assertAlmostEqual(metrics["micro_precision"], 2 / 3)
        self.assertEqual(metrics["micro_recall"], 0.5)
        self.assertAlmostEqual(metrics["micro_f1"], 4 / 7)
        for key in ("missing_slot_rate", "incorrect_value_rate", "exact_slot_accuracy"):
            self.assertAlmostEqual(metrics[key], 1 / 3)
        self.assertEqual(metrics["sample_exact_match_accuracy"], 0.5)

    def test_failures_and_empty_predictions(self):
        gold = {"people": ["A", "B"]}
        options = {"dataset": "personal", "mode": "normalised"}
        failed = score_sample(gold, None, ["date"], **options)
        self.assertTrue(failed.failed)
        self.assertFalse(failed.predicted_empty)
        self.assertEqual(failed.slots["people"].fn, 2)
        results = [
            failed,
            score_sample({}, None, ["date"], **options),
            score_sample({}, {}, ["date"], **options),
            score_sample({}, {"date": "Sunday"}, ["date"], **options),
            score_sample(gold, {}, [], **options),
            score_sample(gold, gold, [], **options),
        ]
        metrics = aggregate_metrics(results)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (2, 1, 4))
        self.assertEqual(metrics["failed_slot_count"], 3)
        self.assertEqual(metrics["failed_absent_slot_count"], 2)
        self.assertEqual(metrics["absent_slot_fpr"], 0.5)
        self.assertEqual(metrics["false_empty_prediction_rate"], 0.5)
        for key in ("correct_empty_prediction_rate", "sample_exact_match_accuracy",
                    "exact_slot_accuracy", "missing_slot_rate", "inference_failure_rate"):
            self.assertAlmostEqual(metrics[key], 1 / 3)

    def test_zero_denominators(self):
        options = {"dataset": "site", "mode": "strict"}
        self.assertIsNone(aggregate_metrics([])["inference_failure_rate"])
        empty = aggregate_metrics([score_sample({}, {}, [], **options)])
        self.assertEqual(empty["sample_exact_match_accuracy"], 1)
        for key in ("micro_precision", "micro_recall", "micro_f1", "absent_slot_fpr",
                    "exact_slot_accuracy", "false_empty_prediction_rate"):
            self.assertIsNone(empty[key])
        missed = aggregate_metrics([score_sample({"city": "Riyadh"}, {}, [], **options)])
        for key in ("micro_precision", "micro_recall", "micro_f1"):
            self.assertEqual(missed[key], 0)
        extra = aggregate_metrics([score_sample({}, {"city": "Riyadh"}, ["city"], **options)])
        self.assertIsNone(extra["micro_recall"])
        self.assertEqual(extra["micro_f1"], 0)
        failed = aggregate_metrics([score_sample({}, None, ["city"], **options)])
        self.assertEqual(failed["sample_exact_match_accuracy"], 0)
        self.assertEqual(failed["correct_empty_prediction_rate"], 0)
        self.assertIsNone(failed["absent_slot_fpr"])


class LatencyTests(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(latency_metrics(range(20, 0, -1)), {"mean_ms": 10.5, "median_ms": 10.5, "p95_ms": 19})
        self.assertEqual(latency_metrics([10, 1, 4]), {"mean_ms": 5, "median_ms": 4, "p95_ms": 10})
        self.assertEqual(latency_metrics([7])["p95_ms"], 7)

    def test_no_timings(self):
        self.assertEqual(latency_metrics([]), {"mean_ms": None, "median_ms": None, "p95_ms": None})
