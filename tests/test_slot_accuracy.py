"""Whole-field correctness, independent of value recovery and request accuracy."""
from unittest import TestCase

from evaluation.evaluator import InvalidPrediction, validate_prediction
from evaluation.metrics import aggregate_metrics, score_sample, score_slot
from evaluation.reporting import headline, summary


def turn(gold, prediction, absent=(), mode="normalised"):
    return score_sample(gold, prediction, list(absent), dataset="site", mode=mode)


class SlotAccuracy(TestCase):
    def test_single_and_missing(self):
        for result, correct in [({"city":"Riyadh"},1), ({"city":"in RIYADH"},1),
                                ({"city":"Jeddah"},0), ({},0)]:
            m = aggregate_metrics([turn({"city":"Riyadh"}, result)])
            self.assertEqual(m["populated_slot_accuracy"],correct)
            self.assertEqual(m["all_slot_accuracy"],correct)
            self.assertEqual(m["incorrect_populated_slot_count"],1-correct)
            self.assertIsNone(m["absent_slot_accuracy"])

    def test_list_is_one_unit(self):
        for prediction, hits, correct in [(["Sara","Ahmed"],2,1),(["Sara"],1,0),
                                           (["Sara","Ahmed","Jo"],2,0),
                                           (["Ahmed","Sara"],2,0),(["Sara","Sara"],1,0)]:
            m = aggregate_metrics([turn({"people":["Sara","Ahmed"]},{"people":prediction},["date"])])
            self.assertEqual((m["tp"],m["populated_slot_count"]),(hits,1))
            self.assertEqual(m["populated_slot_accuracy"],correct)
            self.assertEqual(m["all_slot_accuracy"],(correct+1)/2)
        self.assertTrue(turn({"people":["A","A"]},{"people":["A","A"]}).exact_match)
        self.assertFalse(turn({"people":["A","A"]},{"people":["A"]}).exact_match)

    def test_empty_controls_and_unrequested(self):
        rows = [turn({}, {}, ["date"]),turn({}, {"date":"now"}, ["date"]),
                turn({}, {}, []),turn({}, {"other":"x"}, [])]
        m = aggregate_metrics(rows)
        self.assertEqual(m["requested_slot_count"],2)
        self.assertEqual(m["unrequested_slot_count"],1)
        self.assertEqual(m["zero_requested_slot_sample_count"],2)
        self.assertEqual(m["all_slot_accuracy"],.5)
        self.assertEqual(m["absent_slot_accuracy"],1-m["absent_slot_fpr"])
        self.assertIsNone(m["populated_slot_accuracy"])
        self.assertIsNone(m["nonempty_request_exact_accuracy"])
        for k in ("all_slot_accuracy","request_macro_slot_accuracy","absent_slot_accuracy"):
            self.assertIsNone(aggregate_metrics(rows[2:])[k])

    def test_null_and_malformed_fields(self):
        for invalid in (None, "", "  ", [], [""]):
            with self.assertRaises(InvalidPrediction):
                validate_prediction({"city":invalid})
        self.assertEqual(score_slot(None,None,slot_name="city",dataset="site",
                                    mode="normalised").status,"correct_absence")
        self.assertFalse(turn({"city":"Riyadh"}, {"city":None}).exact_match)

    def test_failure_is_neither_absence_nor_false_fill(self):
        rows = [turn({"city":"A"},None,["date"]),turn({}, {},["time"])]
        m = aggregate_metrics(rows)
        self.assertEqual(m["inference_failure_count"],1)
        self.assertEqual(m["absent_slot_accuracy"],.5)
        self.assertEqual(m["observed_absent_slot_accuracy"],1)
        self.assertEqual(m["absent_slot_fpr"],0)
        self.assertEqual(m["failed_absent_slot_count"],1)
        self.assertEqual(m["all_slot_accuracy"],1/3)
        self.assertIsNone(aggregate_metrics(rows[:1])["absent_slot_fpr"])

    def test_micro_macro_and_historical_aliases(self):
        args = [({"date":"١ May"},{"date":["1 MAY"]},[]),
                ({"city":"Paris"},{"city":"Rome","date":"now","time":"1"},["date","time"]),
                ({},{},[])]
        m = summary([turn(*r) for r in args],[turn(*r,mode="strict") for r in args])
        self.assertEqual(m["all_slot_accuracy"],.25)
        self.assertEqual(m["request_macro_slot_accuracy"],.5)
        self.assertEqual(m["request_exact_accuracy"],2/3)
        self.assertEqual(m["nonempty_request_exact_accuracy"],.5)
        self.assertEqual(m["populated_slot_accuracy"],m["exact_slot_accuracy"])
        self.assertEqual(m["populated_accuracy"],m["populated_slot_accuracy"])
        self.assertEqual(m["strict_f1"],0)
        self.assertIn("N/A",headline(summary([],[])))

    def test_multiturn_counts_current_requests_only(self):
        from tests.test_finetuning import sample
        from evaluation.runner import breakdowns
        from evaluation.runner import metrics
        group = [sample(i,{}) for i in (1,2)]
        group[1].record["previously_extracted"] = {"city":"A"}
        slices = breakdowns(group)
        self.assertEqual(metrics(slices["capability","multi_turn"])["requested_slot_count"],6)
        self.assertEqual(metrics(slices["slot","people"])["populated_slot_count"],2)
        self.assertEqual(metrics(slices["capability","multi_value"])["requested_slot_count"],4)


    def test_terminal_markdown_and_json_rates(self):
        from evaluation.reporting import COLUMNS, markdown
        m = summary([turn({}, {},["city"])],[turn({}, {},["city"],"strict")])
        self.assertTrue(COLUMNS.keys() <= m.keys())
        self.assertIn("Populated N/A",headline(m))
        table = markdown([m], ["requests"])
        for name in COLUMNS.values():
            self.assertIn(name,table)
        self.assertIn("N/A",table)
