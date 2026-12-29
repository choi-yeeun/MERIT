"""CPU-only tests for EgoLifeQA target alignment."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from hit_rate_egolife import analyze_question, locate


class AlignmentTests(unittest.TestCase):
    def test_minute_boundary_changes_the_hit(self):
        # Adjacent clips in the released DAY1 A1_JAKE caption index.
        left, right = (112153000, 112155900), (112160200, 112163000)
        target, gap = locate(112160000, [left, right])
        self.assertTrue(gap)
        self.assertEqual(target, left)  # one second away versus two
        history = [{"round_num": 1, "retrieved_content": ["[DAY1 12:15:30 - DAY1 12:15:59]"]}]
        self.assertEqual(analyze_question(history, [target], 0)["found_targets"], 1)

    def test_hour_and_day_boundaries(self):
        before = (112593000, 112595900)
        self.assertEqual(locate(113000000, [before, (113000200, 113003000)]), (before, True))
        after = (200000000, 200003000)
        self.assertEqual(locate(123595900, [(123593000, 123595700), after]), (after, True))

    def test_released_target_across_the_hour(self):
        # EgoLifeQA question 140, second target on DAY1.
        left, right = (120490000, 120491500), (121355900, 121360000)
        self.assertEqual(locate(121093702, [left, right]), (left, True))

    def test_frame_offset_in_one_second_gap(self):
        left, right = (113160000, 113163000), (113163100, 113165900)
        self.assertEqual(locate(113163014, [left, right]), (right, True))
        self.assertEqual(locate(113163010, [left, right]), (left, True))

    def test_inclusive_endpoints_and_ties(self):
        a, b = (112000000, 112000500), (112000700, 112001000)
        self.assertEqual(locate(a[1], [a, b]), (a, False))
        self.assertEqual(locate(b[0], [a, b]), (b, False))
        self.assertEqual(locate(112000600, [a, b]), (a, True))
        self.assertEqual(locate(112000601, [a, b]), (b, True))
        self.assertEqual(locate(112000600, [b, a]), (b, True))
