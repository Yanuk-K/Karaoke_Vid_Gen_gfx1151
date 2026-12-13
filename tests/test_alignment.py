"""Offline tests for the phrase re-flow and LLM repeat helpers.

Run with:  PYTHONPATH=services/api:. .venv/bin/python -m unittest discover -s tests
These do not load the aligner or call a network endpoint.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "services" / "api"), str(ROOT)]

from services.engine.alignment import llm_matcher, phrase_aligner as pa  # noqa: E402


class Line:
    def __init__(self, start: float, end: float):
        self.start = start
        self.end = end


class PhraseTests(unittest.TestCase):
    def test_build_phrases_from_chunks_keeps_order_and_text(self):
        transcript = {
            "chunks": [
                {"start": 1.0, "end": 5.0, "text": "first"},
                {"start": 6.5, "end": 9.0, "text": "second"},
                {"start": 9.5, "end": 9.0, "text": "bad"},
            ]
        }
        phrases = pa.build_phrases(transcript, [], "en")
        self.assertEqual([p.text for p in phrases], ["first", "second"])
        self.assertEqual([p.start for p in phrases], [1.0, 6.5])

    def test_sung_targets_skip_short_and_empty_phrases(self):
        phrases = [
            pa.Phrase(0.0, 1.0, "oh"),
            pa.Phrase(2.0, 6.0, "a real line"),
            pa.Phrase(7.0, 12.0, ""),
        ]
        self.assertEqual(pa._sung_targets(phrases, "en"), [1])

    def test_text_similarity_is_script_aware(self):
        self.assertGreater(pa.text_similarity("불타오르는 내 마음에", "불타오르는 내 마음에", "ko"), 0.99)
        self.assertLess(pa.text_similarity("완전히 다른 말", "전혀 상관 없음", "ko"), 0.5)

    def test_reflow_without_phrases_is_a_noop(self):
        lines = ["a", "b"]
        aligned = [Line(0.0, 1.0), Line(1.0, 2.0)]
        out, report = pa.reflow_and_expand(None, lines, aligned, [], None, "en")
        self.assertIs(out, aligned)
        self.assertEqual(report["blocks"], 0)

    def test_fit_mapping_pads_truncated_map_that_covers_all_lines(self):
        lines = ["a", "b", "c", "d"]
        phrases = [pa.Phrase(i * 5, i * 5 + 4, "") for i in range(4)]
        fit, padded = pa._fit_mapping([[0, 1], [2, 3]], lines, phrases, "en")
        self.assertTrue(padded)
        self.assertEqual(len(fit), 4)
        self.assertEqual(fit[2:], [[], []])

    def test_fit_mapping_rejects_incomplete_map(self):
        lines = ["a", "b", "c", "d"]
        phrases = [pa.Phrase(i * 5, i * 5 + 4, "") for i in range(4)]
        fit, padded = pa._fit_mapping([[0, 1]], lines, phrases, "en")
        self.assertIsNone(fit)
        self.assertFalse(padded)


class MappingTests(unittest.TestCase):
    def test_validate_accepts_complete_mapping(self):
        lines = ["a", "b", "c", "d"]
        phrases = [pa.Phrase(0, 4, "ab"), pa.Phrase(5, 9, "cd"), pa.Phrase(10, 14, "")]
        self.assertIsNotNone(pa._validate_mapping([[0, 1], [2, 3], []], lines, phrases, "en"))

    def test_validate_rejects_missing_line(self):
        lines = ["a", "b", "c", "d"]
        phrases = [pa.Phrase(0, 4, "ab"), pa.Phrase(5, 9, "c"), pa.Phrase(10, 14, "")]
        self.assertIsNone(pa._validate_mapping([[0, 1], [2], []], lines, phrases, "en"))

    def test_validate_rejects_bad_index_and_order(self):
        lines = ["a", "b", "c"]
        phrases = [pa.Phrase(0, 6, "abc")]
        self.assertIsNone(pa._validate_mapping([[0, 1, 9]], lines, phrases, "en"))
        self.assertIsNone(pa._validate_mapping([[1, 0, 2]], lines, phrases, "en"))

    def test_repair_inserts_missing_line_between_neighbours(self):
        phrases = [pa.Phrase(0, 4, ""), pa.Phrase(5, 9, ""), pa.Phrase(10, 14, "")]
        repaired = pa._repair_mapping([[0, 1], [], [3]], ["a", "b", "c", "d"], phrases, "en")
        self.assertEqual(repaired, [[0, 1], [2], [3]])

    def test_repair_inserts_inside_one_phrase(self):
        repaired = pa._repair_mapping([[0, 2]], ["a", "b", "c"], [pa.Phrase(0, 6, "")], "en")
        self.assertEqual(repaired, [[0, 1, 2]])


class LlmTests(unittest.TestCase):
    def test_settings_fall_back_to_openai_model(self):
        env = {"LYRICS_LLM_MODEL": "", "OPENAI_MODEL": "some-model"}
        with mock.patch.dict(os.environ, env, clear=False):
            settings = llm_matcher.llm_settings()
        self.assertEqual(settings["model"], "some-model")

    def test_settings_absent(self):
        env = {"LYRICS_LLM_MODEL": "", "OPENAI_MODEL": ""}
        with mock.patch.dict(os.environ, env, clear=False):
            self.assertIsNone(llm_matcher.llm_settings())

    def test_choose_repeat_block_reads_letter(self):
        settings = {"model": "m", "base_url": "u", "api_key": ""}
        with mock.patch.object(llm_matcher, "_post", return_value='{"choice": "B"}'):
            self.assertEqual(llm_matcher.choose_repeat_block("x", ["a", "b", "c"], settings), 1)

    def test_choose_repeat_block_null(self):
        settings = {"model": "m", "base_url": "u", "api_key": ""}
        with mock.patch.object(llm_matcher, "_post", return_value='{"choice": null}'):
            self.assertIsNone(llm_matcher.choose_repeat_block("x", ["a"], settings))

    def test_parse_matches_ignores_out_of_range(self):
        content = '{"matches": [[0, 4], [1, 0], [99, 0], [2, 99]]}'
        self.assertEqual(llm_matcher._parse_matches(content, 3, 5), {0: 4, 1: 0})


if __name__ == "__main__":
    unittest.main()
