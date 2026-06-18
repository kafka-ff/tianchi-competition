import importlib
import sys
import types
import unittest


class AgentExtractAnswerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "openai" not in sys.modules:
            openai_stub = types.ModuleType("openai")
            openai_stub.OpenAI = object
            sys.modules["openai"] = openai_stub
        sys.path.insert(0, "solution")
        cls.agent = importlib.import_module("agent")

    def test_extracts_colon_answer(self):
        self.assertEqual(self.agent._extract_answer("答案：A", "mcq"), "A")

    def test_extracts_final_answer_phrase(self):
        self.assertEqual(self.agent._extract_answer("最终答案为 AC", "multi"), "AC")

    def test_extracts_comma_separated_letters(self):
        self.assertEqual(self.agent._extract_answer("A, C", "multi"), "AC")

    def test_v57_single_choice_sorts_then_uses_first_letter(self):
        self.assertEqual(self.agent._extract_answer("答案：CA", "mcq"), "A")

    def test_extracts_correct_option_phrase(self):
        self.assertEqual(self.agent._extract_answer("正确选项：B", "tf"), "B")

    def test_extracts_choose_phrase(self):
        self.assertEqual(self.agent._extract_answer("应选AB", "multi"), "AB")

    def test_v57_colon_pattern_stops_at_separator(self):
        self.assertEqual(self.agent._extract_answer("答案：D A A C", "multi"), "D")


if __name__ == "__main__":
    unittest.main()
