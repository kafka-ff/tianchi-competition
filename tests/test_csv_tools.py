import csv
import os
import subprocess
import sys
import tempfile
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["qid", "answer", "prompt_tokens", "completion_tokens", "total_tokens"])
        writer.writeheader()
        writer.writerows(rows)


class CsvToolsTest(unittest.TestCase):
    def test_merge_answers_recomputes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            part1 = os.path.join(tmp, "part1.csv")
            part2 = os.path.join(tmp, "part2.csv")
            out = os.path.join(tmp, "answer.csv")
            write_csv(part1, [
                {"qid": "summary", "answer": "", "prompt_tokens": "1", "completion_tokens": "1", "total_tokens": "2"},
                {"qid": "q1", "answer": "A", "prompt_tokens": "10", "completion_tokens": "2", "total_tokens": "12"},
            ])
            write_csv(part2, [
                {"qid": "q2", "answer": "BC", "prompt_tokens": "20", "completion_tokens": "3", "total_tokens": "23"},
            ])

            result = subprocess.run(
                [sys.executable, "solution/merge_answers.py", "--output", out, part1, part2],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            with open(out, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["qid"], "summary")
            self.assertEqual(rows[0]["prompt_tokens"], "30")
            self.assertEqual(rows[0]["completion_tokens"], "5")
            self.assertEqual(rows[0]["total_tokens"], "35")
            self.assertEqual([r["qid"] for r in rows[1:]], ["q1", "q2"])

    def test_compare_answers_reports_blank_and_token_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = os.path.join(tmp, "baseline.csv")
            candidate = os.path.join(tmp, "candidate.csv")
            write_csv(baseline, [
                {"qid": "summary", "answer": "", "prompt_tokens": "10", "completion_tokens": "0", "total_tokens": "10"},
                {"qid": "q1", "answer": "", "prompt_tokens": "10", "completion_tokens": "0", "total_tokens": "10"},
            ])
            write_csv(candidate, [
                {"qid": "summary", "answer": "", "prompt_tokens": "12", "completion_tokens": "1", "total_tokens": "13"},
                {"qid": "q1", "answer": "A", "prompt_tokens": "12", "completion_tokens": "1", "total_tokens": "13"},
            ])

            result = subprocess.run(
                [sys.executable, "solution/compare_answers.py", "--baseline", baseline, "--candidate", candidate],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("baseline_blank=1", result.stdout)
            self.assertIn("candidate_blank=0", result.stdout)
            self.assertIn("total_tokens_delta=3", result.stdout)


if __name__ == "__main__":
    unittest.main()
