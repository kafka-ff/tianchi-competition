import os
import subprocess
import sys
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RunDryTest(unittest.TestCase):
    def _run(self, *args):
        env = os.environ.copy()
        extra_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(p for p in ["/tmp/tianchi_diag_deps", extra_path] if p)
        return subprocess.run(
            [sys.executable, "solution/run.py", *args],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_dry_run_limit_does_not_require_api_key(self):
        result = self._run("--dry-run", "--limit", "5")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dry_run=True", result.stdout)
        self.assertIn("API调用：不会执行", result.stdout)
        self.assertIn("共 5 题", result.stdout)

    def test_dry_run_supports_start_and_limit(self):
        result = self._run("--dry-run", "--start", "50", "--limit", "50")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("题目范围：start=50 limit=50", result.stdout)
        self.assertIn("共 50 题", result.stdout)

    def test_api_run_requires_explicit_confirmation(self):
        result = self._run("--limit", "1", "--model", "qwen-max", "--output", "tmp.csv")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--confirm-api", result.stderr)


if __name__ == "__main__":
    unittest.main()
