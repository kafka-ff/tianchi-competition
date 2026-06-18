import sys
import unittest


sys.path.insert(0, "solution")
import retrieve


class RetrieveTest(unittest.TestCase):
    def test_v57_retrieval_defaults_are_large_context(self):
        self.assertEqual(retrieve.split_chunks.__defaults__, (1500, 200))
        self.assertEqual(retrieve.retrieve.__defaults__, (15, 1500, 200))

    def test_junk_detector_filters_directory_chunks(self):
        junk = "目录\n" + ("第一章 .................... 1\n" * 8)
        useful = "保单贷款 现金价值 80% 可以申请。" * 20

        self.assertTrue(retrieve._is_junk(junk))
        self.assertFalse(retrieve._is_junk(useful))


if __name__ == "__main__":
    unittest.main()
