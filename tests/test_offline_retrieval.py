from pathlib import Path
import unittest
from offline_retrieval import retrieve

class RetrievalTest(unittest.TestCase):
    def test_relevant_policy_is_first(self):
        text = Path("sample_policy.txt").read_text()
        result = retrieve(text, "Smoking policy")
        self.assertTrue(result)
        self.assertIn("Smoking and vaping", result[0].text)

    def test_no_matches(self):
        self.assertEqual(retrieve("A cat sleeps.", "unicorn"), [])

    def test_blank_input(self):
        self.assertEqual(retrieve("", "cat"), [])
        self.assertEqual(retrieve("A cat sleeps.", ""), [])

    def test_limit(self):
        text = Path("sample_policy.txt").read_text()
        self.assertEqual(len(retrieve(text, "policy", limit=1)), 1)
