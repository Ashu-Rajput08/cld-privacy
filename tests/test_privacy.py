import unittest

from cld import PrivacyFilter


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.cld = PrivacyFilter()

    def test_offsets_and_punctuation(self):
        text = "मेरा email a+b@example.org है।"
        result = self.cld.protect(text)
        self.assertEqual(result.text, "मेरा email [EMAIL_1] है।")
        finding, = result.findings
        self.assertEqual(text[finding.start:finding.end], "a+b@example.org")
        self.assertNotIn("example.org", repr(result))

    def test_preserves_context(self):
        text = "500: a@example.org, b@example.org. Retry a@example.org!"
        result = self.cld.protect(text)
        self.assertEqual(result.text, "500: [EMAIL_1], [EMAIL_2]. Retry [EMAIL_1]!")
        self.assertEqual(self.cld.protect(result.text).text, result.text)

    def test_placeholder_scope(self):
        self.assertEqual(self.cld.protect("[EMAIL_1] a@example.org").text,
                         "[EMAIL_1] [EMAIL_2]")
        self.assertEqual(self.cld.protect("b@example.org").text, "[EMAIL_1]")

    def test_clean_text(self):
        for text in ("", "HTTP 404", "Python 3.13", "user@"):
            self.assertEqual(self.cld.protect(text).text, text)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.cld.protect(None)
