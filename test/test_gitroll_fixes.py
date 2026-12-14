"""Regression tests for the GitRoll fixes.

Covers:
- ai_conversation.generate_response no longer takes the unused
  ``message_context`` parameter.
- async_http_client methods and api_helpers.fetch_json no longer take a
  ``timeout`` parameter; they use an asyncio.timeout context manager and
  the client's default timeout instead.
- youversion.client.VERSE_SPAN_PATTERN no longer uses a reluctant
  quantifier that only matches zero repetitions, and matches the same
  verse spans as the previous pattern.
- YouVersionClient._extract_verse_text still resolves verse text through
  its three strategies after the cognitive-complexity refactor.
"""

import inspect
import unittest

from youversion.client import (
    VERSE_SPAN_PATTERN,
    YouVersionClient,
)


def _chapter_data(content):
    return {"response": {"data": {"content": content}}}


class TestGenerateResponseSignature(unittest.TestCase):
    def test_no_message_context_parameter(self):
        # ai_conversation imports the third-party openai package at module
        # level, which is not installed in every test environment; parse
        # the source instead of importing it.
        import ast
        import pathlib

        tree = ast.parse(pathlib.Path("ai_conversation.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "generate_response":
                params = [a.arg for a in node.args.args]
                self.assertNotIn("message_context", params)
                self.assertIn("user_id", params)
                self.assertIn("user_message", params)
                return
        self.fail("generate_response not found in ai_conversation.py")


class TestAsyncTimeoutSignatures(unittest.TestCase):
    def test_async_http_client_has_no_timeout_parameter(self):
        from async_http_client import AsyncHTTPClient

        for name in ("get", "post", "put", "delete", "request"):
            params = inspect.signature(getattr(AsyncHTTPClient, name)).parameters
            self.assertNotIn("timeout", params, name)

    def test_fetch_json_has_no_timeout_parameter(self):
        # api_helpers uses a package-relative import, so parse the source
        # rather than importing it under the bare top-level name.
        import ast
        import pathlib

        tree = ast.parse(pathlib.Path("api_helpers.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "fetch_json":
                params = [a.arg for a in node.args.args]
                self.assertNotIn("timeout", params)
                return
        self.fail("fetch_json not found in api_helpers.py")


class TestVerseSpanPattern(unittest.TestCase):
    def test_matches_verse_spans_until_next_verse_or_end(self):
        content = (
            '<span class="verse v1" data-x="1">'
            '<span class="label">1</span>'
            '<span class="content">In the beginning</span> more</span>'
            '<span class="verse v2"><span class="content">Second</span></span>'
        )
        matches = [(m.group(1), m.group(2)) for m in VERSE_SPAN_PATTERN.finditer(content)]
        self.assertEqual(
            matches,
            [
                (
                    "1",
                    (
                        '<span class="label">1</span>'
                        '<span class="content">In the beginning</span> more</span>'
                    ),
                ),
                ("2", '<span class="content">Second</span></span>'),
            ],
        )

    def test_matches_empty_verse_span(self):
        matches = [
            (m.group(1), m.group(2))
            for m in VERSE_SPAN_PATTERN.finditer('<span class="verse v3"></span>')
        ]
        self.assertEqual(matches, [("3", "</span>")])


class TestExtractVerseText(unittest.TestCase):
    def setUp(self):
        self.client = object.__new__(YouVersionClient)

    def test_extracts_from_verse_span_content(self):
        content = (
            '<span class="verse v1"><span class="label">1</span>'
            '<span class="content">In the beginning</span></span>'
            '<span class="verse v2"><span class="content">Second</span></span>'
        )
        self.assertEqual(
            self.client._extract_verse_text(_chapter_data(content), 1),
            "In the beginning",
        )
        self.assertEqual(
            self.client._extract_verse_text(_chapter_data(content), 2),
            "Second",
        )

    def test_extracts_via_label_pattern(self):
        content = (
            '<span class="verse v1"><span class="label">1</span>'
            '<span class="content"></span></span>'
            '<span class="label">2</span> filler '
            '<span class="content">Second verse</span>'
        )
        # Verse 2 has no verse-span content match, so the label
        # strategy supplies the text.
        self.assertEqual(
            self.client._extract_verse_text(_chapter_data(content), 2),
            "Second verse",
        )

    def test_extracts_via_fallback_span(self):
        content = (
            '<span class="verse v1">Plain <b>text</b> here</span>'
            '<span class="verse v2">Other</span>'
        )
        self.assertEqual(
            self.client._extract_verse_text(_chapter_data(content), 1),
            "Plain text here",
        )

    def test_raises_when_verse_missing(self):
        content = '<span class="verse v1"><span class="content">One</span></span>'
        with self.assertRaises(ValueError):
            self.client._extract_verse_text(_chapter_data(content), 9)


if __name__ == "__main__":
    unittest.main()
