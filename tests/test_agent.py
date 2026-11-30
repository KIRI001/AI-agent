"""Unit and integration tests for JSON parsing, duplicate detection, and tool error handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional
import pytest

from agent.llm import extract_json
from agent.memory import Memory, Note, TraceLogger
from agent.tools import execute_tool, fetch_page, read_file, save_note


# ==============================================================================
# 1. JSON Parsing Tests
# ==============================================================================

class TestJsonParsing:
    """Tests for extracting and parsing JSON from various LLM response formats."""

    def test_extract_pure_json(self) -> None:
        raw = '{"thought": "Searching for benchmarks", "tool": "web_search", "args": {"query": "qdrant"}}'
        parsed = extract_json(raw)
        assert parsed["thought"] == "Searching for benchmarks"
        assert parsed["tool"] == "web_search"
        assert parsed["args"] == {"query": "qdrant"}

    def test_extract_markdown_fenced_json(self) -> None:
        raw = """```json
{
  "thought": "I should fetch this documentation",
  "tool": "fetch_page",
  "args": {"url": "https://example.com/docs"}
}
```"""
        parsed = extract_json(raw)
        assert parsed["tool"] == "fetch_page"
        assert parsed["args"]["url"] == "https://example.com/docs"

    def test_extract_json_with_preamble_and_postscript(self) -> None:
        raw = """Here is my reasoning and chosen next action:

{
  "thought": "Saving architectural summary note",
  "tool": "save_note",
  "args": {
    "title": "Chroma Architecture",
    "content": "Chroma is an embedded in-process database.",
    "source": "https://docs.trychroma.com"
  }
}

Let me know if you would like me to fetch more sources!"""
        parsed = extract_json(raw)
        assert parsed["tool"] == "save_note"
        assert parsed["args"]["title"] == "Chroma Architecture"

    def test_extract_malformed_json_raises_value_error(self) -> None:
        raw = "I am not returning JSON here, just regular text."
        with pytest.raises(ValueError, match="Could not extract a valid JSON object"):
            extract_json(raw)


# ==============================================================================
# 2. Duplicate-Action Detection Guardrail Tests
# ==============================================================================

class TestDuplicateActionDetection:
    """Tests for guardrail detecting and preventing infinite action loops."""

    def test_detects_consecutive_duplicate(self, tmp_path: Path) -> None:
        logger = TraceLogger(tmp_path)

        # First action
        logger.log_step(1, "Searching", "web_search", {"query": "vector db"}, "results 1")
        assert not logger.is_duplicate_action("web_search", {"query": "vector db alternate"})

        # Exact duplicate action attempted
        assert logger.is_duplicate_action("web_search", {"query": "vector db"})

    def test_allows_different_arguments(self, tmp_path: Path) -> None:
        logger = TraceLogger(tmp_path)

        logger.log_step(1, "Searching Chroma", "web_search", {"query": "chroma"}, "results")
        # Same tool, different args -> should not be flagged as duplicate
        assert not logger.is_duplicate_action("web_search", {"query": "qdrant"})

    def test_allows_finish_even_if_repeated(self, tmp_path: Path) -> None:
        logger = TraceLogger(tmp_path)

        # Log a finish step
        logger.log_step(5, "I think I am done", "finish", {}, "Finished")

        # Crucial design requirement: finish should NOT be blocked so agent can re-finish after reflection
        assert not logger.is_duplicate_action("finish", {})


# ==============================================================================
# 3. Tool Error Handling & Containment Tests
# ==============================================================================

class TestToolErrorHandling:
    """Tests ensuring tool failures return descriptive observation strings rather than crashing."""

    def test_unknown_tool_returns_error_string(self) -> None:
        memory = Memory()
        obs = execute_tool("non_existent_tool", {"foo": "bar"}, memory)
        assert "Error: Unknown tool 'non_existent_tool'" in obs
        assert "Available tools are" in obs

    def test_fetch_page_invalid_url(self) -> None:
        obs = fetch_page("not_a_valid_http_address")
        assert "Error: Invalid or missing URL" in obs

    def test_fetch_page_nonexistent_domain(self) -> None:
        # Should gracefully return error string, never throw an unhandled exception
        obs = fetch_page("https://this-domain-does-not-exist-at-all-xyz12345678.com")
        assert "Tool Error (fetch_page)" in obs

    def test_read_file_security_sandbox(self) -> None:
        # Path traversal outside project boundary must be denied
        obs = read_file("../../secrets.txt")
        assert "Security Error: Access denied" in obs

    def test_read_file_missing_file(self) -> None:
        obs = read_file("does_not_exist_file.txt")
        assert "Error: File not found" in obs

    def test_save_note_validation(self) -> None:
        memory = Memory()
        # Empty title/content
        obs = save_note("", "", "", memory)
        assert "Error: Both 'title' and 'content' are required" in obs
        assert len(memory.get_notes()) == 0


# ==============================================================================
# 4. End-to-End Fake LLM Agent Execution Test
# ==============================================================================

class FakeLLM:
    """Mock LLM client executing canned reasoning cycles without external network calls."""

    def __init__(self) -> None:
        self.provider = "fake"
        self.step_counter = 0

    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if "Senior Research Analyst and Report Writer" in prompt:
            return "# Sourced Final Report\n\n## Findings\nGround truth facts verified.\n"
        return "Generic response"

    def generate_json(self, prompt: str, system_prompt: Optional[str] = None, max_retries: int = 3) -> Dict[str, Any]:
        # Planning phase
        if "Strategic Planner" in prompt:
            return {
                "sub_questions": [
                    "What is Chroma architecture?",
                    "What is Qdrant architecture?"
                ]
            }

        # Reflection Reviewer phase
        if "Quality & Reflection Reviewer" in prompt:
            return {
                "decision": "ACCEPT",
                "critique": "Adequate coverage provided in notes.",
                "missing_questions": []
            }

        # Agent Loop
        self.step_counter += 1
        if self.step_counter == 1:
            return {
                "thought": "I will save a note on Chroma",
                "tool": "save_note",
                "args": {
                    "title": "Chroma Architecture",
                    "content": "Chroma runs in-process or lightweight server.",
                    "source": "https://trychroma.com"
                }
            }
        else:
            return {
                "thought": "All questions covered, concluding research.",
                "tool": "finish",
                "args": {}
            }


def test_agent_end_to_end_with_fake_llm(tmp_path: Path) -> None:
    """Test full agent loop orchestration, reflection, and report generation with zero API calls."""
    from agent.agent import ResearchAgent

    fake_llm = FakeLLM()
    agent = ResearchAgent(
        llm=fake_llm,  # type: ignore
        run_dir=tmp_path,
        max_steps=5,
        use_chroma=False,
    )

    summary = agent.run("Compare vector databases")

    assert summary["total_steps"] >= 2
    assert summary["total_notes"] == 1
    assert Path(summary["report_path"]).exists()
    assert Path(summary["trace_path"]).exists()

    report_text = Path(summary["report_path"]).read_text(encoding="utf-8")
    assert "# Sourced Final Report" in report_text
