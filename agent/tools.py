"""Tool definitions and safe execution registry for the Autonomous Research Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests
from bs4 import BeautifulSoup

from agent.memory import Memory

# Safe DuckDuckGo search imports preferring the modern ddgs package
try:
    from ddgs import DDGS as ModernDDGS
except ImportError:
    ModernDDGS = None  # type: ignore

try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        from duckduckgo_search import DDGS as LegacyDDGS  # type: ignore
except ImportError:
    LegacyDDGS = None  # type: ignore

DDGS = ModernDDGS or LegacyDDGS


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


def _raw_search(query: str, max_results: int) -> List[Dict[str, Any]]:
    """Helper to perform search with DDGS across ddgs (auto/bing) or duckduckgo_search."""
    if ModernDDGS is not None:
        for backend in ("auto", "bing"):
            try:
                with ModernDDGS() as ddgs:
                    res = ddgs.text(query, max_results=max_results, backend=backend)
                    items = list(res) if res else []
                    # Filter out sponsored ad redirects if organic results are present
                    organic = [r for r in items if "bing.com/aclick" not in (r.get("href") or r.get("url", ""))]
                    if organic:
                        return organic
                    if items and backend == "bing":
                        return items
            except Exception:
                continue

    if LegacyDDGS is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with LegacyDDGS() as ddgs:
                    res = ddgs.text(query, max_results=max_results)
                    if res:
                        return list(res)
        except Exception:
            pass

    return []


def web_search(query: str, max_results: int = 5) -> str:
    """Execute a DuckDuckGo web search and return structured snippets with URLs.

    Args:
        query: The search keywords or query string.
        max_results: Maximum number of search results to return.

    Returns:
        Formatted string containing titles, URLs, and snippets.
    """
    cleaned_query = query.strip() if query else ""
    if not cleaned_query:
        return "Error: Search query cannot be empty."

    if DDGS is None:
        return "Error: Neither ddgs nor duckduckgo_search package is installed."

    results: List[Dict[str, Any]] = []

    # Attempt 1: Raw search query
    try:
        results = _raw_search(cleaned_query, max_results=max_results)
    except Exception:
        results = []

    # Attempt 2: Fallback to keyword-focused query if first attempt returned no results
    if not results:
        # Remove common stop words and punctuation for broader search match
        stop_words = {"vs", "versus", "for", "a", "an", "the", "and", "in", "of", "to", "with", "is", "are"}
        words = [w.strip("?,.:;\"'") for w in cleaned_query.split()]
        simplified = " ".join([w for w in words if w.lower() not in stop_words and len(w) > 1][:6])
        if simplified and simplified != cleaned_query:
            try:
                results = _raw_search(simplified, max_results=max_results)
            except Exception:
                results = []

    if not results:
        return f"No results found for query: '{query}'. Try a shorter or more specific keyword query."

    formatted_results: List[str] = []
    for i, res in enumerate(results[:max_results], start=1):
        title = res.get("title", "Untitled")
        href = res.get("href") or res.get("url", "")
        snippet = res.get("body") or res.get("snippet", "No description available.")
        formatted_results.append(
            f"[{i}] {title}\n"
            f"    URL: {href}\n"
            f"    Snippet: {snippet}"
        )

    return "\n\n".join(formatted_results)


def fetch_page(url: str, max_chars: int = 4000) -> str:
    """Fetch a web page, extract readable text, and safely truncate.

    Args:
        url: The HTTP/HTTPS web address to scrape.
        max_chars: Character limit to avoid context blowup.

    Returns:
        Clean readable text extracted from the web page.
    """
    if not url or not url.strip().startswith(("http://", "https://")):
        return f"Error: Invalid or missing URL '{url}'. URL must start with http:// or https://."

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    }

    try:
        response = requests.get(url.strip(), headers=headers, timeout=12)
        response.raise_for_status()

        # Parse and extract readable body content
        soup = BeautifulSoup(response.text, "html.parser")

        # Strip unnecessary tags
        for element in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "svg"]):
            element.decompose()

        # Extract text lines and collapse whitespace
        lines = (line.strip() for line in soup.get_text().splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = "\n".join(chunk for chunk in chunks if chunk)

        if not text:
            return f"Warning: Successfully accessed '{url}', but no readable text could be extracted."

        if len(text) > max_chars:
            return (
                text[:max_chars]
                + f"\n\n[Content truncated at {max_chars} characters. Use specific queries if more detail is needed.]"
            )
        return text

    except requests.exceptions.Timeout:
        return f"Tool Error (fetch_page): Request timed out after 12 seconds for URL: {url}"
    except requests.exceptions.HTTPError as e:
        return f"Tool Error (fetch_page): HTTP error {e.response.status_code if e.response else ''} when fetching {url}: {str(e)}"
    except requests.exceptions.RequestException as e:
        return f"Tool Error (fetch_page): Network request failed for {url}: {str(e)}"
    except Exception as e:
        return f"Tool Error (fetch_page): Unexpected error while processing {url}: {str(e)}"


def read_file(path: str) -> str:
    """Read contents of a local file within safe project boundaries.

    Args:
        path: Relative or absolute path to the file.

    Returns:
        The content of the file or an error message.
    """
    try:
        target_path = Path(path).resolve()
        cwd = Path.cwd().resolve()

        # Ensure sandbox constraint: prevent reading outside current workspace
        if not str(target_path).startswith(str(cwd)):
            return f"Security Error: Access denied. Cannot read file outside project directory: {path}"

        if not target_path.exists():
            return f"Error: File not found: {path}"

        if target_path.is_dir():
            return f"Error: '{path}' is a directory, not a file."

        content = target_path.read_text(encoding="utf-8", errors="replace")
        if len(content) > 5000:
            return content[:5000] + f"\n\n[Content truncated at 5000 characters from {path}]"
        return content

    except Exception as e:
        return f"Tool Error (read_file): Failed reading {path}: {str(e)}"


def save_note(title: str, content: str, source: str, memory: Memory) -> str:
    """Persist a discovered factual finding into agent memory.

    Args:
        title: Short descriptive title of the finding.
        content: Detailed findings or extracted facts.
        source: Sourced URL or origin.
        memory: The agent's memory instance.

    Returns:
        Confirmation status string.
    """
    if not title or not content:
        return "Error: Both 'title' and 'content' are required to save a note."

    note = memory.add_note(title=title, content=content, source=source or "Unknown Source")
    return f"Successfully saved note '{note.title}' (Source: {note.source}). Total notes saved: {len(memory.get_notes())}."


def finish() -> str:
    """Signal that research is complete and proceed to reflection/review."""
    return "Research completion signal acknowledged. Initiating quality and coverage review."


# Schema descriptions provided to the LLM
TOOL_DEFINITIONS = [
    {
        "name": "web_search",
        "description": "Search the web via DuckDuckGo for articles, benchmarks, docs, and comparisons. Returns titles, URLs, and snippets.",
        "parameters": {
            "query": {"type": "string", "description": "The search keywords or query."},
            "max_results": {"type": "integer", "description": "Optional, max results to fetch (default: 5)."},
        },
        "required": ["query"],
    },
    {
        "name": "fetch_page",
        "description": "Fetch and extract readable text from a specific web URL.",
        "parameters": {
            "url": {"type": "string", "description": "The full HTTP/HTTPS URL to fetch."},
            "max_chars": {"type": "integer", "description": "Optional character limit (default: 4000)."},
        },
        "required": ["url"],
    },
    {
        "name": "read_file",
        "description": "Read contents of a local project file (e.g. data or local documentation).",
        "parameters": {
            "path": {"type": "string", "description": "Path to the local file to read."},
        },
        "required": ["path"],
    },
    {
        "name": "save_note",
        "description": "Save a key research finding, benchmark, or comparison fact to persistent memory with citation.",
        "parameters": {
            "title": {"type": "string", "description": "Descriptive title of this finding."},
            "content": {"type": "string", "description": "Comprehensive notes, data points, or analysis."},
            "source": {"type": "string", "description": "Source URL or origin citation."},
        },
        "required": ["title", "content", "source"],
    },
    {
        "name": "finish",
        "description": "Signal that you have gathered sufficient information on all plan questions and are ready for review.",
        "parameters": {},
        "required": [],
    },
]


def execute_tool(name: str, args: Dict[str, Any], memory: Memory) -> str:
    """Dispatch and safely execute a tool call with error containment.

    Args:
        name: Name of the tool to execute.
        args: Dictionary of arguments passed by the LLM.
        memory: The memory container to mutate if applicable.

    Returns:
        Observation string to feed back into the agent loop.
    """
    try:
        if name == "web_search":
            query = args.get("query", "")
            max_results = int(args.get("max_results", 5))
            return web_search(query=query, max_results=max_results)

        elif name == "fetch_page":
            url = args.get("url", "")
            max_chars = int(args.get("max_chars", 4000))
            return fetch_page(url=url, max_chars=max_chars)

        elif name == "read_file":
            path = args.get("path", "")
            return read_file(path=path)

        elif name == "save_note":
            title = args.get("title", "")
            content = args.get("content", "")
            source = args.get("source", "")
            return save_note(title=title, content=content, source=source, memory=memory)

        elif name == "finish":
            return finish()

        else:
            return (
                f"Error: Unknown tool '{name}'. "
                f"Available tools are: {[t['name'] for t in TOOL_DEFINITIONS]}."
            )

    except Exception as e:
        return f"Tool Execution Error: Exception while running tool '{name}': {str(e)}"
