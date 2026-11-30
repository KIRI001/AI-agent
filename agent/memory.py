"""Memory and execution tracing modules for the Autonomous Research Agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Optional Chroma vector store import
try:
    import chromadb
except ImportError:
    chromadb = None


@dataclass
class Note:
    """Represents a discrete research note extracted by the agent."""

    title: str
    content: str
    source: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert note to dictionary representation."""
        return asdict(self)


class Memory:
    """Stores structured research notes collected across agent steps,

    with optional Chroma vector store for semantic note retrieval.
    """

    def __init__(
        self,
        use_chroma: bool = False,
        chroma_persist_dir: Optional[Path] = None,
    ) -> None:
        """Initialize memory with optional Chroma vector store.

        Args:
            use_chroma: Whether to index notes in Chroma and retrieve semantically.
            chroma_persist_dir: Optional directory to persist Chroma database.
        """
        self.notes: List[Note] = []
        self.use_chroma = bool(use_chroma and chromadb is not None)
        self.chroma_persist_dir = chroma_persist_dir
        self.collection = None
        self._client = None

        if self.use_chroma:
            try:
                if self.chroma_persist_dir:
                    self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
                    self._client = chromadb.PersistentClient(path=str(self.chroma_persist_dir))
                else:
                    self._client = chromadb.Client()

                self.collection = self._client.get_or_create_collection(
                    name="agent_notes",
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                # If Chroma initialization fails, gracefully fall back to list memory
                self.use_chroma = False
                self.collection = None

    def add_note(self, title: str, content: str, source: str) -> Note:
        """Add a new research note to memory and optionally index in Chroma."""
        note = Note(title=title.strip(), content=content.strip(), source=source.strip())
        self.notes.append(note)

        if self.use_chroma and self.collection is not None:
            try:
                note_id = f"note_{len(self.notes)}_{abs(hash(note.title))}"
                doc_text = f"Title: {note.title}\nSource: {note.source}\nContent: {note.content}"
                self.collection.add(
                    ids=[note_id],
                    documents=[doc_text],
                    metadatas=[
                        {
                            "title": note.title,
                            "source": note.source,
                            "timestamp": note.timestamp,
                        }
                    ],
                )
            except Exception:
                pass

        return note

    def get_notes(self) -> List[Note]:
        """Retrieve all saved notes."""
        return list(self.notes)

    def retrieve_relevant_notes(self, query: str, k: int = 3) -> List[Note]:
        """Retrieve the top-k most semantically relevant notes for a given query."""
        if not self.notes:
            return []

        if self.use_chroma and self.collection is not None:
            try:
                n_results = min(k, len(self.notes))
                res = self.collection.query(
                    query_texts=[query],
                    n_results=n_results,
                )
                retrieved: List[Note] = []
                if res and res.get("metadatas") and res["metadatas"]:
                    for meta in res["metadatas"][0]:
                        title = meta.get("title")
                        for n in self.notes:
                            if n.title == title and n not in retrieved:
                                retrieved.append(n)
                                break
                if retrieved:
                    return retrieved
            except Exception:
                pass

        # Fallback: return the most recent k notes
        return self.notes[-k:]

    def format_notes_summary(self, query: Optional[str] = None, k: int = 3) -> str:
        """Format notes into a concise overview suitable for reasoning prompts.

        If Chroma vector store is active and a query is provided, semantically retrieves
        the top-k relevant notes rather than sending all notes in the prompt.
        """
        if not self.notes:
            return "No notes saved yet."

        # If Chroma is active and query provided, perform semantic retrieval
        if self.use_chroma and query and len(self.notes) > 1:
            relevant = self.retrieve_relevant_notes(query, k=k)
            if relevant:
                summaries = []
                for i, note in enumerate(relevant, start=1):
                    snippet = note.content[:160].replace("\n", " ")
                    if len(note.content) > 160:
                        snippet += "..."
                    summaries.append(
                        f"[{i}] Title: {note.title}\n    Source: {note.source}\n    Excerpt: {snippet}"
                    )
                header = f"[Chroma Vector Store: Retrieved {len(relevant)} most relevant notes out of {len(self.notes)} total]:\n"
                return header + "\n\n".join(summaries)

        # Standard overview of all notes
        summaries = []
        for i, note in enumerate(self.notes, start=1):
            snippet = note.content[:150].replace("\n", " ")
            if len(note.content) > 150:
                snippet += "..."
            summaries.append(
                f"[{i}] Title: {note.title}\n    Source: {note.source}\n    Excerpt: {snippet}"
            )
        return "\n\n".join(summaries)

    def format_full_notes(self) -> str:
        """Format all notes in full detail for the report writer."""
        if not self.notes:
            return "No research notes were captured."

        formatted = []
        for i, note in enumerate(self.notes, start=1):
            formatted.append(
                f"### Note {i}: {note.title}\n"
                f"- **Source URL / Citation**: {note.source}\n"
                f"- **Captured At**: {note.timestamp}\n\n"
                f"{note.content}\n"
            )
        return "\n\n---\n\n".join(formatted)


class TraceLogger:
    """Logs all execution events, thoughts, actions, and observations to trace.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.run_dir / "trace.jsonl"
        self._action_history: List[tuple[str, str]] = []

    def log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Append an arbitrary event entry to the JSONL trace log."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            **data,
        }
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_step(
        self,
        step: int,
        thought: str,
        tool: str,
        args: Dict[str, Any],
        observation: str,
    ) -> None:
        """Log a complete agent execution step."""
        action_sig = (tool, json.dumps(args, sort_keys=True))
        self._action_history.append(action_sig)

        self.log_event(
            "agent_step",
            {
                "step": step,
                "thought": thought,
                "tool": tool,
                "args": args,
                "observation": observation,
            },
        )

    def is_duplicate_action(self, tool: str, args: Dict[str, Any]) -> bool:
        """Guardrail: Detect if an identical tool action was executed consecutively.

        Note: 'finish' is excluded from duplicate suppression to allow re-submission after reflection feedback.
        """
        if tool == "finish":
            return False

        action_sig = (tool, json.dumps(args, sort_keys=True))
        return action_sig in self._action_history[-2:]
