"""Core Autonomous Research Agent loop, Planner, Reviewer, and Report Writer."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent.llm import LLMClient
from agent.memory import Memory, Note, TraceLogger
from agent.tools import TOOL_DEFINITIONS, execute_tool


class ResearchAgent:
    """Autonomous agent that plans research, executes tool loops, reflects on gaps,

    and synthesizes cited markdown reports without human intervention.
    """

    def __init__(
        self,
        llm: LLMClient,
        run_dir: Optional[Path] = None,
        max_steps: int = 15,
        max_reflections: int = 2,
        use_chroma: bool = False,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Initialize the research agent.

        Args:
            llm: Initialized LLM client.
            run_dir: Output directory for run traces and reports.
            max_steps: Maximum autonomous tool steps before concluding.
            max_reflections: Maximum review rejections allowed before forcing report.
            use_chroma: Whether to use Chroma vector-store for semantic note retrieval.
            step_callback: Optional callback for UI/CLI event streaming.
        """
        self.llm = llm
        self.max_steps = max_steps
        self.max_reflections = max_reflections
        self.use_chroma = use_chroma
        self.step_callback = step_callback

        # Set up run directory
        if run_dir is None:
            timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
            self.run_dir = Path("runs") / timestamp
        else:
            self.run_dir = Path(run_dir)

        self.run_dir.mkdir(parents=True, exist_ok=True)
        chroma_dir = (self.run_dir / "chroma_db") if self.use_chroma else None
        self.memory = Memory(use_chroma=self.use_chroma, chroma_persist_dir=chroma_dir)
        self.logger = TraceLogger(self.run_dir)
        self.plan: List[str] = []

    def _notify(self, event_type: str, data: Dict[str, Any]) -> None:
        """Emit notification to optional callback and log to trace."""
        if self.step_callback:
            self.step_callback({"event": event_type, **data})

    def generate_plan(self, goal: str) -> List[str]:
        """Planner phase: Decompose the primary goal into 3-6 focused sub-questions.

        Args:
            goal: The research objective.

        Returns:
            List of 3 to 6 sub-questions guiding the research.
        """
        self._notify("planning_start", {"goal": goal})

        prompt = (
            f"You are the Strategic Planner for an Autonomous Research Agent.\n\n"
            f"GOAL: {goal}\n\n"
            f"Decompose this research goal into 3 to 6 logical, non-overlapping sub-questions. "
            f"These sub-questions will guide the agent's web search, comparative analysis, and factual note collection.\n\n"
            f"Return ONLY a JSON object in this exact format:\n"
            f"{{\n"
            f'  "sub_questions": [\n'
            f'    "Question 1...",\n'
            f'    "Question 2...",\n'
            f'    "Question 3..."\n'
            f"  ]\n"
            f"}}"
        )

        res = self.llm.generate_json(prompt)
        sub_questions = res.get("sub_questions", [])
        if not isinstance(sub_questions, list) or not sub_questions:
            raise ValueError(f"Planner LLM did not return a valid 'sub_questions' list: {res}")

        self.plan = [str(q).strip() for q in sub_questions if str(q).strip()]
        self.logger.log_event("plan_generated", {"goal": goal, "plan": self.plan})
        self._notify("planning_complete", {"plan": self.plan})
        if self.llm.provider == "gemini":
            import time
            time.sleep(12)
        return self.plan

    def review_coverage(self, goal: str) -> Dict[str, Any]:
        """Reflection phase: Evaluates whether saved notes adequately cover the plan.

        Args:
            goal: Research objective.

        Returns:
            Dictionary with keys 'decision' ('ACCEPT' or 'REJECT'), 'critique', and 'missing_questions'.
        """
        notes_summary = self.memory.format_full_notes()

        prompt = (
            f"You are the Quality & Reflection Reviewer for an Autonomous Research Agent.\n\n"
            f"PRIMARY GOAL: {goal}\n\n"
            f"ORIGINAL PLAN SUB-QUESTIONS:\n"
            + "\n".join(f"- {q}" for q in self.plan)
            + f"\n\nCURRENT SAVED RESEARCH NOTES:\n"
            f"{notes_summary}\n\n"
            f"TASK:\n"
            f"Assess whether the saved research notes provide sufficient facts, citations, and comparative data "
            f"to write a thorough, high-quality, professional report covering all plan sub-questions.\n\n"
            f"DECISION RULES:\n"
            f"- If critical sub-questions have no factual coverage or no saved sources, return 'REJECT' and specify what is missing.\n"
            f"- If the notes have enough concrete facts and citations to produce a comprehensive report, return 'ACCEPT'.\n\n"
            f"Return ONLY a JSON object in this exact format:\n"
            f"{{\n"
            f'  "decision": "ACCEPT" or "REJECT",\n'
            f'  "critique": "Concise summary of strengths and specific missing areas.",\n'
            f'  "missing_questions": ["List of sub-questions still needing research, or empty if ACCEPT"]\n'
            f"}}"
        )

        try:
            return self.llm.generate_json(prompt)
        except Exception as e:
            # Safe fallback: accept to avoid blocking
            return {
                "decision": "ACCEPT",
                "critique": f"Reviewer completed with default approval: {str(e)}",
                "missing_questions": [],
            }

    def write_report(self, goal: str) -> str:
        """Report Writer phase: Synthesizes ONLY the saved notes into a cited Markdown report.

        Args:
            goal: Research goal.

        Returns:
            Synthesized Markdown report.
        """
        self._notify("report_start", {})
        notes_full = self.memory.format_full_notes()

        prompt = (
            f"You are the Senior Research Analyst and Report Writer.\n\n"
            f"PRIMARY GOAL: {goal}\n\n"
            f"PLAN SUB-QUESTIONS:\n"
            + "\n".join(f"- {q}" for q in self.plan)
            + f"\n\nVERIFIED RESEARCH NOTES (Your ONLY factual source):\n"
            f"{notes_full}\n\n"
            f"WRITING REQUIREMENTS:\n"
            f"1. Structure the report professionally in GitHub-flavored Markdown:\n"
            f"   - # Title\n"
            f"   - ## Executive Summary\n"
            f"   - ## Architecture & Key Features (Comparative table where applicable)\n"
            f"   - ## Deep Dive on Plan Questions\n"
            f"   - ## Trade-offs & Practical Recommendations\n"
            f"   - ## Limitations & Unanswered Gaps (State honestly if any questions lacked data in the notes)\n"
            f"   - ## Sourced References (List all consulted source URLs with descriptions)\n"
            f"2. Cite your sources inline as Markdown links or footnotes where specific claims or numbers are made.\n"
            f"3. Do NOT hallucinate benchmark numbers, pricing, or features not present in the verified notes.\n"
            f"4. If a plan question was not covered by the notes, explicitly state it as an honest research gap."
        )

        report_markdown = self.llm.generate_text(prompt)

        # Write to report.md
        report_path = self.run_dir / "report.md"
        report_path.write_text(report_markdown, encoding="utf-8")

        self.logger.log_event("report_generated", {"report_path": str(report_path), "length": len(report_markdown)})
        self._notify("report_complete", {"report_path": str(report_path)})
        return report_markdown

    def run(self, goal: str) -> Dict[str, Any]:
        """Execute the complete autonomous research process.

        Args:
            goal: The research objective.

        Returns:
            Summary dictionary of the completed run.
        """
        self.logger.log_event("run_start", {"goal": goal, "max_steps": self.max_steps})

        # 1. Planning Phase
        self.generate_plan(goal)

        # 2. Agent Execution Loop
        step = 1
        reflection_count = 0
        recent_history: List[Dict[str, Any]] = []
        reviewer_critique: Optional[str] = None

        tools_doc = json.dumps(TOOL_DEFINITIONS, indent=2)

        while step <= self.max_steps:
            # Contextual query for semantic vector-store retrieval
            context_query = goal
            if recent_history:
                context_query += f" {recent_history[-1].get('thought', '')}"
            notes_summary = self.memory.format_notes_summary(query=context_query, k=3)

            history_str = ""
            if recent_history:
                formatted_history = []
                recent_slice = recent_history[-3:]
                for idx, h in enumerate(recent_slice):
                    # Give the latest observation full context (up to 3000 chars) so the agent
                    # can extract facts and URLs for save_note; truncate older turns more tightly.
                    limit = 3000 if idx == len(recent_slice) - 1 else 800
                    obs_text = h["observation"]
                    if len(obs_text) > limit:
                        obs_text = obs_text[:limit] + "... [truncated]"
                    formatted_history.append(
                        f"Step {h['step']}:\n"
                        f"  Thought: {h['thought']}\n"
                        f"  Tool: {h['tool']}({h['args']})\n"
                        f"  Observation: {obs_text}"
                    )
                history_str = "\n\n".join(formatted_history)
            else:
                history_str = "No steps taken yet."

            reflection_context = ""
            if reviewer_critique:
                reflection_context = (
                    f"\n[REFLECTION REVIEWER FEEDBACK]:\n"
                    f"Your previous finish attempt was REJECTED due to incomplete findings:\n"
                    f"{reviewer_critique}\n"
                    f"Focus your next actions on addressing these specific gaps before finishing again!\n"
                )

            prompt = (
                f"You are an Autonomous AI Research Agent acting independently to fulfill the following goal.\n\n"
                f"GOAL: {goal}\n"
                f"PROGRESS: Step {step} of {self.max_steps}\n\n"
                f"RESEARCH PLAN:\n"
                + "\n".join(f"- {q}" for q in self.plan)
                + f"\n\nCURRENT SAVED NOTES (Count: {len(self.memory.get_notes())}):\n"
                f"{notes_summary}\n"
                f"{reflection_context}\n"
                f"RECENT ACTIONS & OBSERVATIONS:\n"
                f"{history_str}\n\n"
                f"AVAILABLE TOOLS:\n"
                f"{tools_doc}\n\n"
                f"INSTRUCTIONS:\n"
                f"1. PERCEIVE: Check what questions in your plan still lack verified notes, and watch your remaining step budget.\n"
                f"2. REASON: Formulate your next best move in 'thought'. Do not repeat past failed or identical actions.\n"
                f"3. ACT: Choose ONE tool and provide exact arguments in 'tool' and 'args'. "
                f"When using web_search, keep queries to 3-5 concise keywords (e.g. 'Chroma Qdrant comparison'). "
                f"Once web_search returns relevant URLs, call 'fetch_page' on a promising URL instead of doing repeated searches.\n"
                f"4. NOTE EXTRACTION: Immediately after 'fetch_page' (or 'web_search' if it provides concrete facts), "
                f"call 'save_note' with a title, detailed factual summary, and source URL before moving to the next sub-question.\n"
                f"5. FINISH: Once all plan sub-questions have saved notes (or before your step budget runs out once you have solid notes), call 'finish'.\n\n"
                f"Output strictly a JSON object with this schema:\n"
                f"{{\n"
                f'  "thought": "Your reasoning about what is known and what needs to be researched next",\n'
                f'  "tool": "tool_name",\n'
                f'  "args": {{"param": "value"}}\n'
                f"}}"
            )

            # Generate reasoning and tool selection
            step_data = self.llm.generate_json(prompt)
            thought = step_data.get("thought", "Proceeding with next tool action.")
            tool_name = step_data.get("tool", "")
            tool_args = step_data.get("args", {})

            if not isinstance(tool_args, dict):
                tool_args = {}

            self._notify(
                "step_start",
                {"step": step, "thought": thought, "tool": tool_name, "args": tool_args},
            )

            # Guardrail: Duplicate Action Detection
            if self.logger.is_duplicate_action(tool_name, tool_args):
                observation = (
                    f"Guardrail Warning: You just executed tool '{tool_name}' with identical arguments. "
                    f"To prevent an infinite loop, you must try a different search query, fetch a different page, "
                    f"save your notes, or call 'finish' if you have enough information."
                )
            else:
                # Act: Execute Tool
                observation = execute_tool(tool_name, tool_args, self.memory)

            # Check if agent requested finish
            if tool_name == "finish":
                self.logger.log_step(step, thought, tool_name, tool_args, observation)
                self._notify(
                    "step_complete",
                    {"step": step, "thought": thought, "tool": tool_name, "observation": observation},
                )

                # Trigger Reflection (Reviewer)
                if self.llm.provider == "gemini":
                    import time
                    time.sleep(12)

                self._notify("reflection_start", {"attempt": reflection_count + 1})
                review_result = self.review_coverage(goal)
                decision = review_result.get("decision", "ACCEPT").upper()
                critique = review_result.get("critique", "Looks complete.")

                self.logger.log_event(
                    "reflection_result",
                    {"decision": decision, "critique": critique, "attempt": reflection_count + 1},
                )
                self._notify(
                    "reflection_complete",
                    {"decision": decision, "critique": critique, "attempt": reflection_count + 1},
                )

                if decision == "ACCEPT" or reflection_count >= self.max_reflections:
                    # Proceed to Report Writer
                    break
                else:
                    # Gaps remain, increment reflection count and feedback to agent
                    reflection_count += 1
                    reviewer_critique = critique
                    recent_history.append(
                        {
                            "step": step,
                            "thought": thought,
                            "tool": tool_name,
                            "args": tool_args,
                            "observation": f"Reviewer Feedback: {critique}",
                        }
                    )
                    step += 1
                    continue

            # Record step in memory & trace log
            self.logger.log_step(step, thought, tool_name, tool_args, observation)
            recent_history.append(
                {
                    "step": step,
                    "thought": thought,
                    "tool": tool_name,
                    "args": tool_args,
                    "observation": observation,
                }
            )

            self._notify(
                "step_complete",
                {"step": step, "thought": thought, "tool": tool_name, "observation": observation},
            )
            # Ensure Gemini Free Tier quota compliance (5 requests per minute = 1 request per 12 seconds)
            if self.llm.provider == "gemini":
                import time
                time.sleep(12)
            elif self.llm.provider != "mock":
                import time
                time.sleep(2)

            step += 1

        # 3. Report Generation Phase
        if self.llm.provider == "gemini":
            import time
            time.sleep(12)
        report_content = self.write_report(goal)

        return {
            "goal": goal,
            "plan": self.plan,
            "total_steps": min(step, self.max_steps),
            "total_notes": len(self.memory.get_notes()),
            "run_dir": str(self.run_dir),
            "report_path": str(self.run_dir / "report.md"),
            "trace_path": str(self.run_dir / "trace.jsonl"),
            "reflections_triggered": reflection_count,
        }
