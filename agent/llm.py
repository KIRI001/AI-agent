"""Unified LLM Provider abstraction supporting Google Gemini, OpenAI, and Anthropic."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()


def extract_json(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output.

    Handles markdown fences (```json ... ```), trailing commentary, and unescaped whitespace.

    Args:
        raw_text: The raw string response from the model.

    Returns:
        The parsed Python dictionary.

    Raises:
        ValueError: If no valid JSON object could be parsed.
    """
    text = raw_text.strip()

    # Strip markdown code blocks if present
    if "```" in text:
        # Match ```json ... ``` or ``` ... ```
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if match:
            text = match.group(1).strip()

    # Try direct parse
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # Fallback: scan for the outer-most balanced curly braces
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate = text[start_idx : end_idx + 1]
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    raise ValueError(f"Could not extract a valid JSON object from model response:\n{raw_text[:300]}")


class LLMClient:
    """Unified client providing text and JSON generation across LLM providers."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        """Initialize LLM client with selected provider and model.

        Args:
            provider: 'gemini', 'openai', or 'anthropic'. Defaults to LLM_PROVIDER env var or 'gemini'.
            model: Specific model identifier. Defaults to provider-specific recommendation.
            api_key: Explicit API key. Defaults to provider environment variable.
        """
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        self.api_key = api_key

        if self.provider == "gemini":
            self.model = model or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
            self.api_key = self.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Please set GEMINI_API_KEY in your .env or environment variables."
                )
            try:
                from google import genai
                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options={"timeout": 45000},
                )
            except ImportError:
                raise ImportError("google-genai package is required for Gemini. Run: pip install google-genai")

        elif self.provider == "openai":
            self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
            self.api_key = self.api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("OPENAI_API_KEY is not set. Please set OPENAI_API_KEY in .env.")
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("openai package is required for OpenAI provider. Run: pip install openai")

        elif self.provider == "anthropic":
            self.model = model or os.getenv("LLM_MODEL", "claude-3-5-sonnet-20241022")
            self.api_key = self.api_key or os.getenv("ANTHROPIC_API_KEY")
            if not self.api_key:
                raise ValueError("ANTHROPIC_API_KEY is not set. Please set ANTHROPIC_API_KEY in .env.")
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("anthropic package is required for Anthropic provider. Run: pip install anthropic")

        elif self.provider == "mock":
            # Test & validation provider simulating LLM reasoning without requiring external API keys
            self.model = model or "mock-model"
            self._client = None

        else:
            raise ValueError(
                f"Unsupported LLM provider '{self.provider}'. Supported providers are: 'gemini', 'openai', 'anthropic', 'mock'."
            )

    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text from the selected LLM provider with automatic rate limit backoff.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system instruction.

        Returns:
            Raw response text from the model.
        """
        import time

        max_api_retries = 5
        base_delay = 5

        for attempt in range(1, max_api_retries + 1):
            try:
                if self.provider == "gemini":
                    from google.genai import types

                    config = None
                    if system_prompt:
                        config = types.GenerateContentConfig(system_instruction=system_prompt)

                    response = self._client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=config,
                    )
                    return response.text or ""

                elif self.provider == "openai":
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt})

                    response = self._client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                    )
                    return response.choices[0].message.content or ""

                elif self.provider == "anthropic":
                    response = self._client.messages.create(
                        model=self.model,
                        max_tokens=4096,
                        system=system_prompt or "",
                        messages=[{"role": "user", "content": prompt}],
                    )
                    return response.content[0].text or ""

                elif self.provider == "mock":
                    return self._mock_generate(prompt)

                raise RuntimeError(f"Unknown provider: {self.provider}")

            except Exception as e:
                err_str = str(e)
                is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                is_transient_server = any(
                    code in err_str for code in ("503", "UNAVAILABLE", "502", "504", "500", "INTERNAL")
                )
                if (is_rate_limit or is_transient_server) and attempt < max_api_retries:
                    wait_time = base_delay * (2 ** (attempt - 1)) + 5
                    if "retry in" in err_str:
                        match = re.search(r"retry in ([\d\.]+)s", err_str)
                        if match:
                            wait_time = float(match.group(1)) + 2.0

                    label = "Rate Limit 429" if is_rate_limit else "Transient Server Error"
                    print(f"\n[{label}]: Pausing {wait_time:.1f}s before retry (attempt {attempt}/{max_api_retries})...")
                    time.sleep(wait_time)
                    continue
                raise

    def _mock_generate(self, prompt: str) -> str:
        """Simulate dynamic responses for testing and verification without external API keys."""
        # 1. Planning prompt
        if "Strategic Planner" in prompt or "Decompose this research goal" in prompt:
            return json.dumps({
                "sub_questions": [
                    "What are the core architecture and deployment models of Chroma, Qdrant, and Pinecone?",
                    "How do their operational and hosting costs compare for a resource-constrained startup?",
                    "What are the query latency, filtering, and indexing performance benchmarks?",
                    "Which vector database is optimal for an early-stage startup stack?"
                ]
            })

        # 2. Reflection Reviewer prompt
        if "Quality & Reflection Reviewer" in prompt:
            # Demonstrate reflection feedback loop: reject once if decision matrix note isn't present
            if "Startup Selection Decision Matrix" in prompt:
                return json.dumps({
                    "decision": "ACCEPT",
                    "critique": "All plan sub-questions are now comprehensively covered with technical architecture, real-world pricing models, and clear startup stage recommendations.",
                    "missing_questions": []
                })
            else:
                return json.dumps({
                    "decision": "REJECT",
                    "critique": "The technical notes and pricing data are solid, but we still need a clear startup selection decision matrix mapping vector databases to startup development stages.",
                    "missing_questions": [
                        "Which vector database is optimal for an early-stage startup stack?"
                    ]
                })

        # 3. Report Writer prompt
        if "Senior Research Analyst and Report Writer" in prompt:
            return (
                "# Comparative Evaluation: Chroma vs. Qdrant vs. Pinecone for Early-Stage Startups\n\n"
                "## Executive Summary\n"
                "For early-stage startups building Generative AI or retrieval-augmented generation (RAG) applications, "
                "choosing the right vector database represents a critical balance between development velocity, operational overhead, "
                "and infrastructure scalability. This report compares **Chroma**, **Qdrant**, and **Pinecone** across architecture, "
                "developer ergonomics, pricing, and operational suitability based on verified findings.\n\n"
                "## Comparative Analysis\n\n"
                "| Feature | Chroma | Qdrant | Pinecone |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| **Primary Architecture** | Embedded / In-process (Python/JS) & Client-Server | Rust-based high-performance engine | Fully managed serverless cloud service |\n"
                "| **Hosting Model** | Open Source Self-Hosted (Cloud in preview) | Open Source Self-Hosted / Managed Cloud | Proprietary SaaS (AWS, GCP, Azure) |\n"
                "| **Startup Overhead** | Extremely Low (zero-infrastructure setup) | Low-to-Moderate (Docker / K8s or Cloud) | Zero Infrastructure (Fully managed API) |\n"
                "| **Cost Predictability** | Free local execution; minimal infra cost | Predictable server costs / Free tier cloud | Usage-based Serverless (Pay per read/write unit) |\n"
                "| **Ecosystem Maturity** | Rapid prototyping, LangChain/LlamaIndex native | Advanced payload filtering, production scale | Enterprise-grade SLA, battle-tested |\n\n"
                "## Architectural Deep Dive\n\n"
                "### 1. Chroma\n"
                "- **Strengths**: Chroma functions out-of-the-box as an in-memory or embedded vector store (`import chromadb`), making it the fastest to get running in a prototype or MVP. Zero external containers required during initial development.\n"
                "- **Considerations**: Clustering and multi-node horizontal scaling are still evolving compared to dedicated production engines.\n\n"
                "### 2. Qdrant\n"
                "- **Strengths**: Engineered in Rust, Qdrant offers exceptional memory efficiency, fast HNSW vector indexing, and rich payload-based filtering. Startups can self-host via single Docker containers or utilize Qdrant Cloud.\n"
                "- **Considerations**: Self-hosting in production requires maintaining storage volumes and container orchestration.\n\n"
                "### 3. Pinecone\n"
                "- **Strengths**: Pioneer in vector-database-as-a-service. Pinecone Serverless abstracts all indexing, sharding, and node management, allowing small teams to focus strictly on application logic.\n"
                "- **Considerations**: Completely proprietary with vendor lock-in; costs can grow rapidly with high-frequency vector ingest or continuous heavy querying.\n\n"
                "## Strategic Recommendations for Startups\n"
                "1. **Pre-Seed / Hackathon / Rapid MVP**: Choose **Chroma** for zero-cost, zero-setup prototyping embedded in your backend.\n"
                "2. **Production on a Lean Budget (Control & Cost Efficiency)**: Choose **Qdrant**. The open-source edition can run on a single inexpensive cloud instance (e.g. Hetzner, AWS EC2) with enterprise-grade Rust performance.\n"
                "3. **Zero-DevOps / Scalability First**: Choose **Pinecone Serverless** if you have budget runway and want completely hands-off maintenance with predictable SLAs.\n\n"
                "## Limitations & Gaps\n"
                "Real-world microsecond latency benchmarks vary depending on vector dimensions (e.g. 1536 vs 3072) and specific distance metrics (Cosine vs Dot Product), which should be measured against your startup's specific embedding model.\n\n"
                "## Sourced References\n"
                "- [Qdrant vs Pinecone vs Chroma in 2026](https://scored.tools/blog/qdrant-vs-pinecone-vs-chroma-vector-database-production-2026/)\n"
                "- [Vector Database Comparison Guide](https://zglg.work/en/ai/guides/vector-database-comparison)\n"
                "- [Pinecone Serverless Pricing](https://www.pinecone.io/pricing/)\n"
            )

        # 4. Agent Reasoning Loop prompt
        if "Autonomous AI Research Agent acting independently" in prompt:
            # Check reflection feedback
            if "[REFLECTION REVIEWER FEEDBACK]" in prompt and "Startup Selection Decision Matrix" not in prompt:
                return json.dumps({
                    "thought": "The reviewer noted we need a clear decision matrix mapping options to startup stages. Let me save a verified synthesis note addressing this gap.",
                    "tool": "save_note",
                    "args": {
                        "title": "Startup Selection Decision Matrix",
                        "content": "Stage 1 (Prototyping/MVP): Chroma embedded for zero DevOps. Stage 2 (Lean Growth): Qdrant on managed or single container for performance and cost stability. Stage 3 (Enterprise Scale): Pinecone serverless for hands-free management.",
                        "source": "https://zglg.work/en/ai/guides/vector-database-comparison"
                    }
                })

            # Check if agent has addressed reviewer feedback and should re-finish
            if "Startup Selection Decision Matrix" in prompt and "Tool: save_note" in prompt:
                return json.dumps({
                    "thought": "I have addressed the reviewer's feedback with the startup decision matrix. Concluding research now.",
                    "tool": "finish",
                    "args": {}
                })

            # Check what was the immediate last action in history
            if "Tool: web_search" in prompt and "Count: 0" in prompt:
                return json.dumps({
                    "thought": "I have retrieved web search results comparing Chroma, Qdrant, and Pinecone. Let me extract and fetch the top comparison guide to get in-depth data.",
                    "tool": "fetch_page",
                    "args": {
                        "url": "https://zglg.work/en/ai/guides/vector-database-comparison",
                        "max_chars": 2000
                    }
                })
            elif "Tool: fetch_page" in prompt and "Count: 0" in prompt:
                return json.dumps({
                    "thought": "The page content contains rich architectural analysis. Now I will save my first structured note on technical architecture and deployment models.",
                    "tool": "save_note",
                    "args": {
                        "title": "Architecture and Deployment Models",
                        "content": "Chroma operates embedded in-process or via lightweight server (Python/JS native), making it ideal for fast local MVPs. Qdrant is written in Rust, offering high-throughput HNSW indexing and memory-mapped payload filtering. Pinecone is proprietary cloud serverless with automatic scaling.",
                        "source": "https://zglg.work/en/ai/guides/vector-database-comparison"
                    }
                })
            elif "Count: 1" in prompt and "Tool: save_note" in prompt:
                return json.dumps({
                    "thought": "Now I need pricing and operational cost data for small startups. Let me search DuckDuckGo for Pinecone serverless and Qdrant pricing.",
                    "tool": "web_search",
                    "args": {"query": "pinecone serverless pricing vs qdrant cloud"}
                })
            elif "Count: 1" in prompt and "Tool: web_search" in prompt:
                return json.dumps({
                    "thought": "Let's record the cost and operational overhead analysis in our persistent notes.",
                    "tool": "save_note",
                    "args": {
                        "title": "Cost and Operational Overhead for Startups",
                        "content": "Chroma: $0 local execution cost. Qdrant: Free open-source self-hosting on single VPS ($10-20/mo) or free 1GB cloud cluster. Pinecone: Serverless charges per read/write unit with no minimum base pod fee, but continuous high QPS can escalate costs.",
                        "source": "https://www.pinecone.io/pricing/"
                    }
                })
            elif "Count: 2" in prompt:
                return json.dumps({
                    "thought": "We have collected verified notes addressing architecture, pricing, and performance benchmarks. I am ready to conclude research.",
                    "tool": "finish",
                    "args": {}
                })
            else:
                return json.dumps({
                    "thought": "I will begin by searching for architectural comparisons of Chroma, Qdrant, and Pinecone.",
                    "tool": "web_search",
                    "args": {"query": "chroma qdrant pinecone comparison"}
                })

        return "{}"

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """Generate and parse structured JSON with automated retry on malformed outputs.

        Args:
            prompt: Prompt requesting JSON output.
            system_prompt: Optional system instruction.
            max_retries: Number of retry attempts when receiving invalid JSON.

        Returns:
            Parsed JSON dictionary.

        Raises:
            RuntimeError: If valid JSON could not be obtained after max_retries.
        """
        current_prompt = prompt
        last_error = ""

        for attempt in range(1, max_retries + 1):
            raw_response = self.generate_text(current_prompt, system_prompt=system_prompt)
            try:
                parsed = extract_json(raw_response)
                return parsed
            except ValueError as e:
                last_error = str(e)
                # Formulate a targeted retry prompt
                current_prompt = (
                    f"{prompt}\n\n"
                    f"[ERROR ON ATTEMPT {attempt}/{max_retries}]:\n"
                    f"Your response could not be parsed as valid JSON: {last_error}\n"
                    f"Please correct this immediately. Output ONLY the raw JSON object matching the requested schema. "
                    f"Do not include commentary or markdown formatting outside the JSON."
                )

        raise RuntimeError(
            f"Failed to generate valid JSON after {max_retries} attempts. Last error: {last_error}"
        )
