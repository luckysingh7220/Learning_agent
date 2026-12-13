"""LLM factory and a robust "ask for JSON" helper.

`structured_call` tries, in order:
  1. LangChain's native structured output (tool / JSON mode),
  2. plain completion + JSON extraction + Pydantic validation (one repair retry),
  3. a deterministic fallback function supplied by the caller.
So the workflow never crashes because one model reply was malformed, and the
whole app still runs in `offline` mode without any API key.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Callable, Optional, Type, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def get_llm(settings: Optional[Settings] = None) -> Optional[BaseChatModel]:
    """Return a chat model for the configured provider, or None for offline mode."""
    s = settings or get_settings()
    provider, model = s.llm_provider, s.default_model()
    try:
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(model=model, temperature=s.temperature, max_retries=3)
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model, temperature=s.temperature, max_retries=3)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model, temperature=s.temperature, max_retries=3)
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(model=model, temperature=s.temperature)
    except Exception as exc:  # missing package or API key
        log.warning("Could not create %s LLM (%s); falling back to offline mode.", provider, exc)
        return None
    return None


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in model output")
    return json.loads(candidate[start : end + 1])


def structured_call(
    llm: Optional[BaseChatModel],
    system: str,
    user: str,
    schema: Type[T],
    fallback: Callable[[], T],
    use_native: bool = True,
) -> tuple[T, str]:
    """Ask the LLM for `schema`. Returns (result, how) where how is native|json|fallback."""
    if llm is None:
        return fallback(), "fallback"

    messages = [SystemMessage(content=system), HumanMessage(content=user)]

    if use_native:
        try:
            result = llm.with_structured_output(schema).invoke(messages)
            if isinstance(result, schema):
                return result, "native"
            if isinstance(result, dict):
                return schema.model_validate(result), "native"
        except Exception as exc:
            log.info("Native structured output failed for %s: %s", schema.__name__, exc)

    json_instruction = (
        "\n\nReturn ONLY a JSON object (no prose) that validates against this JSON schema:\n"
        + json.dumps(schema.model_json_schema())
    )
    messages = [SystemMessage(content=system + json_instruction), HumanMessage(content=user)]
    for attempt in range(2):
        try:
            reply = llm.invoke(messages)
            return schema.model_validate(extract_json(str(reply.content))), "json"
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            log.info("JSON attempt %d for %s failed: %s", attempt + 1, schema.__name__, exc)
            messages.append(HumanMessage(content=f"Your last reply was invalid ({exc}). Return valid JSON only."))
        except Exception as exc:  # network / rate limit / auth
            log.warning("LLM call failed for %s: %s", schema.__name__, exc)
            break
    return fallback(), "fallback"
