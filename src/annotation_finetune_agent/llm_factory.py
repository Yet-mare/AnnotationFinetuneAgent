"""LLM factory + robust multimodal chat helper.

Two providers:
  * ``build_gpt54()`` — GPT-5.4 through the Azure OpenAI *v1* endpoint, used by
    every sub-business agent (4 model React agents, 12 category agents, OCR).
  * ``build_gemini()`` — Gemini, used by the Manager agents' final decisions and
    the DoubleConfirmAgent.

``multimodal_chat`` wraps a single vision+text turn with a hard timeout and
retries so a slow/failing call never blocks the pipeline.
"""
from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import List, Optional, Sequence

from llama_index.core.llms import ChatMessage, ImageBlock, LLM, TextBlock

from . import config
from .logging_utils import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def build_gpt54() -> LLM:
    """GPT-5.4 via the Azure OpenAI v1 compatibility endpoint.

    ``gpt-5.4-pro`` is a reasoning model served through the OpenAI *Responses*
    API, so we use ``OpenAIResponses``. Because the model name is not in the
    library's built-in reasoning-model list, the default ``top_p`` (and the
    penalty params) would still be sent and rejected with a 400; the subclass
    below strips them. Reasoning models only accept ``temperature=1``.
    """
    from llama_index.llms.openai import OpenAIResponses

    class _GPT5Responses(OpenAIResponses):
        def _get_model_kwargs(self, **kwargs):  # type: ignore[override]
            model_kwargs = super()._get_model_kwargs(**kwargs)
            for param in ("top_p", "presence_penalty", "frequency_penalty"):
                model_kwargs.pop(param, None)
            return model_kwargs

    s = config.GPT54
    api_base = s.endpoint.rstrip("/")
    return _GPT5Responses(
        model=s.model_name,
        api_key=s.api_key,
        api_base=api_base,
        temperature=1.0,
        max_retries=config.RUNTIME.max_retries,
        timeout=config.RUNTIME.request_timeout,
        is_chat_model=True,
        is_function_calling_model=True,
        context_window=200_000,
    )


@lru_cache(maxsize=1)
def build_gemini() -> LLM:
    """Gemini for high-stakes Manager / DoubleConfirm decisions."""
    from llama_index.llms.google_genai import GoogleGenAI

    s = config.GEMINI
    return GoogleGenAI(
        model=s.model_name,
        api_key=s.api_key,
        temperature=0.2,
        max_retries=config.RUNTIME.max_retries,
    )


def _build_user_message(user_text: str, images_b64: Sequence[str]) -> ChatMessage:
    blocks: List = [TextBlock(text=user_text)]
    for b64 in images_b64:
        # ImageBlock accepts raw bytes via base64 string with an explicit mimetype.
        blocks.append(ImageBlock(image=b64.encode("ascii"), image_mimetype="image/png"))
    return ChatMessage(role="user", blocks=blocks)


async def multimodal_chat(
    llm: LLM,
    system_prompt: str,
    user_text: str,
    images_b64: Optional[Sequence[str]] = None,
    timeout: Optional[float] = None,
) -> str:
    """Single vision+text turn. Returns the assistant text, or ``""`` on failure.

    Never raises: timeouts and provider errors are logged and converted to an
    empty string so the caller (a Manager) can treat it as an abstention.
    """
    images_b64 = list(images_b64 or [])
    timeout = timeout or config.RUNTIME.request_timeout
    messages = [
        ChatMessage(role="system", content=system_prompt),
        _build_user_message(user_text, images_b64),
    ]

    async def _call() -> str:
        resp = await llm.achat(messages)
        return resp.message.content or ""

    try:
        return await asyncio.wait_for(_call(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("multimodal_chat timed out after %ss", timeout)
        return ""
    except Exception as exc:  # noqa: BLE001 - deliberately never block the pipeline
        logger.warning("multimodal_chat failed: %s", exc)
        return ""
