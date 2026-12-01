"""Thin, safe wrapper around the Google Gen AI SDK (Gemini) with structured JSON output."""

from __future__ import annotations

import logging
import time
from typing import TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)
OutputT = TypeVar("OutputT", bound=BaseModel)


class GeminiUnavailableError(RuntimeError):
    """Raised when Gemini cannot be used (no key, SDK missing, repeated API failures)."""


class GeminiClient:
    """Calls Gemini and validates the reply against a pydantic schema."""

    def __init__(self, api_key: str, model_name: str, max_attempts: int = 3) -> None:
        try:
            from google import genai  # google-genai SDK
            from google.genai import types
        except ImportError as error:  # pragma: no cover
            raise GeminiUnavailableError("Install the 'google-genai' package.") from error
        self._types = types
        self._client = genai.Client(api_key=api_key)  # key never logged or stored elsewhere
        self._model_name = model_name
        self._max_attempts = max_attempts

    def generate_structured(self, system_instruction: str, prompt: str,
                            response_model: type[OutputT],
                            image_jpeg_bytes: bytes | None = None) -> OutputT:
        """Return a validated `response_model` instance, retrying transient failures."""
        contents: list = []
        if image_jpeg_bytes is not None:
            contents.append(self._types.Part.from_bytes(data=image_jpeg_bytes, mime_type="image/jpeg"))
        contents.append(prompt)
        config = self._types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=response_model,
            temperature=0.2,  # low randomness: this is decision support
        )
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name, contents=contents, config=config)
                if response.parsed is not None:
                    return response.parsed
                return response_model.model_validate_json(response.text)
            except Exception as error:  # SDK raises several error types
                last_error = error
                logger.warning("Gemini attempt %d/%d failed: %s", attempt, self._max_attempts,
                               type(error).__name__)
                time.sleep(2 ** attempt * 0.5)
        raise GeminiUnavailableError("Gemini request failed after retries.") from last_error
