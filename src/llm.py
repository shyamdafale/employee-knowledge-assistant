"""LLM providers: Claude (primary) and Ollama (local fallback).

`FallbackLLM` tries Claude first. If Claude cannot be reached (no credentials,
network down, rate limited, outage) the same request is sent to the local Ollama
model, so the assistant keeps working offline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from src.config import Settings
from src.logger import get_logger

logger = get_logger("llm")

Message = dict[str, str]  # {"role": "user" | "assistant", "content": "..."}

# Claude models that accept the server-side refusal fallback in its "default" form.
_SERVER_FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
}
_SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"

REFUSAL_MESSAGE = "I'm sorry, I can't help with that request."


class LLMError(RuntimeError):
    """Base error for LLM failures."""


class LLMUnavailableError(LLMError):
    """The provider could not answer. `permanent=True` means retrying is pointless
    for this session (e.g. invalid credentials or unknown model)."""

    def __init__(self, message: str, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


class ChatLLM(ABC):
    name: str

    @abstractmethod
    def stream(self, system: str, messages: list[Message], *, effort: str | None = None) -> Iterator[str]:
        """Yield the answer text incrementally."""

    def complete(self, system: str, messages: list[Message], *, effort: str | None = None) -> str:
        return "".join(self.stream(system, messages, effort=effort)).strip()


# --------------------------------------------------------------------------- Claude
class ClaudeLLM(ChatLLM):
    def __init__(self, model: str, effort: str, max_tokens: int, server_fallback: bool = True) -> None:
        import anthropic

        self._anthropic = anthropic
        # Credentials resolve from ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = anthropic.Anthropic(timeout=60.0, max_retries=2)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.server_fallback = server_fallback and model in _SERVER_FALLBACK_MODELS
        self.name = f"Claude ({model})"

    def _request_kwargs(self, system: str, messages: list[Message], effort: str | None) -> dict:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": effort or self.effort},
        }
        if self.server_fallback:
            # If this model declines on policy grounds, the API re-runs the request
            # on a suitable fallback Claude model within the same call.
            kwargs["betas"] = [_SERVER_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def stream(self, system: str, messages: list[Message], *, effort: str | None = None) -> Iterator[str]:
        a = self._anthropic
        produced = False
        try:
            with self._client.beta.messages.stream(**self._request_kwargs(system, messages, effort)) as stream:
                for text in stream.text_stream:
                    produced = True
                    yield text
                final = stream.get_final_message()
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError, a.BadRequestError) as exc:
            raise LLMUnavailableError(f"Claude request rejected: {exc}", permanent=True) from exc
        except a.CredentialsError as exc:
            raise LLMUnavailableError(f"No Claude credentials configured: {exc}", permanent=True) from exc
        except a.RateLimitError as exc:
            raise LLMUnavailableError("Claude rate limit reached", permanent=False) from exc
        except a.APIStatusError as exc:
            raise LLMUnavailableError(f"Claude API error ({exc.status_code})", permanent=False) from exc
        except (a.APIConnectionError, a.APITimeoutError) as exc:
            raise LLMUnavailableError("Cannot reach the Claude API (offline?)", permanent=False) from exc
        except a.AnthropicError as exc:
            raise LLMUnavailableError(f"Claude client error: {exc}", permanent=False) from exc
        except TypeError as exc:
            # The SDK raises TypeError when no API key / `ant auth login` profile exists.
            if "authentication" not in str(exc).lower():
                raise
            raise LLMUnavailableError(
                "No Claude credentials found (set ANTHROPIC_API_KEY or run `ant auth login`)", permanent=True
            ) from exc

        if final.stop_reason == "refusal" and not produced:
            logger.warning("Claude declined the request (stop_details=%s)", final.stop_details)
            yield REFUSAL_MESSAGE
        elif final.stop_reason == "max_tokens":
            logger.warning("Claude answer truncated at max_tokens=%d", self.max_tokens)


# --------------------------------------------------------------------------- Ollama
class OllamaLLM(ChatLLM):
    def __init__(self, model: str, base_url: str, temperature: float) -> None:
        import ollama

        self._ollama = ollama
        self._client = ollama.Client(host=base_url.rstrip("/"))
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.name = f"Ollama ({model})"

    def stream(self, system: str, messages: list[Message], *, effort: str | None = None) -> Iterator[str]:
        lc_messages = [{"role": "system", "content": system}] + [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ]
        try:
            response = self._client.chat(
                model=self.model,
                messages=lc_messages,
                stream=True,
                options={"temperature": self.temperature},
            )
            for chunk in response:
                content = getattr(getattr(chunk, "message", None), "content", None)
                if content:
                    yield content
        except Exception as exc:  # noqa: BLE001 - ollama raises several unrelated types
            raise LLMUnavailableError(
                f"Ollama failed ({exc}). Is Ollama running at {self.base_url} "
                f"and has the model been pulled (`ollama pull {self.model}`)?"
            ) from exc


# --------------------------------------------------------------------------- Fallback
class FallbackLLM(ChatLLM):
    """Try each provider in order; switch to the next only if one fails *before*
    it has produced any text (a half-written answer is never mixed with another model's)."""

    def __init__(self, providers: list[ChatLLM]) -> None:
        if not providers:
            raise ValueError("FallbackLLM needs at least one provider")
        self.providers = providers
        self.name = " -> ".join(p.name for p in providers)
        self.last_used: str | None = None
        self._disabled: set[str] = set()

    def active_providers(self) -> list[ChatLLM]:
        return [p for p in self.providers if p.name not in self._disabled]

    def stream(self, system: str, messages: list[Message], *, effort: str | None = None) -> Iterator[str]:
        errors: list[str] = []
        for provider in self.active_providers():
            generator = provider.stream(system, messages, effort=effort)
            try:
                first = next(generator)
            except StopIteration:
                self.last_used = provider.name
                return
            except LLMUnavailableError as exc:
                errors.append(f"{provider.name}: {exc}")
                if exc.permanent:
                    self._disabled.add(provider.name)
                    logger.warning("Disabling %s for this session: %s", provider.name, exc)
                else:
                    logger.warning("%s unavailable, trying next provider: %s", provider.name, exc)
                continue
            self.last_used = provider.name
            yield first
            yield from generator
            return
        raise LLMError("No LLM provider could answer. " + " | ".join(errors or ["all providers disabled"]))


def build_llm(settings: Settings) -> FallbackLLM:
    providers: list[ChatLLM] = []
    if settings.llm_provider in {"auto", "anthropic"}:
        try:
            providers.append(
                ClaudeLLM(
                    model=settings.anthropic_model,
                    effort=settings.anthropic_effort,
                    max_tokens=settings.anthropic_max_tokens,
                    server_fallback=settings.anthropic_server_fallback,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Claude client could not be created: %s", exc)
    if settings.llm_provider in {"auto", "ollama"}:
        providers.append(
            OllamaLLM(
                model=settings.ollama_model,
                base_url=settings.ollama_base_url,
                temperature=settings.ollama_temperature,
            )
        )
    if not providers:
        raise LLMError("No LLM provider could be configured. Check LLM_PROVIDER and your credentials.")
    logger.info("LLM chain: %s", " -> ".join(p.name for p in providers))
    return FallbackLLM(providers)
