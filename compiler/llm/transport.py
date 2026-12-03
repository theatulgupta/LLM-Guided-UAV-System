"""OpenAI-compatible LLM HTTP transport, JSON extraction, and extensible provider registry."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

from compiler.config import ProviderPreset, get_settings
from compiler.schema_validate import SchemaError


class TransportError(RuntimeError):
    """Raised when an LLM HTTP endpoint fails due to network, rate-limit, or timeout errors."""


def _read_dotenv_var(name: str) -> str | None:
    """Read an environment variable, falling back to local `.env` files if unset."""
    if os.environ.get(name):
        return os.environ[name].strip()
    for candidate in (Path(".env"), Path(__file__).resolve().parents[2] / ".env"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                if key.strip() == name:
                    return value.strip().strip("\"'")
    return None


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from raw LLM text, stripping `<think>` blocks and markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response did not decode to a JSON object")
    return parsed


class ProviderRegistry:
    """Extensible registry resolving OpenAI-compatible provider endpoints, models, and credentials."""

    def __init__(self) -> None:
        settings = get_settings().providers
        self._presets: dict[str, ProviderPreset] = dict(settings.presets)
        self._fallback_api_key_envs: tuple[str, ...] = settings.fallback_api_key_envs

    def register(self, preset: ProviderPreset) -> None:
        """Register or override a named provider preset at runtime (Open-Closed Principle)."""
        self._presets[preset.name.strip().lower()] = preset

    def preset_names(self) -> tuple[str, ...]:
        """Return registered provider preset identifiers."""
        return tuple(sorted(self._presets))

    def has_preset(self, name: str) -> bool:
        """Return True if a provider preset name is registered."""
        return name.strip().lower() in self._presets

    def resolve_default_api_key(self, explicit_key: str | None) -> str:
        """Resolve an explicit API key or search configured fallback env vars safely."""
        if explicit_key:
            return explicit_key
        for env_name in self._fallback_api_key_envs:
            val = _read_dotenv_var(env_name)
            if val:
                return val
        return "local"

    def resolve(
        self,
        provider: str,
        *,
        model: str = "",
        base_url: str = "",
        api_key: str = "",
    ) -> tuple[str, str, str]:
        """Resolve (base_url, model, api_key) for any preset or custom OpenAI-compatible provider."""
        prov = provider.strip().lower()
        preset = self._presets.get(prov)
        if preset is not None:
            resolved_url = base_url.strip() or os.environ.get("NNC_LLM_BASE_URL", preset.base_url)
            resolved_model = model.strip() or os.environ.get("NNC_LLM_MODEL", preset.model)
            resolved_key = api_key.strip()
            if not resolved_key:
                for env_name in preset.env_keys:
                    val = _read_dotenv_var(env_name)
                    if val:
                        resolved_key = val
                        break
            if not resolved_key:
                resolved_key = preset.default_key
            if not resolved_key:
                keys_hint = " or ".join(preset.env_keys)
                raise SchemaError(f"{keys_hint} environment variable is required for {prov!r} provider")
            return resolved_url, resolved_model, resolved_key

        resolved_url = base_url.strip() or os.environ.get("NNC_LLM_BASE_URL", "")
        resolved_model = model.strip() or os.environ.get("NNC_LLM_MODEL", "")
        resolved_key = api_key.strip() or _read_dotenv_var("NNC_LLM_API_KEY") or "local"
        if not resolved_url or not resolved_model:
            raise SchemaError(
                f"unknown provider {provider!r}; pass --base-url and --model (or set NNC_LLM_BASE_URL and NNC_LLM_MODEL), "
                f"or choose from {sorted(self._presets)}"
            )
        return resolved_url, resolved_model, resolved_key


DEFAULT_PROVIDER_REGISTRY = ProviderRegistry()
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    name: {
        "base_url": p.base_url,
        "model": p.model,
        "env_keys": p.env_keys,
        "default_key": p.default_key,
    }
    for name, p in get_settings().providers.presets.items()
}


def resolve_provider_config(
    provider: str,
    *,
    model: str = "",
    base_url: str = "",
    api_key: str = "",
) -> tuple[str, str, str]:
    """Resolve (base_url, model, api_key) using DEFAULT_PROVIDER_REGISTRY."""
    return DEFAULT_PROVIDER_REGISTRY.resolve(
        provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
    )


def _resolve_default_api_key(api_key: str | None) -> str:
    return DEFAULT_PROVIDER_REGISTRY.resolve_default_api_key(api_key)


class OpenAICompatibleTransport:
    """Stateless OpenAI-compatible HTTP client with configurable retry backoff policy."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float | None = None,
        max_transport_retries: int | None = None,
    ) -> None:
        p_cfg = get_settings().providers
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = p_cfg.request_timeout_s if timeout_s is None else timeout_s
        self.max_transport_retries = (
            p_cfg.max_transport_retries if max_transport_retries is None else max_transport_retries
        )
        self.retry_base_delay_s = p_cfg.retry_base_delay_s
        self.retry_max_delay_s = p_cfg.retry_max_delay_s

    def chat(
        self,
        *,
        system_msg: str,
        user_msg: str,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Execute a chat completion request and return (content, usage_metadata)."""
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if response_format is not None:
            body["response_format"] = response_format

        payload_bytes = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "LLM-Neural-Compiler/1.0",
        }
        url = f"{self.base_url.rstrip('/')}/chat/completions"

        rate_limit_retries = 0
        for attempt in range(1, self.max_transport_retries + 2):
            req = urllib.request.Request(url, data=payload_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                usage = dict(data.get("usage") or {})
                usage["_rate_limits"] = rate_limit_retries
                if data.get("model") is not None:
                    usage["_response_model"] = str(data.get("model"))
                return str(content), usage
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt <= self.max_transport_retries:
                    rate_limit_retries += 1
                    time.sleep(min(self.retry_base_delay_s * attempt, self.retry_max_delay_s))
                    continue
                raise TransportError(f"HTTP {exc.code}: {exc.reason}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt <= self.max_transport_retries:
                    time.sleep(min(self.retry_base_delay_s * attempt, self.retry_max_delay_s))
                    continue
                raise TransportError(f"Transport failure: {type(exc).__name__}: {exc}") from exc
        raise TransportError("Exceeded transport retry budget")


def _openai_compatible_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_msg: str,
    user_msg: str,
    temperature: float = 0.0,
    response_format: dict[str, Any] | None = None,
    timeout_s: float = 120.0,
    max_transport_retries: int = 3,
) -> tuple[str, dict[str, Any]]:
    """Functional convenience wrapper over OpenAICompatibleTransport."""
    transport = OpenAICompatibleTransport(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout_s=timeout_s,
        max_transport_retries=max_transport_retries,
    )
    return transport.chat(
        system_msg=system_msg,
        user_msg=user_msg,
        temperature=temperature,
        response_format=response_format,
    )
