"""Provider-agnostic LLM client built on LangChain's `init_chat_model`.

Any provider LangChain supports can be used: openai, anthropic (Claude),
google_genai (Gemini), google_vertexai, groq, ollama, mistralai, cohere,
bedrock, deepseek, xai, together, fireworks, perplexity, ibm, huggingface...
and any OpenAI-compatible gateway (OmniRoute, vLLM, LM Studio, LiteLLM,
OpenRouter, ...) via provider "openai".

Provider is chosen by RAG_LLM_PROVIDER in .env:
  "auto"              detect from RAG_LLM_MODEL ("claude-...", "gemini-...")
                      or RAG_LLM_BASE_URL
  "openai"/"claude"/  explicit; aliases are normalized (claude -> anthropic,
   "gemini"/...       gemini -> google_genai, ...)
  "provider:model"    also accepted directly in RAG_LLM_MODEL

The rest of the pipeline never touches provider details — it only calls
`ask(messages) -> (text, usage)`.
"""
import os
import re
from urllib.parse import urlsplit

from . import config

_llm = None

_PROVIDER_ALIASES = {
    "openai": "openai", "openai-compatible": "openai", "openai_compatible": "openai",
    "omniroute": "openai", "vllm": "openai", "lmstudio": "openai", "lm-studio": "openai",
    "litellm": "openai", "openrouter": "openai", "custom": "openai", "gateway": "openai",
    "anthropic": "anthropic", "claude": "anthropic", "anthropic-compatible": "anthropic",
    "google": "google_genai", "gemini": "google_genai", "google-genai": "google_genai",
    "vertex": "google_vertexai", "vertexai": "google_vertexai", "google-vertexai": "google_vertexai",
    "azure": "azure_openai", "azure-openai": "azure_openai", "azure_ai": "azure_ai",
    "bedrock": "bedrock", "aws": "bedrock", "bedrock_converse": "bedrock_converse",
    "mistral": "mistralai", "mistralai": "mistralai",
    "together": "together", "fireworks": "fireworks", "groq": "groq", "ollama": "ollama",
    "cohere": "cohere", "deepseek": "deepseek", "xai": "xai", "grok": "xai",
    "perplexity": "perplexity", "huggingface": "huggingface", "hf": "huggingface",
    "ibm": "ibm", "watsonx": "ibm", "upstage": "upstage",
}

# Providers whose SDK speaks the OpenAI /chat/completions protocol
# (base_url usually ends in /v1).
_OPENAI_STYLE = {"openai", "groq", "together", "fireworks", "deepseek", "xai",
                 "perplexity", "mistralai", "cohere", "azure_openai"}

# pip package hints for the friendlier install error
_PACKAGE_HINTS = {
    "google_genai": "langchain-google-genai", "google_vertexai": "langchain-google-vertexai",
    "bedrock": "langchain-aws", "bedrock_converse": "langchain-aws",
    "azure_openai": "langchain-openai", "azure_ai": "langchain-azure-ai",
    "ibm": "langchain-ibm", "huggingface": "langchain-huggingface",
}

_PLACEHOLDER_KEYS = {"", "sk-none", "sk-ant-none", "none", "dummy", "changeme"}


def _sanitize_no_proxy():
    """httpx rejects bracketed IPv6 NO_PROXY entries ('[::1]') that some Windows
    toolchains set, crashing the Anthropic client with 'Invalid port'. Rewrite
    them to the bare form the parser accepts."""
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if not val:
            continue
        fixed = re.sub(r"\[([0-9a-fA-F:.]+)\]", r"\1", val)
        if fixed != val:
            os.environ[key] = fixed


def _resolve_target() -> tuple[str, str]:
    """Return (langchain_provider, model)."""
    provider = (config.LLM_PROVIDER or "auto").strip().lower()
    model = (config.LLM_MODEL or "").strip()
    if ":" in model:
        head, tail = model.split(":", 1)
        alias = _PROVIDER_ALIASES.get(head.strip().lower())
        if alias:                                   # e.g. "groq:llama-3.1-70b"
            return alias, tail.strip()
    if provider and provider != "auto":
        return _PROVIDER_ALIASES.get(provider, provider), model
    url = (config.LLM_BASE_URL or "").strip()
    if url:
        # an explicit endpoint: only an "anthropic" URL means the native SDK;
        # gateway-routed model names (claude-..., gemini-...) use the OpenAI
        # protocol unless RAG_LLM_PROVIDER says otherwise
        return ("anthropic" if "anthropic" in url.lower() else "openai"), model
    low_model = model.lower()
    if "anthropic" in low_model or "claude" in low_model:
        return "anthropic", model
    if "gemini" in low_model:
        return "google_genai", model
    return "openai", model


def _resolve_provider() -> str:
    return _resolve_target()[0]


def _base_url_for(provider: str) -> str | None:
    """Normalize the endpoint for the chosen provider.

    - anthropic SDK appends /v1/messages itself -> trailing /v1 removed.
    - ollama SDK appends /api/chat -> trailing /v1 removed.
    - OpenAI-style SDKs append /chat/completions -> bare host gets /v1 added.
    """
    url = (config.LLM_BASE_URL or "").strip().rstrip("/")
    if not url:
        return None
    if provider in ("anthropic", "ollama"):
        if url.endswith("/v1"):
            url = url[:-3].rstrip("/")
        return url
    if provider in _OPENAI_STYLE and not urlsplit(url).path.strip("/"):
        url += "/v1"
    return url


def _api_key_for(provider: str) -> str | None:
    key = (config.LLM_API_KEY or "").strip()
    if key and key.lower() not in _PLACEHOLDER_KEYS:
        return key
    # let each SDK use its own standard env var before giving up
    env_names = {
        "openai": ("OPENAI_API_KEY",), "anthropic": ("ANTHROPIC_API_KEY",),
        "google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "google_vertexai": ("GOOGLE_API_KEY",), "groq": ("GROQ_API_KEY",),
        "mistralai": ("MISTRAL_API_KEY",), "together": ("TOGETHER_API_KEY",),
        "fireworks": ("FIREWORKS_API_KEY",), "deepseek": ("DEEPSEEK_API_KEY",),
        "xai": ("XAI_API_KEY",), "perplexity": ("PERPLEXITY_API_KEY",),
        "cohere": ("COHERE_API_KEY",), "huggingface": ("HF_TOKEN",),
        "azure_openai": ("AZURE_OPENAI_API_KEY",),
    }.get(provider, ())
    for name in env_names:
        val = os.environ.get(name)
        if val:
            return val
    if provider in _OPENAI_STYLE or provider == "ollama":
        return key or "sk-none"     # OpenAI-compatible servers accept any non-empty key
    if provider == "anthropic":
        return "sk-ant-none"        # init succeeds; a missing key surfaces as a 401
    return None                     # native SDKs resolve env / raise a clear error


def _init_chat_model():
    """Universal LangChain chat-model factory (langchain v1, langchain-classic
    fallback for langchain-core-only installs)."""
    try:
        from langchain.chat_models import init_chat_model
        return init_chat_model
    except ImportError:
        pass
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langchain_classic.chat_models import init_chat_model
    return init_chat_model


def _build(factory, model: str, provider: str, kwargs: dict):
    import warnings
    with warnings.catch_warnings():        # langchain-classic entry point is deprecated
        warnings.simplefilter("ignore")
        return factory(model, model_provider=provider, **kwargs)


def get_llm():
    """Return the configured chat model (lazy, cached)."""
    global _llm
    if _llm is None:
        _sanitize_no_proxy()
        provider, model = _resolve_target()
        factory = _init_chat_model()
        kwargs = {"temperature": config.LLM_TEMPERATURE,
                  "max_tokens": config.LLM_MAX_TOKENS}
        base_url = _base_url_for(provider)
        if base_url:
            kwargs["base_url"] = base_url
        api_key = _api_key_for(provider)
        if api_key:
            kwargs["api_key"] = api_key
        try:
            _llm = _build(factory, model, provider, kwargs)
        except ImportError as e:
            pkg = _PACKAGE_HINTS.get(provider, f"langchain-{provider.replace('_', '-')}")
            raise RuntimeError(
                f"Provider '{provider}' is not installed. Run: pip install {pkg} "
                "(or use RAG_LLM_PROVIDER=openai for any OpenAI-compatible endpoint). "
                f"Original error: {str(e)[:200]}"
            ) from e
        except ValueError as e:
            # Unknown provider name -> assume it is an OpenAI-compatible gateway
            if provider != "openai" and "provider" in str(e).lower():
                kwargs["base_url"] = _base_url_for("openai")
                if not kwargs.get("api_key"):
                    kwargs["api_key"] = _api_key_for("openai")
                _llm = _build(factory, model, "openai", kwargs)
            else:
                raise RuntimeError(
                    f"Could not initialize provider '{provider}' with model "
                    f"'{model}': {str(e)[:280]} — check RAG_LLM_PROVIDER / "
                    "RAG_LLM_MODEL / RAG_LLM_BASE_URL in .env."
                ) from e
        except Exception as e:
            raise RuntimeError(
                f"Could not initialize provider '{provider}' with model '{model}': "
                f"{str(e)[:280]} — check RAG_LLM_PROVIDER / RAG_LLM_MODEL / "
                "RAG_LLM_BASE_URL in .env."
            ) from e
    return _llm


def _usage_of(resp) -> dict:
    """Normalize token usage across all LangChain chat models."""
    mr = getattr(resp, "usage_metadata", None)
    if mr:
        return {
            "prompt_tokens": mr.get("input_tokens", 0),
            "completion_tokens": mr.get("output_tokens", 0),
            "total_tokens": mr.get("total_tokens", 0),
        }
    lo = getattr(resp, "llm_output", None) or {}
    tu = lo.get("token_usage") or lo.get("usage") or {}
    return {
        "prompt_tokens": tu.get("input_tokens", tu.get("prompt_tokens", 0)),
        "completion_tokens": tu.get("output_tokens", tu.get("completion_tokens", 0)),
        "total_tokens": tu.get("total_tokens", 0),
    }


def ask(messages: list[dict]) -> tuple[str, dict]:
    """Run the model; return (text, usage).

    Transport/auth failures are translated into one actionable error so a
    swapped endpoint/key/model fails clearly instead of crashing.
    """
    try:
        resp = get_llm().invoke(messages)
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        if "invalid port" in low or "invalidurl" in low:
            raise RuntimeError(
                f"LLM client could not parse the endpoint URL '{config.LLM_BASE_URL}' "
                f"(provider: {_resolve_provider()}). An entry in the NO_PROXY environment "
                "variable is malformed (bracketed IPv6 like [::1] is not supported by httpx). "
                "Set RAG_LLM_BASE_URL to the correct URL or remove the bad NO_PROXY entry."
            ) from e
        if "connect" in low or "connection" in low or "refused" in low or "unreachable" in low:
            raise RuntimeError(
                f"Cannot reach the LLM endpoint '{config.LLM_BASE_URL}' "
                f"(provider: {_resolve_provider()}, model: {config.LLM_MODEL}). "
                "Is the gateway running? Check RAG_LLM_BASE_URL in .env."
            ) from e
        if any(s in low for s in ("401", "403", "unauthorized", "authentication",
                                  "api key", "api_key", "x-api-key", "invalid_api_key")):
            raise RuntimeError(
                f"LLM endpoint rejected authentication: {msg[:200]} "
                "Set RAG_LLM_API_KEY in .env to a valid key for this provider "
                "(the provider's standard env var, e.g. OPENAI_API_KEY / "
                "ANTHROPIC_API_KEY / GOOGLE_API_KEY / GROQ_API_KEY, also works)."
            ) from e
        raise RuntimeError(
            f"LLM request failed (provider {_resolve_provider()}, model '{config.LLM_MODEL}'): "
            f"{msg[:280]} — check RAG_LLM_MODEL / RAG_LLM_BASE_URL / RAG_LLM_PROVIDER in .env."
        ) from e
    return resp.content, _usage_of(resp)