"""The LLM providers an `llm-app` can call, and what each one changes in the project."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    """Where the model runs, the package that calls it and two models to start with."""

    slug: str
    label: str
    packages: tuple[str, ...]
    client_import: str
    client_type: str
    environment: tuple[tuple[str, str], ...]
    """Names and example values for `.env.example`."""

    models: tuple[str, str]


PROVIDERS: tuple[Provider, ...] = (
    Provider(
        slug="claude",
        label="Claude (Anthropic API)",
        packages=("anthropic",),
        client_import="from anthropic import Anthropic",
        client_type="Anthropic",
        environment=(("ANTHROPIC_API_KEY", ""),),
        models=("claude-opus-5-6", "claude-haiku-5-5"),
    ),
    Provider(
        slug="openai",
        label="OpenAI API",
        packages=("openai",),
        client_import="from openai import OpenAI",
        client_type="OpenAI",
        environment=(("OPENAI_API_KEY", ""),),
        models=("gpt-6.3-astra", "gpt-6-luna"),
    ),
    Provider(
        slug="gemini",
        label="Gemini (Google API)",
        packages=("google-genai",),
        client_import="from google.genai import Client",
        client_type="Client",
        environment=(("GEMINI_API_KEY", ""),),
        models=("gemini-3.8-flash", "gemini-3.5-flash-lite"),
    ),
    Provider(
        slug="ollama",
        label="Ollama: open models on this computer",
        packages=("ollama",),
        client_import="from ollama import Client",
        client_type="Client",
        environment=(("OLLAMA_HOST", "http://localhost:11434"),),
        models=("qwen3.5:4b", "gemma3:1b"),
    ),
    Provider(
        slug="huggingface",
        label="Hugging Face: open models inside Python",
        packages=("accelerate", "torch", "transformers"),
        client_import="from transformers import TextGenerationPipeline",
        client_type="TextGenerationPipeline",
        environment=(("HF_TOKEN", ""),),
        models=("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"),
    ),
    Provider(
        slug="openai-compatible",
        label="Any OpenAI-compatible server: vLLM, LM Studio, OpenRouter",
        packages=("openai",),
        client_import="from openai import OpenAI",
        client_type="OpenAI",
        environment=(("LLM_BASE_URL", "http://localhost:8000/v1"), ("LLM_API_KEY", "")),
        models=("Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"),
    ),
)

PROVIDERS_BY_SLUG = {provider.slug: provider for provider in PROVIDERS}
