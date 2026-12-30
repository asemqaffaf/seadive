"""LLM provider adapters for Seadive AgentLoop."""

from hai.agent.providers.cloud import ChatGPTProvider, ClaudeProvider
from hai.agent.providers.gemini import GeminiComputerUseProvider, parse_gemini_function_call
from hai.agent.providers.openai_compat import (
    DEFAULT_LMSTUDIO_BASE_URL,
    OpenAICompatibleProvider,
    list_openai_compatible_models,
    parse_action_dict,
    validate_base_url,
)

__all__ = [
    "ChatGPTProvider",
    "ClaudeProvider",
    "DEFAULT_LMSTUDIO_BASE_URL",
    "GeminiComputerUseProvider",
    "OpenAICompatibleProvider",
    "list_openai_compatible_models",
    "parse_action_dict",
    "parse_gemini_function_call",
    "validate_base_url",
]
