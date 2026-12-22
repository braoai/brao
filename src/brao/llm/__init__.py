"""Plain text completions (no tools): intent generation now, extractors and judges later.

`LLM` is the protocol; `FakeLLM` serves tests; provider adapters wrap the official SDKs.
"""

from brao.llm.base import LLM, Completion, LLMError, LLMRefusal
from brao.llm.fake import FakeLLM

__all__ = ["LLM", "Completion", "FakeLLM", "LLMError", "LLMRefusal"]
