"""Selected Evirestore Version B operations; this is not the complete module."""

from __future__ import annotations

from typing import Any, Protocol


class PrefixTokenizer(Protocol):
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str: ...



class EvidenceRetriever(Protocol):
    def retrieve(self, query: str, top_k: int) -> Any: ...



def query_generated_prefix(tokenizer: PrefixTokenizer, generated_token_ids: list[int], retriever: EvidenceRetriever, top_k: int) -> tuple[str, Any | None]:
    """Use the text already generated as the next evidence query."""
    prefix = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
    return prefix, retriever.retrieve(prefix, top_k=top_k) if prefix else None
