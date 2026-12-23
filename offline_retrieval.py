"""Reproducible local lexical retrieval baseline, not semantic search or generation."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import math
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

@dataclass(frozen=True)
class Passage:
    chunk_id: int
    text: str
    score: float

def tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())

def retrieve(text: str, query: str, limit: int = 3) -> list[Passage]:
    if not text.strip() or not query.strip() or limit < 1:
        return []
    chunks = RecursiveCharacterTextSplitter(chunk_size=420, chunk_overlap=50).split_text(text)
    query_terms = set(tokens(query))
    counters = [Counter(tokens(chunk)) for chunk in chunks]
    document_frequency = {term: sum(term in counter for counter in counters) for term in query_terms}
    ranked = []
    for index, (chunk, counter) in enumerate(zip(chunks, counters), 1):
        score = sum((1 + math.log(counter[term])) * (1 + math.log((len(chunks) + 1) / (document_frequency[term] + 1)))
                    for term in query_terms if counter[term])
        if score:
            ranked.append(Passage(index, chunk, score))
    return sorted(ranked, key=lambda passage: (-passage.score, passage.chunk_id))[:limit]
