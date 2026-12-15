"""Pydantic input/output models for MCP tools.

These define the contract for each tool �?" what goes in and what comes out.
Edit here to add, remove, or change tool parameters.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SearchDocsInput(BaseModel):
    query: str = Field(..., description="Natural language search query")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")


class SearchDocsOutput(BaseModel):
    results: list[dict[str, Any]] = Field(..., description="Search results with provenance")


class GetDocInput(BaseModel):
    doc_id: str = Field(..., description="Document identifier")


class GetDocOutput(BaseModel):
    doc_id: str
    text: str
    metadata: dict[str, Any]


class ListCollectionsInput(BaseModel):
    pass


class ListCollectionsOutput(BaseModel):
    collections: list[str]


class IngestUrlInput(BaseModel):
    url: str = Field(..., description="URL to ingest (must be allowlisted; write tools disabled by default)")


class IngestUrlOutput(BaseModel):
    url: str
    doc_id: str | None = None
    chunks_created: int = 0
    status: str = "pending"


class SummarizeInput(BaseModel):
    text: str | None = Field(default=None, description="Text to summarize")
    doc_id: str | None = Field(default=None, description="Document id to summarize instead of raw text")
    max_length: int = Field(default=500, ge=50, le=4000, description="Maximum summary length")


class SummarizeOutput(BaseModel):
    summary: str
