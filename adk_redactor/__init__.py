"""Idiomatic Google ADK multi-agent package for video-pii-redactor (adk web compatible)."""

from .agent import build_redaction_workflow, root_agent

__all__ = ["build_redaction_workflow", "root_agent"]
