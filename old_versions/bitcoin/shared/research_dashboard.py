"""Compatibility entry point for the Phase 11 standalone research dashboard."""

from runpy import run_module


run_module("dashboard.legacy_research", run_name="__main__")
