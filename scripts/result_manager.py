#!/usr/bin/env python3
"""Commit analysis results using shared storage package."""

from ollama_pipeline.storage import ResultStorage, checkout_results_branch

if __name__ == "__main__":
    checkout_results_branch()
    storage = ResultStorage()
    storage.commit_all({"source": "result_manager"})
    print("Results committed on results branch")