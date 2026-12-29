# Contributing to OpenLLM Monitor

Open a GitHub issue to report a bug or discuss a feature. For a scoring bug, include a small, shareable example, the expected result, and the actual result. For a packaging or installation bug, include your OS and Python version.

## Set up the project

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy src
```

## Submit a change

- Keep the core evaluation package usable without a model or network connection.
- Include tests for changes to validation, scoring, or evaluation outcomes.
- For a metric change, document what the metric measures and show a case where it can mislead.
- In the pull request, describe the behavior change and list the checks you ran.
