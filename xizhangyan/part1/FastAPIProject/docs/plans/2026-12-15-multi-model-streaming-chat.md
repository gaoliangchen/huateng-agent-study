# Multi-Model Streaming Chat Implementation Plan

> **REQUIRED SUB-SKILL:** Use the executing-plans skill to implement this plan task-by-task.

**Goal:** Build a single-turn, three-provider chat page using EventSource and display streamed answer and token usage.

**Architecture:** FastAPI validates and stores short-lived single-use tasks in memory; a GET SSE endpoint consumes a task and streams normalized events from OpenAI-compatible upstream APIs. A static browser page uses POST then EventSource, closes on completion/error, and shows usage if supplied.

**Tech Stack:** FastAPI, httpx, vanilla HTML/CSS/JS, pytest.

---

### Task 1: Provider registry and one-shot tasks
**Files:** Create `chat.py`, `tests/test_chat.py`; modify `pyproject.toml`.
1. Write tests for model registry, invalid input/missing key, single-use task and expiry.
2. Run `.venv/bin/python -m pytest tests/test_chat.py -q` and confirm expected failure.
3. Implement provider config, validation, TTL task store with atomic pop and pruning.
4. Run tests until green.

### Task 2: Stream adapter and SSE API
**Files:** Modify `chat.py`, `main.py`, `tests/test_chat.py`.
1. Test mocked OpenAI-compatible chunks, usage, missing usage, error and endpoint SSE order.
2. Run failing tests.
3. Implement httpx async streaming, provider-specific settings, usage normalization, SSE framing and disconnect cleanup.
4. Run tests until green.

### Task 3: Browser page
**Files:** Create `static/index.html`; modify `main.py`; add tests to `tests/test_chat.py`.
1. Test HTML route and expected EventSource flow markers.
2. Confirm red; build page with selector, prompt, streaming output, stop button and three usage counts.
3. Run tests and manual smoke request.

### Task 4: Documentation and verification
**Files:** Create `.env.example`, modify `test_main.http` and `docs/plans/2026-12-15-multi-model-streaming-chat-design.md` if needed.
1. Document configuration, model IDs, start command, single-process limitation and optional usage.
2. Run full test suite and compilation check; verify no secrets exposed and review changes.

No Git repository exists in this project; commit/worktree steps cannot be performed unless Git is initialized by the user.
