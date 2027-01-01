# Pod 2: Decision AI (12 weeks)

## Phase 1: Fast-Track Setup (W1, Core)
Task: .env AI Studio setup, mock multi-sensor anomaly DB, spec-kit docs.
Accept: zero API keys in git history (.gitignore verified); synthetic SQLite/JSON DB with 50+ mock vision/reflex events and spec-kit docs by Day 7.
Tools: Google AI Studio free tier key, SQLite / mock JSON generator.

## Phase 2: Multimodal Triage (W2-W3, Core)
Task: multimodal threat scoring and deterministic action router, >=95% accuracy on 20 cases.
Accept: scores JSON events (False Alarm / Obstruction / Forced Entry) and invokes tool functions with >=19/20 accuracy and zero hallucinations.
Tools: Gemini structured output / function calling SDK, pytest 20-case eval harness.

## Phase 3: SOP RAG & Rules (W4-W5, Core)
Task: local RAG on sanitized security SOP docs with citation check.
Accept: combines anomaly severity with the exact SOP response protocol and cites the source Markdown filename in >=90% of test cases.
Tools: FAISS / ChromaDB, Sentence-Transformers / Gemini embeddings.

## Phase 4: UI & Guardrails (W6-W8, Core)
Task: Streamlit/FastAPI ops console, prompt-injection filters, 429 backoff.
Accept: shows live triage decisions, blocks prompt-injection test strings, enforces synthetic-only inputs, handles HTTP 429 retries.
Tools: FastAPI, Streamlit, red-team prompt test suite.

## Phase 5: Stretch (W9-W10, Fast-Track)
Task: multi-site alert correlation and automated PMS/webhook maintenance ticket dispatch.
Accept: correlates Pod 1 vision alerts and Pod 3 tamper/reflex spikes across 3 simulated sites; dispatches structured JSON tickets automatically.
Tools: FastAPI webhook dispatcher, multi-site mock telemetry simulator.

## Phase 6: Relay Handover (W11-W12, Core)
Task: 20-case eval benchmark, .env.example, HANDOVER.md.
Accept: eval.py runs in one command on a fresh machine; .env.example and JSON schema diagram committed; Batch 2 reproduces in under 30 minutes.
Tools: GitHub master template, automated pytest eval report.
