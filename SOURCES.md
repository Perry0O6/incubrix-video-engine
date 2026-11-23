# IncuBrix Assessment 2 — Sources, Dependencies & Commercial License Audit

This document catalogs every library, framework, tool, model, API, and dataset utilized in the IncuBrix Video Engine, along with their respective commercial licenses and compliance audit findings.

---

## 1. Commercial License Declaration

**Audit Summary:**
- **Installed Packages Audited:** 54 packages in `.venv`.
- **Copyleft (GPL / AGPL) Detected in Application Libraries:** **0 packages (NONE)**.
- **License Breakdown:** 100% of runtime Python dependencies use permissive open-source licenses (MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, PSF, ISC).
- **Commercial Usability:** All default path libraries are fully approved for commercial deployment and proprietary distribution.

---

## 2. Python Package Inventory & Licenses

| Package | Version | License | Purpose / Role |
| :--- | :--- | :--- | :--- |
| `fastapi` | 0.115.11 | MIT | Production ASGI Web Framework |
| `starlette` | 0.46.1 | BSD-3-Clause | ASGI Core & Routing Engine |
| `pydantic` | 2.10.6 | MIT | Contract Modeling & Data Validation |
| `pydantic-core` | 2.27.2 | MIT | High-Performance Rust Validation Core |
| `pydantic-settings` | 2.8.1 | MIT | Environment Configuration Management |
| `uvicorn` | 0.34.0 | BSD-3-Clause | Production ASGI HTTP Server |
| `httpx` | 0.28.1 | BSD-3-Clause | Async HTTP Client & TestClient |
| `boto3` | 1.44.9 | Apache-2.0 | AWS S3 / MinIO Object Storage SDK |
| `botocore` | 1.44.9 | Apache-2.0 | Low-level AWS / S3 Service Interaction |
| `faster-whisper` | 1.1.1 | MIT | Local CTranslate2-based Speech-to-Text |
| `ctranslate2` | 4.5.0 | MIT | Fast Inference Engine for Transformer Models |
| `pytest` | 8.4.2 | MIT | Automated Test Runner & Harness |
| `hypothesis` | 6.170.15 | MPL-2.0 | Property-Based Deterministic Testing |
| `ruff` | 0.4.10 | MIT / Apache-2.0 | Linter and Code Formatter |
| `pyyaml` | 6.0.2 | MIT | YAML Assessment Session Deserialization |
| `anyio` | 4.16.0 | MIT | Asynchronous I/O Compatibility Layer |
| `s3transfer` | 0.19.3 | Apache-2.0 | Managed S3 File Transfer Component |

---

## 3. External System Binaries & AI Models

### 3.1. FFmpeg & FFprobe
- **Binary Version:** FFmpeg 8.0.1+ (Ubuntu system build) / FFmpeg 6.1.1+ (Docker image).
- **License:** GPL v2+ (when built with `--enable-gpl` and `--enable-libx264`). Base FFmpeg is LGPL v2.1+.
- **Role:** Source media decoding, audio resampling (48 kHz), video normalisation (CFR), filtergraph compositing, and MP4 container muxing.
- **Compliance & Isolation:** Used strictly out-of-process as an external CLI binary executed via standard subprocess pipes (`asyncio.create_subprocess_exec`) with boundary-enforced timeouts and process group termination. No FFmpeg/GPL code is statically linked or imported into the Python application code. For commercial distribution requiring strictly non-GPL binaries, FFmpeg can be compiled in LGPL mode using OpenH264 or hardware encoders.

### 3.2. Faster Whisper / Whisper Speech-to-Text Model
- **Model Architecture:** OpenAI Whisper (Base / Small / Medium / Large-v3).
- **Model Weights License:** MIT License (OpenAI Whisper open-weights).
- **Inference Engine:** CTranslate2 (MIT).
- **Default Execution:** The repository defaults to an offline, deterministic mock provider (`INCUBRIX_STT_PROVIDER=mock`) to eliminate external downloads during assessment screening. When `INCUBRIX_STT_PROVIDER=faster_whisper` is selected, standard permissive open-weight Whisper models are loaded locally.

### 3.3. Test Datasets & Synthetic Media
- **Audio/Video Sources:** All media used during automated tests and YAML assessment sessions are generated synthetically in-memory or via FFmpeg test patterns (`testsrc`, `sine`).
- **Privacy & Consent:** No real personal data, private video footage, or unconsented voices are present in the repository.

---

## 4. Third-Party Web APIs
- **External Paid APIs:** **None ($0.00 total spend)**.
- The engine operates entirely self-contained without mandatory cloud subscriptions, third-party speech APIs, or external LLM tokens. Optional adapters for AWS S3 and MinIO adhere to standard S3 API v4 signatures.
