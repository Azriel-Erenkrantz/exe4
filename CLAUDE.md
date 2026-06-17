# CLAUDE.md - Professional Development Guidelines

## 1. Core Principles & Architecture
* [cite_start]**OOP Design:** All code must be designed using Object-Oriented Programming (OOP) principles[cite: 237].
* [cite_start]**No Code Duplication:** Strict adherence to the DRY (Don't Repeat Yourself) principle[cite: 205, 237]. [cite_start]If logic appears in 2+ files, extract it to a shared module, base class, or mixin[cite: 238, 239].
* [cite_start]**SDK Layering:** All business logic must be encapsulated in and accessible through a central SDK layer[cite: 212]. [cite_start]External consumers (CLI, GUI, etc.) must delegate to the SDK and contain no business logic[cite: 213, 236].
* [cite_start]**API Gatekeeper:** All external API calls must pass through a centralized `ApiGatekeeper` to manage rate limits, logging, and retries[cite: 252, 253]. [cite_start]Excess traffic must be queued, not dropped[cite: 255].

## 2. Coding Standards & File Limits
* [cite_start]**150-Line Limit:** No code file may exceed 150 lines (excluding blank lines and comments)[cite: 192, 193]. 
* [cite_start]**Splitting Strategy:** If a file exceeds 150 lines, split it logically (e.g., 50/50 split, extracting helper functions, extracting models, or using mixins)[cite: 194, 195, 196, 197]. [cite_start]Never compress code to bypass this limit[cite: 194].
* [cite_start]**Zero Hard-Coding:** All configurable values (API URLs, timeouts, rate limits) must be read from versioned configuration files[cite: 265, 368, 376]. 
* [cite_start]**Constants Extraction:** Move allowed immutable project constants, physical/mathematical constants, and default parameters to `src/<package>/constants.py`[cite: 199, 371, 374, 378].
* [cite_start]**Code Quality:** Write clear, descriptive variable/function names and keep functions short and focused on a single responsibility[cite: 204]. [cite_start]Include detailed docstrings explaining the "why" behind complex logic[cite: 203].

## 3. Tooling & Enforcement
* [cite_start]**Package Management via `uv`:** You must exclusively use `uv` as the package manager and task runner[cite: 399]. [cite_start]Never invoke `pip` or standard `python` directly[cite: 399, 400].
  * [cite_start]Install/Sync: `uv sync` [cite: 401]
  * [cite_start]Add Dependency: `uv add <pkg>` [cite: 401]
  * [cite_start]Run Scripts: `uv run python script.py` [cite: 401]
  * [cite_start]Run Tests: `uv run pytest tests/` [cite: 401]
* [cite_start]**Linter Compliance:** Maintain absolute zero Ruff linter violations[cite: 343, 344]. [cite_start]Code must pass `ruff check` cleanly before progression[cite: 344]. [cite_start]Target Python version is `py310` with a line length limit of 100[cite: 348, 349].

## 4. Testing & Quality Assurance (TDD)
* [cite_start]**TDD Process:** Follow the strict Test-Driven Development workflow: RED, GREEN, REFACTOR[cite: 45, 296, 297]. [cite_start]Tests must be written before or alongside implementation, covering both happy paths and edge cases[cite: 299].
* [cite_start]**Test Coverage:** Maintain a minimum of 85% global test coverage[cite: 318, 319]. [cite_start]The test suite must fail automatically if coverage drops below this threshold[cite: 319].
* [cite_start]**Test Constraints:** Every public module and function must have corresponding tests[cite: 298, 299]. [cite_start]Use `conftest.py` for shared fixtures and mock all external dependencies (databases, network APIs, I/O)[cite: 315, 316]. [cite_start]Test files must also respect the 150-line limit[cite: 317].

## 5. Security & Configuration Hierarchy
* [cite_start]**Secrets Management:** Absolute zero API keys, tokens, or passwords stored in source control[cite: 380, 382]. [cite_start]Use environment variables loaded via `os.environ.get()`[cite: 383].
* [cite_start]**Git Exclusions:** Ensure `.gitignore` explicitly blocks `.env`, `credentials.json`, `*.key`, and `*.pem`[cite: 383].
* [cite_start]**Placeholders:** A `.env-example` file must be maintained and committed with dummy values for onboarding[cite: 380, 384].

## 6. Mandatory Vibe Coding Workflow
1. [cite_start]**Requirements Documentation:** Draft or update `docs/PRD.md`[cite: 170]. [cite_start]Create dedicated sub-PRDs (e.g., `docs/PRD_mechanism.md`) for distinct algorithms or complex technical subsystems[cite: 98, 142, 176].
2. [cite_start]**Technical Design:** Map out the architecture in `docs/PLAN.md` using architectural references or diagrams[cite: 84, 86, 171].
3. [cite_start]**Task Tracking:** Enumerate individual implementation steps in `docs/TODO.md` with explicit priority and completion status[cite: 95, 172].
4. [cite_start]**Approval Checkpoint:** Review and approve documentation states *before* generating operational application code[cite: 177].
5. [cite_start]**Implementation:** Proceed with TDD loops, update `docs/TODO.md` dynamically, and document your prompts in an AI Engineering Log/Prompt Book[cite: 178, 397, 398].