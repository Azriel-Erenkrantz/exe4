# Coding Standards — BIU RL Course (Dr. Yoram Segal v3.00)

Apply these standards to ALL code in this project without exception.

## Project Structure (MANDATORY)
- `README.md` at root — full user manual
- `docs/PRD.md`, `docs/PLAN.md`, `docs/TODO.md`
- `docs/PRD_<mechanism>.md` for each central algorithm/mechanism
- `src/<package>/`, `tests/unit/`, `tests/integration/`, `config/`, `data/`, `results/`, `assets/`
- `pyproject.toml` + `uv.lock` (NO requirements.txt, NO pip, NO venv directly)

## Architecture
- **SDK layer**: ALL business logic must be accessible via the SDK layer — no logic in GUI/CLI/controllers
- **OOP, no duplicate code**: If logic appears in 2+ files, extract to shared module/base class/mixin
- **API Gatekeeper**: ALL external API calls must go through a centralized `ApiGatekeeper` class (rate limits, retry, queue, logging)
- Rate limits must come from config file, never hardcoded

## Code Quality
- Max **150 lines per code file** (blank lines and comments don't count)
- Every function/class/module must have **docstrings** explaining WHY, not just what
- **Ruff linter**: zero violations (`ruff check`)
- No hardcoded values — all config from JSON files in `config/`
- No secrets/API keys in code — use `os.environ.get()` + `.env-example`

## Testing (TDD)
- Write tests **before or alongside** implementation (Red → Green → Refactor)
- Minimum **85% test coverage** (`pytest --cov`, `fail_under = 85`)
- Every public function needs at least one test (happy path + error case)
- Use `conftest.py` for shared fixtures; mock external dependencies

## Package Management
- Use `uv` exclusively: `uv sync`, `uv add <pkg>`, `uv run pytest tests/`
- Never use `pip install` or `python -m` directly

## Versioning
- Start at version `1.00`, increment on significant changes
- Track version in `src/<pkg>/shared/version.py` and config JSON files

## Workflow (Vibe Coding — MANDATORY ORDER)
1. Write and approve `docs/PRD.md` BEFORE any code
2. Create `docs/PLAN.md` (architecture)
3. Create `docs/TODO.md` (task list)
4. Create individual `docs/PRD_<mechanism>.md` for each algorithm
5. Only then start implementation, updating TODO as you go
