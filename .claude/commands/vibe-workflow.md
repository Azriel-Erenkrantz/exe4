# Vibe Coding Workflow — BIU RL Course

Follow this 4-phase workflow for every assignment. Do NOT skip phases.

## Phase 1 — Requirement (PRD)
Create `docs/PRD.md` with:
- Project overview, context, target audience
- Measurable goals and KPIs / acceptance criteria
- Functional + non-functional requirements, user stories
- Assumptions, constraints, out-of-scope items
- Timeline and milestones

**Do not proceed until PRD is reviewed and approved.**

## Phase 2 — Architecture (Code Plan)
Create `docs/PLAN.md` with:
- C4 Model diagrams (Context → Container → Component)
- Module breakdown and data flow
- Architectural decisions (ADRs) with trade-offs
- API contracts and data schemas

Also create `docs/PRD_<mechanism>.md` for each central algorithm (e.g., `docs/PRD_q_table.md`).

## Phase 3 — Tactical (TODO List)
Create `docs/TODO.md` with at least 800 granular tasks, each with:
- [ ] checkbox
- Priority and status (not started / in progress / done)
- Definition of done

**Smaller tasks = higher quality AI output.**

## Phase 4 — Execution
Work through the TODO list item by item:
- Mark each task complete when done
- Loop back to earlier phases if new requirements emerge
- Save results, create visualizations, update README

## Standards Applied Throughout
All code must comply with `/coding-standards` (see that command for full details).
