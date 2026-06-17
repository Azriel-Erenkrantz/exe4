---

## Stage 1 — The PythonClaw *Skills* mechanism (theory & strategy)

### 1.1 Three-tier progressive disclosure

PythonClaw's `pythonclaw/core/skill_loader.py` implements an Anthropic-style **Agent Skills**
loader whose entire reason for existing is the **context-window funnel**: a model cannot load
thousands of skills at once, so skills are revealed in three tiers of increasing cost.

| Tier | What loads | When | Cost |
| --- | --- | --- | --- |
| **L1 — Metadata** | YAML frontmatter (`name` + `description`) of every `SKILL.md` | always, at startup | ~100 tokens/skill |
| **L2 — Instructions** | the `SKILL.md` body (workflow, rules) | when the LLM triggers `use_skill` | medium |
| **L3 — Resources** | bundled scripts / schemas / data the body references | on demand via `read_file` / `run_command` | high |

The key classes are `SkillRegistry` (scans directories, three-tier loading), the lightweight
`SkillMetadata` (L1), and the fully-hydrated `Skill` (L2). `SkillRegistry.discover()` performs
**only** L1 work — it parses frontmatter and caches a `list[SkillMetadata]`. `load_skill(name)`
performs L2 — it reads the `SKILL.md` body and substitutes the `{skill_path}` placeholder.
`list_resources(name)` / `get_resource_path(...)` expose L3. `build_catalog()` renders the L1
metadata into the terse "skill catalog" that is injected into the system prompt.

The marketplace client `pythonclaw/core/skillhub.py` fetches skills from **ClawHub** (the public
OpenClaw registry) — search/browse/install over an unauthenticated JSON API.

### 1.2 Graph-extraction strategy

GRAPHIFY treats every **function, method and class** as a movable code unit (a graph vertex)
and every **call / reference / import** as a directed, weighted dependency (an edge). The
*home module* of each unit (its source file) is the **initial community**. Remodularization is
then a graph-partition optimisation: re-assign units to communities to maximise modularity and
cohesion and minimise coupling — i.e. recover the *latent* architecture the code wants to have.

### 1.3 Usage example A — building the L1 catalog (cheap discovery)

```python
from pythonclaw.core.skill_loader import SkillRegistry

registry = SkillRegistry(["pythonclaw/templates/skills"])
registry.discover()                 # L1 only: parse frontmatter of every SKILL.md
print(registry.build_catalog())     # terse "[category] name: description" for the system prompt
# → the LLM now *knows* a `weather` skill exists without paying for its body or script.
```

### 1.4 Usage example B — triggering a skill (L2) and reaching a resource (L3)

```python
skill = registry.load_skill("weather")          # L2: hydrate the SKILL.md instructions
print(skill.instructions[:200])                  # workflow text, {skill_path} already resolved

resources = registry.list_resources("weather")   # L3 discovery: ['weather.py', ...]
script = registry.get_resource_path("weather", "weather.py")
# the agent now runs `python {script} <city>` — the heavy script entered context only now.
```

This L1→L2→L3 escalation is exactly the invariant our RL reward protects: a deployable skill's
`SKILL.md` and its scripts must stay **co-located**, or the loader can no longer resolve
`{skill_path}` and the progressive-disclosure contract breaks (see the structural penalty in
Stage 2).
