---

## Stage 4 — Cost, resource & AI-agent analysis

### 4.1 Token & resource accounting

%%token_table%%

GRAPHIFY ingests roughly **%%src_tokens%% tokens** of Skills source as input (≈4 chars/token
heuristic). The three-tier loader's pay-off is stark: loading the **L1 metadata** of all
%%n_skills%% catalog skills costs only **%%l1_tokens%% tokens**, versus **%%full_load_tokens%%
tokens** to naively load every `SKILL.md` body plus its scripts — a **%%saving_pct%%%** reduction.
That is the "context-window funnel" made quantitative: the model can be *aware* of the entire
catalog for the price of a rounding error, and pay for instructions/resources only on demand.

**PPO compute.** Training is intentionally cheap: %%train_iters%% iterations of
%%rollout_steps%%-step rollouts on CPU complete in roughly **1–2 minutes** on a laptop. The
dominant per-step cost is the O(|V|²) modularity recomputation (|V| = %%members%%), not the tiny
MLP forward/backward pass — RL on an architectural graph is bottlenecked by metric evaluation, not
by the neural network.

### 4.2 Special research — GRAPHIFY and AI agents

**The methodical relationship.** GRAPHIFY and an LLM agent are *complementary*, not competing.
GRAPHIFY is a **deterministic** AST tool: it extracts the *ground truth* of what the code provably
does — every call edge it draws is real. An AI agent is **probabilistic**: it infers *intent and
semantics* the AST cannot see (does this PRD requirement map to this module? are these two skills
semantically redundant?). The clean division of labour: **GRAPHIFY produces the evidence layer
(the graph); the agent reasons over it.** In this project the graph is exactly what lets a small RL
agent operate at all — it converts an unbounded codebase into a bounded, numeric MDP state.

**How they help automate the analysis.** The graph is the agent's *context compression*. Instead of
streaming thousands of lines into a context window, you stream a subgraph: the agent (or, here, the
PPO policy) sees only the focal node and its neighbourhood. This is the same mechanism the Skills
loader uses — disclose locally, not globally — applied to reverse engineering.

**When to use which.** Use **GRAPHIFY** for anything that must be exact and repeatable: dependency
extraction, dead-code and cycle detection, metric tracking, coupling/cohesion measurement, and as
the reward signal for an optimiser. Use an **AI agent** for the fuzzy, semantic, one-off judgements:
naming a discovered cluster, explaining *why* two modules are coupled, proposing a refactor in prose,
or labelling an edge "AMBIGUOUS" for human review.

**Limitations.** GRAPHIFY inherits the undecidability of static analysis: dynamic dispatch,
`getattr`, reflection and monkey-patching are invisible to it, so its call graph is a sound-ish but
incomplete approximation (our name-based resolver is a heuristic). The AI agent's limitation is the
mirror image: it does not *know*, it *predicts* — it hallucinates edges, is non-deterministic, and
costs tokens/latency per query. The RL agent specifically is bounded by its action repertoire
(focal join/split/merge) and so plateaus *below* the global Louvain optimum (it captures
%%headroom_pct%%% of the headroom) — a learned local search, not a global solver. The right system
uses each where it is strong: exact graph + measurable reward from GRAPHIFY, semantic glue from the
agent, and a human in the loop for the AMBIGUOUS residue.
