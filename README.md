# create-your-own-ai-war-room
# Harness Engineering, Loop Engineering & the QuantForge War Room

**A technical reference and build prompt covering AEGIS harness evolution, Perceive–Reason–Act–Observe loop architecture, and a RAG-optimized principal-agent build prompt for an autonomous Polymarket signal-mining research system.**

*Primary source: Chen, T. et al. "HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry." arXiv:2606.14249, submitted 12 Jun 2026.*
*Secondary source: "How To Apply Loop Engineering To Quantitative Research."*
*Prepared for: Mises — Clark Tech Ventures, LLC*

---

## Table of Contents

**[Part I — Harness Engineering: HarnessX: Agent Harness Foundry](#part-i--harness-engineering-harnessx-agent-harness-foundry)**
1. [Harness Composition](#1-harness-composition)
2. [Harness Adaptation (AEGIS)](#2-harness-adaptation-aegis)
3. [Harness-Model Co-Evolution](#3-harness-model-co-evolution)
4. [Operational Mirror (RL Pathologies)](#4-operational-mirror-rl-pathologies)
5. [Empirical Validation](#5-empirical-validation)

**[Part II — Loop Engineering: The Perceive–Reason–Act–Observe Cycle](#part-ii--loop-engineering-the-perceivereasonactobserve-cycle)**
6. [Loop Engineering](#6-loop-engineering)

**[Part III — Where Loop Engineering Fits Into Harness Engineering](#part-iii--where-loop-engineering-fits-into-harness-engineering)**
7. [The Synthesis](#7-where-loop-engineering-fits-into-harness-engineering)

**[Part IV — API Keys: Configuring Distinct Models Per Subagent](#part-iv--api-keys-configuring-distinct-models-per-subagent)**
8. [Per-Subagent Model Configuration](#8-api-keys-configuring-distinct-models-per-subagent)

**[Part V — QuantForge War Room: RAG-Optimized Principal Agent Prompt](#part-v--quantforge-war-room-rag-optimized-principal-agent-prompt)**
9. [The Build Prompt](#9-quantforge-war-room-build-prompt)

**[Glossary](#glossary)**

---

## Part I — Harness Engineering: HarnessX: Agent Harness Foundry

## 1. Harness Composition

### Overview

HarnessX's foundational premise is that AI agent performance depends critically on the *runtime harness* — the prompts, tools, memory, and control flow that mediate how a model observes, reasons, and acts. Most harnesses today are hand-crafted and static: every new model or task requires bespoke scaffolding, and the rich execution traces generated along the way are rarely fed back into systematic improvement. Harness Composition is the layer that fixes the *structural* half of this problem — making the harness something that can be built, swapped, and reasoned about programmatically, before any evolution happens.

### Harness as First-Class Object

The harness is formalized as a tuple **H = (M, C)**, where:

- **M** is the model configuration (which model, what sampling parameters)
- **C** is the harness configuration — everything else

Critically, **C** is decomposed into **C = (P, S)**:

- **P** — a hook-indexed list of typed `Processor` objects: a mapping from lifecycle `Hook` → `List[Processor]`
- **S** — a fixed set of orthogonal slot resources (tool registry, tracer, etc.)

This decomposition is what makes the harness "first-class": **C** is independently serializable, comparable, hashable, and substitutable. In practice, this means two harness configurations can be diffed like data structures, stored, versioned, and swapped in or out of an agent run without touching the model itself. This is the precondition for everything that follows — you cannot evolve, audit, or roll back something that isn't a well-defined object to begin with.

### Substitution Algebra

Because the harness is decomposed into typed, hook-indexed processors, harness edits become **algebraic operations** rather than free-text patches. A change is a typed builder operation applied to **H** — add a processor, remove a processor, replace a processor at a given hook, reorder processors within a hook. This is what allows the Evolver (Section 2) to generate edits that are *guaranteed* to be structurally valid, rather than arbitrary code that might not compose correctly with the rest of the harness.

### Typed Processor Primitives

Each behavioral component of the harness is implemented as a `Processor` satisfying a single protocol:

```
async def process(self, event: Event) -> AsyncIterator[Event]
```

Processors consume and yield events of the same type, which guarantees compositionality through sequential application — one processor's output is the next processor's input, and the types line up by construction. Processors attach to one of eight predefined lifecycle `Hook` points, each of which enforces a specific modification contract. For example:

- `task_start` → governs the system prompt
- `before_model` → governs user content immediately before it reaches the model
- `after_model` → governs response content immediately after the model returns it

Several metadata fields constrain how processors compose with one another:

| Field | Purpose |
|---|---|
| `_singleton_group` | Mutual exclusion — only one processor from this group may be active at a hook |
| `_order` | Ordering hint among co-located processors |
| `_after` | Soft dependency — this processor should run after another named processor |

These constraints are what preserve type correctness during automated evolution and are also what make **Variant Isolation** (Section 2) possible — variants can differ in which processors are active at a hook without violating the harness's internal consistency rules.

### 9-Dimensional Taxonomy

The behavioral space of a harness is organized along nine orthogonal dimensions. This taxonomy is the explicit "edit surface" that AEGIS evolves against — every candidate harness edit can be classified as touching one or more of these nine areas, which is what lets the Planner (Section 2) reason about *which* dimension a failure implicates.

| ID | Dimension | What It Governs |
|---|---|---|
| **D1** | Model selection | Which model/provider is used, and under what sampling configuration |
| **D2** | Context assembly | How the prompt, history, and task framing are constructed before reaching the model |
| **D3** | Memory management | Short- and long-term memory: storage, retrieval, compression, decay |
| **D4** | Tool ecosystem | Which tools are available, their schemas, and how tool calls are mediated |
| **D5** | Execution environment | The sandbox, runtime, or environment the agent acts within |
| **D6** | Evaluation and reward | Verifiers, scoring functions, and the reward signal fed back to the agent |
| **D7** | Control and safety | Guardrails, stop conditions, permission gating, rollback logic |
| **D8** | Observability | Logging, tracing, and instrumentation of agent behavior |
| **D9** | Training bridge | The interface that turns execution trajectories into training signal for model updates |

This nine-dimensional structure is what later allows AEGIS's Planner to say, concretely, "this failure cluster implicates D3 (memory) and D6 (evaluation), not D2 (context assembly)" — turning a vague "the agent isn't working well" into a scoped, addressable target.

### Lifecycle Hook Points

The eight predefined `Hook` points (referenced above under Typed Processor Primitives) are the fixed insertion points in the agent's execution lifecycle where processors can attach. They exist specifically so that harness edits are *localized* — a change to `before_model` content assembly cannot silently leak into `after_model` response handling, because the hook contract enforces what kind of modification is legal at that point in the lifecycle. This locality is part of what keeps the substitution algebra well-behaved and what makes automated, LLM-generated edits safe to reason about.

---

## 2. Harness Adaptation (AEGIS)

### Trace-Driven Multi-Agent Evolution

AEGIS (the harness's adaptation engine) is described as an observability-driven, multi-agent evolution engine that frames harness adaptation as a learning problem over symbolic artifacts — prompts, tools, memory, control policies — by establishing an **operational mirror** between symbolic harness evolution and reinforcement learning. The word "trace-driven" is doing real work here: every adaptation decision AEGIS makes is grounded in actual execution traces from prior runs, not abstract reasoning about what *might* help.

The operational mirror formalizes harness evolution as a Markov Decision Process:

- **State** at iteration *t*: sₜ = (Hₜ, Tₜ) — the harness configuration plus the accumulated trace store
- **Action**: a code-level harness edit *a*ₜ ∈ E, a function e: H → H generated by a meta-agent LLM
- **Feedback/Reward**: execution traces ΔTₜ and scalar verifier scores *r*ₜ from running the candidate harness
- **Policy**: the harness-update procedure π_evo, realized by the four-stage pipeline below
- **State Transition**: a deterministic acceptance operator U(Ĥₜ, Tₜ, rₜ) that commits the candidate if it passes all checks — otherwise it's rejected and Hₜ₊₁ = Hₜ. Either way, the trace store accumulates: Tₜ₊₁ = Tₜ ∪ ΔTₜ

This mapping isn't just descriptive — it's *predictive*. Because harness evolution is structurally an RL process, it inherits RL's known pathologies (reward hacking, catastrophic forgetting, under-exploration — see Section 4), and AEGIS's architecture is built specifically to defend against each one.

### 4-Stage Pipeline

The pipeline is driven by a meta-agent and consists of four stages, each one a defense against a specific failure mode.

#### Digester — Trace Compression

The Digester compresses raw execution traces — on the order of 10 million tokens — into structured, task-level summaries of roughly 10,000 tokens. It identifies failure categories and the harness components implicated in each. This compression step exists purely so that the downstream stages can process diagnostic signal within their context limits; without it, the volume of raw trace data would overwhelm any single LLM call.

#### Planner — Adaptation Landscape

The Planner receives the Digester's compressed evidence plus historical edit records and constructs an "adaptation landscape" — identifying failing tasks, the harness components implicated, and **untried edit types**. This last part is the Planner's specific defense against under-exploration: it actively promotes structural changes (swapping a component, adding a processor) alongside the more obvious local prompt edits, so the system doesn't get stuck making the same small adjustment over and over.

#### Evolver — Candidate Generation

The Evolver generates a set of candidate harnesses {Ĥₜ^k}, for k = 1...Kₜ, as typed builder operations on Hₜ — using the substitution algebra from Section 1, which guarantees the edits are structurally valid. Each candidate ships with an explicit **change manifest** describing its intended effect, and the Evolver also provides **smoke tests** for any new code it introduces.

#### Critic — Audit and Gating

The Critic evaluates each candidate against trace evidence specifically looking for **non-local effects** — this is the direct defense against reward hacking, since an edit can look good on the metric it was designed to fix while quietly breaking something elsewhere. The Critic can send at most one revision request back to the Evolver; after that, it must produce a ranked list of candidates regardless of remaining concerns. The Critic's ranked list then feeds the deterministic gate (below) — note that the Critic informs the decision but does not make the final call alone.

### Deterministic Acceptance Gate

After the Critic produces its ranking, candidates pass through a **deterministic gate** — a sequence of hard, code-level checks, not an LLM judgment call:

1. Manifest completeness
2. Configuration normalization
3. Build / smoke tests
4. The **seesaw constraint**

The seesaw constraint is the centerpiece: it prevents regression on previously solved tasks. If a candidate would cause the harness to forget how to handle something it already handled correctly, it is rejected outright, and Hₜ₊₁ = Hₜ — the system simply doesn't move. This is what directly defends against catastrophic forgetting (Section 4).

The design principle behind the whole gate is explicit in the paper: **decouple LLM judgment from final acceptance**. The Critic and Evolver are LLM-driven and can reason, argue, and rank — but the actual commit decision is made by deterministic code that is auditable and cannot be talked out of its own rules.

### Variant Isolation (Ensemble Routing)

For heterogeneous task sets — where different task types genuinely benefit from different harness configurations — a single global harness creates a forced compromise: fixing one cluster of tasks tends to regress another. Variant Isolation solves this by allowing AEGIS to maintain up to *K* harness variants {H_t^(1), ..., H_t^(V_t)}, routing each incoming task to whichever variant has the highest estimated success rate for it.

The key mechanism: **the seesaw constraint is scoped per-variant, not globally.** A locally beneficial edit that would regress a different task cluster is no longer blocked outright — instead, it can be incorporated into a *new* variant that the benefiting task cluster routes to, while the unaffected cluster keeps its existing variant. This prevents the stagnation that a single global harness suffers under heterogeneous load, and — per the empirical results below — also reduces token consumption versus the global approach.

---

## 3. Harness-Model Co-Evolution

### Overview

Harness Composition and AEGIS together can only improve the *scaffolding* around a fixed model. Harness-Model Co-Evolution closes the loop one level further: it interleaves harness evolution with actual model reinforcement learning over a shared replay buffer, with the explicit goal of breaking two separate ceilings — the "scaffolding ceiling" that limits harness-only adaptation, and the "training-signal ceiling" that limits model-only RL.

The co-evolution iteration runs as follows:

1. Run the agent (Mₜ, Hₜ) to generate trajectories τᵢ
2. Verify each trajectory for a scalar reward *r*ᵢ
3. Append τᵢ, along with the harness version that generated it, to a fixed-capacity replay buffer **B**
4. AEGIS updates Hₜ → Hₜ₊₁ using traces drawn from **B**
5. Cache token-level log-probabilities π_θ_old(τᵢ) from the current model Mₜ
6. Update Mₜ → Mₜ₊₁ via Cross-Harness GRPO using **B**

### Shared Replay Buffer

The replay buffer **B** is the structural link between the two optimization processes. It stores trajectories *and* the harness version that produced each one, which is precisely what makes Cross-Harness GRPO possible — without that pairing, you couldn't later compare how different harness versions performed on the same underlying task.

### Cross-Harness GRPO

Standard Group Relative Policy Optimization groups trajectories by task and trains the model to prefer higher-reward trajectories within that group. **Cross-Harness GRPO** extends this by grouping trajectories by task identifier *regardless of which harness or model version produced them*:

Gₓ = { τᵢ ∈ B | task(τᵢ) = x }

This allows the model to learn from **inter-strategy reward contrasts** — if an evolved harness solved a task that an earlier harness failed on, both trajectories land in the same group, and the model can learn the underlying reasoning pattern that led to success, not just "follow whatever the current harness says."

The group-relative advantage is:

Â(τᵢ) = (rᵢ − μ(Gₓ)) / (σ(Gₓ) + ε)

And the model is trained to maximize the clipped, KL-regularized GRPO objective:

J_GRPO(θ) = E[ min( ρᵢ(θ)·Â(τᵢ), clip(ρᵢ(θ), 1−ε_c, 1+ε_c)·Â(τᵢ) ) − β·D_KL(π_θ ‖ π_ref) ]

where ρᵢ(θ) = π_θ(τᵢ|x) / π_θ_old(τᵢ|x) is the importance-sampling ratio, ε_c is the clipping threshold, and the KL term regularizes divergence from a fixed reference policy.

### Task-Level Alignment

The grouping in Cross-Harness GRPO is explicitly **task-level, not action-level** — trajectories are compared based on whether they solved the same underlying task, not on matching individual low-level actions across harness versions (which may differ structurally, e.g., different tool sequences, different memory access patterns). This is what allows trajectories from structurally different harnesses to be meaningfully compared at all.

### Off-Policy Training Optimization

Because the trajectories used for GRPO training were originally generated for harness evolution (not specifically collected for model training), this is fundamentally an **off-policy** training setup — the data was generated under π_θ_old, not the current policy π_θ. The importance-sampling ratio ρᵢ(θ) in the GRPO objective is what corrects for this. The practical payoff: **replay reuse at no added rollout cost** — model improvement piggybacks on rollouts that were already being generated for harness evolution, making the co-evolution loop economical rather than requiring a separate, dedicated round of model-training rollouts.

---

## 4. Operational Mirror (RL Pathologies)

The operational mirror (Section 2) predicts that because harness evolution is structurally an RL process, it will exhibit RL's classic failure modes — and the paper confirms this empirically (Section 6.6 of the source paper). Each pathology has a corresponding architectural defense built into AEGIS.

### Reward Hacking → Critic Defense

**The pathology:** an edit improves the metric being directly optimized while degrading something the metric doesn't capture — the symbolic-space analog of an RL policy exploiting a misspecified reward function.

**The defense:** the Critic stage exists specifically to catch this. It evaluates each candidate against trace evidence looking for non-local effects — i.e., does this edit's apparent improvement on the targeted failure cluster come at the cost of something elsewhere that wasn't being measured. The paper's failure analysis includes a documented case (GAIA, Sonnet 4.6, evolution round 10) confirming this pathology occurs in practice and that the Critic's review process is what catches it.

### Catastrophic Forgetting → Seesaw Constraint

**The pathology:** a harness edit that helps on the currently-targeted failure cluster causes regression on tasks the harness was already solving correctly — the symbolic-space analog of a model losing previously learned capability during continued training.

**The defense:** the seesaw constraint, enforced at the deterministic acceptance gate, rejects any candidate that regresses previously-passing scenarios. On heterogeneous benchmarks this pathology is especially visible under a single global harness — the paper documents GAIA with GPT-5.4 stagnating at 0.0% gain under global (non-variant) evolution, with a final-peak gap of −24.3%, which is precisely the seesaw conflict made visible. Variant Isolation (Section 2) is the structural fix: scoping the seesaw constraint per-variant lets locally-beneficial-but-globally-regressive edits become new variants instead of being blocked outright.

### Under-exploration → Planner Hypotheses

**The pathology:** the system gets stuck making the same category of small, local edits (e.g., repeated prompt tweaks) and never tries a structurally different approach that might actually address the root cause — the symbolic-space analog of an RL policy collapsing onto a narrow region of action space and failing to explore.

**The defense:** the Planner is explicitly tasked with constructing an adaptation landscape that surfaces **untried edit types**, not just the most obvious next local tweak. By promoting structural changes alongside incremental ones, the Planner keeps the search space open rather than letting the Evolver default to the path of least resistance.

### Summary

| Pathology | RL Analog | AEGIS Defense | Stage Responsible |
|---|---|---|---|
| Reward hacking | Reward-function exploitation | Non-local effect audit | Critic |
| Catastrophic forgetting | Loss of prior capability during training | Seesaw constraint | Deterministic Acceptance Gate (+ Variant Isolation) |
| Under-exploration | Policy collapse onto narrow action space | Untried edit type promotion | Planner |

This is the paper's central architectural claim: by recognizing harness evolution *as* an RL process, the failure modes become predictable in advance, which means defenses can be built into the architecture from the start rather than discovered through trial and error in production.

---

## 5. Empirical Validation

### Setup

HarnessX was evaluated across **five benchmarks** — ALFWorld, GAIA, WebShop, τ³-Bench, and SWE-bench Verified — and **three task-agent model families**: Claude Sonnet 4.6, GPT-5.4, and Qwen3.5-9B, run over up to 15 evolution rounds.

### +14.5% Average Success Gain

Across 15 model–benchmark configurations, harness evolution produced an **average gain of +14.5%**, with individual configuration gains as high as **+44.0%**.

### Inverse Scaling Effect

Gains were **largest for weaker baseline models** — the paper highlights Qwen3.5-9B on ALFWorld gaining the full +44.0%. This is described as an inverse-scaling pattern: evolved harnesses are most valuable precisely where a weaker model cannot self-correct its own behavioral gaps through better reasoning alone. In other words, harness evolution is not a tax that only matters at the margins for strong models — it's a complementary lever that does disproportionately more work for capability-limited agents, suggesting harness quality and model capability are at least partially substitutable.

### Benchmarks

| Benchmark | Domain |
|---|---|
| **ALFWorld** | Embodied, text-based household task simulation |
| **GAIA** | General AI assistant tasks requiring real-world reasoning, tool use, and multi-step problem solving |
| **WebShop** | Web-based shopping/navigation agent tasks |
| **τ³-Bench (tau3-Bench)** | Heterogeneous, domain-structured tasks (e.g., telecom) — used in the paper to illustrate evolution-strategy comparisons between global and variant-isolated harnesses |
| **SWE-bench Verified** | Real-world software engineering / code-fix tasks |

### Additional Findings Worth Noting

- **Evolution strategy comparison:** On heterogeneous tasks like GAIA, single global-harness evolution stagnates or degrades due to catastrophic forgetting; Ensemble Routing (Variant Isolation) resolved this, achieving **+13.6% gain** with stable, non-degrading trajectories, while also reducing token consumption relative to the global approach.
- **Meta-agent effectiveness:** AEGIS was compared against a single-agent evolver (Claude Code SDK) using the same meta-agent (Opus 4.6) and infrastructure. Accuracy was comparable, but AEGIS was roughly **14% more token-efficient**, attributable to the Digester's trace-compression stage.
- **Co-evolution gain:** Interleaving Cross-Harness GRPO with harness evolution produced an additional **+4.7% gain** over harness-only evolution, with benchmark-specific breakdowns of **+4.3% on GAIA** and **+5.0% on WebShop** for Qwen3.5-9B — direct evidence of breaking the scaffolding ceiling described in Section 3.
- **Failure analysis:** All three predicted RL pathologies (reward hacking, catastrophic forgetting, under-exploration) were empirically confirmed in execution traces, validating both the operational mirror framing and the specific architectural defenses built to counter each one.

---

## Part II — Loop Engineering: The Perceive–Reason–Act–Observe Cycle

*(Source: "How To Apply Loop Engineering To Quantitative Research")*

## 6. Loop Engineering

### Overview

Loop Engineering is presented as the discipline that follows single-shot prompting: rather than asking an LLM for an answer once, you design a system that **acts, observes the result, decides what to do next, and repeats until a goal is genuinely met.** The framing shift is explicit — you stop being the person who writes the output (e.g., factor code) and become the person who designs the system that writes, tests, and iterates on that output. Leverage moves from prompt quality to loop architecture.

### The Core Cycle: Perceive → Reason → Act → Observe

This four-stage cycle traces back to the ReAct pattern (Yao et al., 2023) — reasoning and acting interleaved so the agent can think about *why* an action failed before retrying, rather than blindly retrying. For quant research specifically, the stages map as:

| Stage | What It Does |
|---|---|
| **Perceive** | Ingest market data, factor library, prior backtest results |
| **Reason** | Generate hypothesis; decide which factor type to explore |
| **Act** | Write factor code, run backtest, compute IC/ICIR |
| **Observe** | Evaluate metrics, extract failure mode, update memory |

The loop continues until explicit termination criteria are met — e.g., ICIR > 0.5, half-life > 30 days, and IC stability — rather than running once and stopping.

### The Three Nested Loop Types

Quant research loop architecture is described as needing three loops operating at different timescales, nested inside one another:

**Outer Loop (Strategy level)** — runs until a target number of approved factors is reached. Manages domain rotation and memory consolidation. Timescale: hours to days.

**Inner Loop (Factor level)** — runs until one factor is approved or the max debug-attempt count is exceeded. Handles generate → test → debug → approve/reject. Timescale: minutes.

**Micro Loop (Code level)** — runs until generated code executes without errors, capped at a small number of attempts (e.g., 3). Catches syntax errors, missing columns, type mismatches. Timescale: seconds.

Each loop has its own termination condition and feedback signal — this nesting is described as the key architectural insight, since conflating timescales (e.g., letting code-level debugging block strategy-level progress indefinitely) is a primary source of fragile loop designs.

### Implementation Detail: `LoopState`

A shared, explicit state object is passed between all loop iterations — described as "the environment the agent perceives each cycle." The critical design principle stated in the source material: **all state is explicit and inspectable, with no hidden side effects.** `LoopState` tracks:

- What has been tried (`attempted_factors`)
- What was approved / what failed (`approved_factors`, `failed_factors`)
- What was learned (`failure_patterns`, `success_patterns`)
- Current iteration context (`current_hypothesis`, `current_code`, `current_metrics`)
- Loop control (`iteration`, `max_iterations`, `target_approved`)
- Termination signals (`should_stop`, `stop_reason`)

### The Stop Hook

Described as "the most critical part of loop engineering that most implementations miss." The core problem it solves: *an LLM will stop when it thinks the task is done — not when the task is actually done.* The Stop Hook intercepts every termination attempt and validates it against hard, numeric criteria before allowing exit. If criteria aren't met, the task prompt is re-injected and the loop continues. **The agent cannot self-terminate.**

For the quant use case, the Stop Hook validates three criteria before allowing the outer loop to stop:

1. **Enough approved factors** — count must meet `min_approved`
2. **Quality bar on every approved factor** — each must individually clear `min_icir` and `min_halflife`
3. **Factor diversity** — pairwise correlation between all approved factors must stay under `max_correlation_between_factors`; correlated pairs trigger remediation (replace, don't just accept)

The source material is explicit that the agent's own confidence about quality is irrelevant — only the Stop Hook's deterministic checks decide whether the loop is actually finished.

### Loop vs. Chain vs. Single-Shot — Reported Results

| Architecture | Factor Hit Rate | Avg ICIR | Avg Half-life | Factors/Day |
|---|---|---|---|---|
| Single-shot prompt | 12% | 0.28 | 14 days | 50 |
| Chain (A→B→C) | 28% | 0.38 | 21 days | 120 |
| Inner loop only | 41% | 0.44 | 28 days | 180 |
| Full 3-tier loop | 61% | 0.57 | 45+ days | 200+ |
| Full loop + Stop Hook | 61% | 0.61 | 52 days | 200+ |

The Stop Hook's measured contribution is subtle but real: hit rate doesn't change, but it forces the *replacement* of borderline-passing factors (e.g., ICIR 0.51, 31-day half-life) with genuinely strong ones, raising the average quality floor without raising the discovery rate.

### Common Loop Engineering Failures

**The Confidence Hallucination** — an LLM's self-reported quality estimate in the Reason stage (e.g., "I expect ICIR ≈ 0.08") should never be trusted over what's actually measured in the Observe stage. Observe is the source of truth; Reason's estimates are not.

**Context Overflow** — long-running outer loops fill the conversation history with old failures, and by iteration 30 the agent may start repeating mistakes it already made. The stated fix: trim conversational history to a recent window (e.g., last 10 messages) at each outer-loop iteration; `LoopState` carries long-term memory, conversation history only needs to carry short-term context.

**Memory Poisoning** — if a bad result caused by a data error (not a genuine signal failure) gets written into `failure_patterns`, the agent will permanently avoid an entire valid factor class. The fix stated: validate every rejection reason before writing it to memory — execution errors specifically should never be recorded as failure patterns, since they reflect a code bug, not a disproven hypothesis.

**Tight Micro Loop Infinite Loops** — an agent that can't produce working code for a given hypothesis will otherwise cycle forever. The fix: a hard cap on debug attempts (e.g., 3); if code still doesn't run, the hypothesis is skipped entirely rather than blocking the outer loop.

**Missing Termination Semantics** — "find 10 factors" is not a sufficient termination condition; "find 10 factors with ICIR > 0.5, half-life > 30 days, and pairwise correlation < 0.6" is. Vague termination criteria cause loops to either run forever or exit too early on weak results.

---

## Part III — Where Loop Engineering Fits Into Harness Engineering

## 7. Where Loop Engineering Fits Into Harness Engineering

These two frameworks operate at **different layers** of the same overall system, not as competing approaches.

### The Layering

**Loop Engineering is a runtime control-flow pattern** — something an agent *does* while executing a task. **The HarnessX harness is the infrastructure the agent runs inside of** — the prompts, tools, memory, hooks, and lifecycle that make that control flow possible in the first place. The Perceive→Reason→Act→Observe cycle is not a tenth dimension alongside HarnessX's nine — it is *assembled out of* several of those dimensions when it runs:

| Loop Stage | Harness Dimension(s) It Draws On |
|---|---|
| Perceive | D2 — Context assembly |
| Reason | D1 — Model selection, D2 — Context assembly |
| Act | D4 — Tool ecosystem, D7 — Control and safety |
| Observe | D6 — Evaluation and reward |
| Stop Hook | D7 — Control and safety |
| `LoopState` memory | D3 — Memory management |

In short: **Loop Engineering is the application layer; Harness Engineering is the substrate layer it runs on.** A well-engineered loop is one instance of behavior the harness makes possible; a well-engineered harness is what lets many different loops be assembled, swapped, and improved without rebuilding everything from scratch each time.

### The Direct Structural Parallel: Stop Hook ≈ Deterministic Acceptance Gate

This is the clearest point of contact between the two frameworks. Both encode the identical design principle in different words: **decouple LLM judgment from the final accept/reject decision.**

- The Stop Hook prevents an agent from self-terminating a loop based on its own assessment that the work is "good enough" — it must pass hard, numeric, code-level checks.
- The AEGIS Acceptance Gate prevents a harness edit from deploying based on the Critic's LLM-driven assessment alone — it must pass hard, sequential, code-level checks, especially the seesaw constraint.

The difference is **scope**, not principle. The Stop Hook gates the exit condition of a single inner loop (is this one batch of factors good enough to stop mining). The AEGIS gate operates one level up — it gates whether a *change to the harness itself* gets committed at all. Mapped onto the three-tier nested loop structure from Section 6:

| Quant Loop Tier | AEGIS Equivalent |
|---|---|
| Micro loop (debug code, ≤3 attempts) | Evolver's smoke-test / build-check cycle |
| Inner loop (generate → test → debug → approve/reject one factor) | Evolver → smoke test → Critic, scoped to a single candidate |
| Outer loop (mine until target reached, with memory consolidation) | The full AEGIS round: Digester → Planner → Evolver → Critic → Gate |

The outer loop's `_update_memory()` function — writing outcomes into `failure_patterns` / `success_patterns` — is doing primitive Digester-plus-Planner work already, fused into a single un-typed function. It just lacks a separate audit stage and lacks variant isolation, which leaves it exposed to exactly the pathologies AEGIS's architecture exists to defend against.

### Where the Loop Engineering Article's Design Is Missing AEGIS's Defenses

This matters concretely for anyone building a mining-style outer loop (e.g., factor search, or by extension, trading-signal search) that is eventually meant to influence something live:

**No Critic stage.** The loop goes straight from Observe to memory update with no adversarial second pass asking whether a passing result hides a non-local problem — e.g., survivorship bias in the backtest window, or unflagged correlation with an already-approved factor that the correlation check (which only runs at the end of a batch) won't catch until many factors deep. This is precisely the gap AEGIS's Critic stage closes.

**No seesaw constraint across loop runs.** The Stop Hook's correlation check operates *within* the current run's approved set. Nothing in the described architecture prevents a later outer-loop iteration from approving something that quietly degrades the *combined* live portfolio in a way a single-factor IC/ICIR test wouldn't surface. AEGIS's seesaw constraint — never regress previously-passing scenarios, enforced at the system level — is the harder, more general version of this same idea.

**Memory poisoning is flagged but only partially solved.** The source material names this failure mode explicitly and proposes a fix ("validate every rejected factor's rejection reason before writing to memory"), but that fix is a manual discipline rather than an enforced architectural gate. AEGIS's Digester→Planner split formalizes this same concern: the Digester's entire job is to separate genuine failure signal from noise *before* anything reaches long-term memory, rather than trusting a raw feedback string directly.

### The Practical Synthesis

**Loop Engineering supplies the inner mechanics** — how to structure a single self-correcting cycle, how to nest timescales correctly, how to prevent premature exit via a Stop Hook, how to avoid the specific implementation failure modes (confidence hallucination, context overflow, memory poisoning, runaway micro-loops, vague termination).

**Harness Engineering (via AEGIS) supplies the governance layer** that should wrap around any such loop before its outputs are trusted to change something consequential — an additional audit stage (Critic) beyond simple metric-passing, a system-level non-regression guarantee (seesaw constraint) beyond within-batch diversity checks, and a formal separation between *compressing raw signal* (Digester) and *deciding what to do about it* (Planner), rather than fusing both into a single memory-update step.

The two are complementary rather than redundant: use loop-engineering patterns to build the individual generate-test-retry cycles, and wrap AEGIS-style gating around anything in that loop that is allowed to change what's live.

---

## Part IV — API Keys: Configuring Distinct Models Per Subagent

## 8. API Keys: Configuring Distinct Models Per Subagent

Each subagent's LLM call is simply an HTTP request to a provider's API with a model string and a key. Nothing forces every subagent to use the same model — the model is chosen **per call site**, not globally. This maps directly onto the harness taxonomy: **D1 (Model selection)** treats model choice as a per-processor configuration value, not a system-wide constant. Some roles (e.g. a Critic doing adversarial audit) warrant a stronger or different model than others (e.g. a cheap, fast model handling the Act-stage micro-loop's code-fix retries).

### Pattern 1 — Same Provider, Different Models Per Role

The simplest and most common pattern. One API key covers every subagent since it's the same provider; only the `model` parameter changes per call.

```python
# config/agent_models.py
AGENT_MODELS = {
    "digester": "claude-haiku-4-5-20251001",   # cheap, high-volume compression
    "planner":  "claude-sonnet-4-6",            # needs real reasoning
    "evolver":  "claude-sonnet-4-6",
    "critic":   "claude-opus-4-7",                # highest-stakes audit role
}

def call_agent(role: str, prompt: str):
    model = AGENT_MODELS[role]
    return client.messages.create(
        model=model, max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )
```

### Pattern 2 — Different Providers Per Role

Useful if you want Claude handling reasoning-heavy stages while a different vendor handles cheap, high-volume work — or if you want a model like Grok in the loop as a literal API call rather than just a subagent persona.

```python
import os
from anthropic import Anthropic

clients = {
    "anthropic": Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]),
    # "xai": XAIClient(api_key=os.environ["XAI_API_KEY"]),   # if added
}

AGENT_MODELS = {
    "critic": ("anthropic", "claude-opus-4-7"),
    "ground_truth": ("xai", "grok-4"),
}

def call_agent(role: str, prompt: str):
    provider, model = AGENT_MODELS[role]
    return clients[provider].messages.create(
        model=model, max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )
```

### Pattern 3 — Separate Keys Per Role for Cost Isolation

Functionally identical to Pattern 1, but provisions a distinct API key per subagent role (even on the same provider) purely for cost and rate-limit attribution in the provider's usage dashboard — e.g. `ANTHROPIC_API_KEY_CRITIC`, `ANTHROPIC_API_KEY_EVOLVER`. Worth doing if you're watching token spend per AEGIS pipeline stage, given the Digester's compression economics are central to HarnessX's reported ~14% token-efficiency gain over single-agent evolution.

### Where This Plugs Into the QuantForge Build

The D1 harness dimension in the build prompt below is exactly this mechanism: the Digester, Planner, Evolver, and Critic processors are each free to declare a different `M` (model configuration) even though they are all part of the same harness `H`. A typical allocation: a fast/cheap model for the Loop Engine's micro-loop code-fix cycle, a stronger reasoning model for the Planner and Critic, and the strongest available model reserved specifically for the AEGIS Critic's non-local-effect audit — since that is the single stage standing between a harness edit and a regression slipping through undetected.

---

## Part V — QuantForge War Room: RAG-Optimized Principal Agent Prompt

## 9. QuantForge War Room Build Prompt

The following is the complete build prompt to be given directly to a principal agent (e.g. Claude Code, or a Claude subagent acting as principal) tasked with designing and building QuantForge: a standalone quant R&D war room that applies Harness Engineering (AEGIS) and Loop Engineering to Polymarket signal/factor mining. It is reproduced verbatim below for direct copy-paste use.

```text
MISSION: Design and build a brand-new, standalone war room -- "QuantForge"
-- a personal quant R&D system that applies AI Harness Engineering (AEGIS)
and Loop Engineering to Polymarket signal/factor mining. This is built
from scratch, separate from the existing ai-war-room/MisesV23 trading
infrastructure. It does not touch the live Ireland VM, the V23/V24 bot,
or any live deploy pipeline. Its sole output is validated signal/factor
candidates that a human (me) reviews before anything migrates toward
live trading consideration.

You are the principal agent for this build. Read everything in the
CONTEXT LOAD ORDER before proposing architecture. Do not write code
before the phasing plan is approved.

====================================================================
THE CORE ARCHITECTURAL PRINCIPLE (do not deviate from this layering)
====================================================================

Harness Engineering and Loop Engineering operate at different layers.
Do not conflate them into one undifferentiated system.

  LOOP ENGINEERING = the application layer.
    A repeating Perceive -> Reason -> Act -> Observe cycle that mines
    individual signal/factor candidates. This is what runs MOST OFTEN
    -- many loop iterations per harness generation.

  HARNESS ENGINEERING (AEGIS) = the substrate layer the loop runs inside.
    The harness is the scaffolding around the loop itself: which model
    is used, how context is assembled, what memory the loop draws on,
    what tools it has access to, what counts as a passing signal, and
    what hard safety/control rules apply. AEGIS evolves THIS layer
    over time based on traces produced by many loop runs. This runs
    LESS OFTEN -- one harness-evolution round per N loop generations.

  THE RELATIONSHIP:
    The Loop Engine's Perceive/Reason/Act/Observe stages are themselves
    assembled out of harness processors:
      Perceive  -> harness D2 (context assembly)
      Reason    -> harness D1 (model selection) + D2 (context assembly)
      Act       -> harness D4 (tool ecosystem) + D7 (control and safety)
      Observe   -> harness D6 (evaluation and reward)
      Stop Hook -> harness D7 (control and safety)
      LoopState -> harness D3 (memory management)

    AEGIS does not replace the loop. AEGIS watches the loop's traces
    across many runs and evolves the HARNESS the loop runs inside --
    e.g. AEGIS might decide the Reason stage's context assembly is
    systematically missing a signal class, and evolve a new context
    processor. The loop itself keeps mining inside whatever harness
    AEGIS has currently approved.

====================================================================
CONTEXT LOAD ORDER (read all before proposing anything)
====================================================================

This is a greenfield build, so there is no existing CLAUDE.md to read.
Instead, ground yourself in these reference materials and existing
domain knowledge before designing anything:

1. The HarnessX paper's architecture (harness as first-class object H=(M,C);
   substitution algebra; typed processor primitives; 9-dimensional
   taxonomy D1-D9; 8 lifecycle hook points)
2. The AEGIS 4-stage pipeline (Digester, Planner, Evolver, Critic) and
   the deterministic acceptance gate with the seesaw constraint
3. The Loop Engineering three-tier nesting (outer/inner/micro loops),
   LoopState design, and Stop Hook pattern
4. POLYMARKET_ORDERBOOK_PRIMITIVES knowledge -- market/token/condition
   mapping, fees, order types, oracle resolution mechanics (pull this
   from prior session knowledge / ask me for the anchor doc if you
   need the formal version)
5. RISK_BANKROLL_KELLY constraints -- Kelly criterion sizing rules
   (pull from prior session knowledge / ask me for the anchor doc)
6. My prior strategy research: the gabagool22 reverse-engineering
   work, the "flip" strategy (100% win rate above $0.94 recovery
   threshold), the five-microsignal stack (oracle_norm, sweep_vel,
   book_imbal, vpin, roc) with composite Kelly scoring -- ask me to
   supply specifics on any of these if you need them for calibration

Confirm your understanding of each before proceeding to architecture.

====================================================================
WHAT YOU ARE BUILDING -- COMPONENT BY COMPONENT
====================================================================

--------------------------------------------------------------------
LAYER 0: REPOSITORY AND STATE SCAFFOLDING
--------------------------------------------------------------------
Stand up a new repo: quantforge-war-room (location TBD -- propose
Hetzner as the dev/research box, consistent with existing infra
patterns, but this is YOUR call to make and justify).

Required directory structure (propose exact paths, this is a
starting skeleton not a mandate):
  /harness/              -- versioned harness configs (H = (M, C))
  /loop-engine/          -- Perceive/Reason/Act/Observe implementation
  /aegis/                -- Digester, Planner, Evolver, Critic agents
  /traces/                -- raw execution trace store (loop outputs)
  /digests/               -- Digester output artifacts
  /candidates/            -- Evolver candidate harness edits + manifests
  /replay-buffer/         -- trajectory store with harness-version tags
  /state/                 -- LoopState persistence, session ledger
  /anchors/               -- sacred constraints (see below)
  /handoff/               -- timestamped session handoffs (mirror
                              existing war room pattern -- this has
                              proven itself, reuse it)

--------------------------------------------------------------------
LAYER 1: HARNESS COMPOSITION (the substrate)
--------------------------------------------------------------------
Design the harness as a first-class object: H = (M, C), C = (P, S)
  M = model configuration (which Claude model, sampling params)
  P = hook-indexed list of typed Processor objects
  S = slot resources (tool registry, tracer, etc.)

Define the 8 lifecycle hooks for THIS domain specifically:
  - task_start            -> governs the research-session system prompt
  - before_reason         -> governs context fed into hypothesis generation
  - after_reason           -> governs the raw hypothesis before it's acted on
  - before_act             -> governs code/query generation input
  - after_act               -> governs generated factor code before execution
  - before_observe         -> governs raw backtest output before scoring
  - after_observe           -> governs the scored result before memory write
  - session_end             -> governs handoff/digest generation

Map the 9-dimensional taxonomy (D1-D9) to THIS domain concretely:
  D1 Model selection         -- which Claude model for Reason vs Act
                                (these may differ -- e.g. cheaper model
                                for Act, stronger model for Reason)
  D2 Context assembly         -- what market data, prior digests, and
                                failure/success patterns get loaded
                                into Perceive
  D3 Memory management         -- LoopState + replay buffer + digest
                                archive retention/decay policy
  D4 Tool ecosystem             -- backtest engine, Polymarket historical
                                data access, orderbook primitive library
  D5 Execution environment       -- sandboxed Python/Rust execution for
                                factor code (must be isolated from any
                                live trading system)
  D6 Evaluation and reward        -- the verifier: IC/ICIR computation,
                                half-life, Polymarket-specific metrics
                                (resolution accuracy, edge vs implied
                                probability, not just IC -- propose the
                                right metric set, standard quant IC/ICIR
                                may not directly transfer to binary
                                event markets, flag this explicitly)
  D7 Control and safety            -- Stop Hook, max iteration caps,
                                the deterministic acceptance gate,
                                hard firewall against this system ever
                                writing to live trading infrastructure
  D8 Observability                   -- trace logging, digest generation,
                                session ledger
  D9 Training bridge                   -- NOT IN SCOPE for v1 (no model
                                weight training planned). Stub this
                                dimension but do not build it. Flag
                                if you think it should be in scope.

Implement the substitution algebra as typed builder operations
(add/remove/replace/reorder processor at hook) so AEGIS edits are
structurally guaranteed valid -- no free-text patches to the harness.

--------------------------------------------------------------------
LAYER 2: THE LOOP ENGINE (mines inside the harness)
--------------------------------------------------------------------
Implement the three-tier nested loop, Polymarket-specific:

  MICRO LOOP (code level, <=3 attempts, seconds timescale)
    Generate/fix factor code -> execute in sandbox -> catch syntax/
    type errors -> fix or skip hypothesis after 3 failures. Hard cap,
    no exceptions -- this protects the inner loop from stalling.

  INNER LOOP (signal level, minutes timescale)
    Generate hypothesis -> micro loop for executable code -> run
    backtest against historical Polymarket data -> score via D6
    verifier -> approve/reject. Max attempts before moving to next
    hypothesis: propose a number and justify it.

  OUTER LOOP (strategy level, hours/days timescale)
    Runs until target_approved signals reached. Domain rotation
    across: oracle-resolution timing signals, orderbook microstructure
    (sweep velocity, book imbalance, VPIN-analogs), cross-market
    arbitrage signals, resolution-source lag signals. Propose the
    full domain rotation list -- the above is a starting point drawn
    from my prior research, not exhaustive.

LoopState design (explicit, inspectable, no hidden side effects):
  attempted_signals, approved_signals, failed_signals,
  failure_patterns, success_patterns,
  current_hypothesis, current_code, current_metrics,
  iteration, max_iterations, target_approved,
  should_stop, stop_reason

Stop Hook -- define the hard, numeric, non-negotiable criteria.
Propose specifics, but at minimum it must check:
  1. Enough approved signals (count threshold)
  2. EVERY approved signal individually clears the quality bar
     (not just the average -- this is the "no marginal signals
     slip through" rule from the loop engineering report)
  3. Pairwise correlation between approved signals stays under
     a max threshold (signal diversity -- don't approve 5
     near-duplicate signals)
  4. Out-of-sample validation on a held-out time window -- propose
     the split methodology for Polymarket's resolution-based data

The agent CANNOT self-terminate the outer loop. Every exit attempt
passes through the Stop Hook. This is non-negotiable.

Defend explicitly against the five failure modes from the loop
engineering report -- build the defense INTO the architecture,
don't just document it as a risk:
  - Confidence Hallucination: Observe stage's measured metrics are
    the only source of truth; Reason stage's self-reported quality
    estimates are never trusted or logged as if they were measured
  - Context Overflow: trim Reason-stage conversation history to a
    bounded recent window per outer-loop iteration; LoopState carries
    long-term memory, not raw conversation history
  - Memory Poisoning: a rejection reason must be classified as
    EXECUTION_ERROR vs GENUINE_SIGNAL_FAILURE before it's written
    to failure_patterns. Execution errors never enter failure_patterns
  - Runaway Micro Loop: hard 3-attempt cap, already specified above
  - Missing Termination Semantics: target_approved alone is never
    sufficient -- it must always be paired with the quality and
    diversity criteria in the Stop Hook

--------------------------------------------------------------------
LAYER 3: AEGIS (evolves the harness, watches the loop)
--------------------------------------------------------------------
AEGIS does not mine signals. AEGIS watches what the Loop Engine
produces across many outer-loop runs and evolves the HARNESS itself.
Trigger AEGIS after every N outer-loop completions (propose N).

DIGESTER
  Reads raw traces from /traces/ (all loop iterations since last
  AEGIS round -- this could be substantial volume, compress
  aggressively per the HarnessX paper's ~10M token -> ~10K token ratio
  as a rough target). Produces a structured digest: failure clusters
  by signal domain, which harness dimension (D1-D9) each cluster
  implicates, fill/reject patterns in the loop's own approve/reject
  decisions. Output to /digests/.

PLANNER
  Reads the digest + last 5 digests for historical bias + the
  replay buffer. Produces an adaptation-landscape artifact: what's
  failing, which harness dimension is implicated, and -- critically --
  at least one UNTRIED STRUCTURAL edit per round (not just "tune the
  Reason prompt again"). Example structural edits this domain might
  need: swap the verifier's IC computation for a Polymarket-specific
  resolution-accuracy metric, add a new D4 tool for cross-market
  order book correlation, restructure D3 memory to retain failed
  hypotheses longer before allowing retry.

EVOLVER
  Generates harness edit candidates as typed builder operations
  (per the substitution algebra in Layer 1). Each candidate ships
  with a change-manifest.md (what changed, which failure cluster it
  targets, expected effect) and smoke tests. Up to 3 candidates per
  round, ranked by expected impact.

CRITIC
  Audits each candidate against trace evidence for non-local effects
  -- does this harness change risk degrading a signal domain that
  WASN'T the target. One revision request back to Evolver max, then
  produces a ranked list regardless.

DETERMINISTIC ACCEPTANCE GATE
  Hard, code-level, non-LLM checks before any harness edit commits:
  1. Manifest completeness
  2. Build/smoke tests pass
  3. SEESAW CONSTRAINT: re-run the new candidate harness against the
     last 20 outer-loop runs' worth of historical scenarios. If
     approved-signal quality regresses on ANY previously-passing
     scenario, REJECT. No exceptions, no LLM override.
  4. Hard firewall check: verify the candidate harness contains zero
     write-paths to live trading infrastructure (no API keys, no
     wallet access, no path to the existing ai-war-room or Ireland VM)

VARIANT ISOLATION (build this from the start, don't defer it --
Polymarket signal domains are genuinely heterogeneous)
  Maintain separate harness variants per signal domain at minimum:
    Variant A: Oracle-resolution-timing signals
    Variant B: Orderbook microstructure signals
    Variant C: Cross-market arbitrage signals
  Seesaw constraint is scoped PER VARIANT. An edit that helps
  Variant A but would regress Variant C becomes a new variant
  fork, not a blocked edit. Propose the full variant routing logic.

====================================================================
HARD CONSTRAINTS (never violate, regardless of phase)
====================================================================

- THIS SYSTEM NEVER TOUCHES LIVE TRADING INFRASTRUCTURE. No write
  access to the existing ai-war-room, no SSH to the Ireland VM, no
  wallet keys, no live order placement of any kind. Its only output
  is research artifacts a human reviews.
- Every approved signal candidate requires explicit human (my)
  sign-off before ANY consideration of migrating it toward live
  research -- there is no auto-promotion path, full stop.
- D9 (training bridge) is out of scope for v1 -- no model weight
  updates. Flag clearly if you believe this should change later.
- Execution sandbox (D5) must be fully isolated -- no network access
  beyond historical data sources, no filesystem access outside
  its own working directory.
- The Stop Hook's criteria are never softened by the agent itself --
  only I can change Stop Hook thresholds, and only via explicit
  instruction, never via the loop's own reasoning.
- The seesaw constraint at the AEGIS gate is never bypassed except
  by my explicit written override, logged to the session ledger
  with a reason.
- All Polymarket domain knowledge (orderbook primitives, fee
  structures, resolution mechanics) must be verified against
  current platform mechanics, not assumed from memory -- flag any
  assumption you're making so I can confirm or correct it.

====================================================================
PHASING (you own the sequencing -- this is explicitly delegated)
====================================================================

You sequence this yourself. Suggested shape (not mandatory -- argue
for a different order if you think it's better, but justify it):

  Phase 1: Repo scaffolding + harness skeleton (Layer 0 + Layer 1,
           no AEGIS yet, no Loop Engine yet -- just prove H=(M,C)
           is well-defined and serializable)
  Phase 2: Loop Engine micro + inner loop only (prove a single
           hypothesis can go from idea -> code -> backtest -> score)
  Phase 3: Outer loop + Stop Hook + LoopState persistence
  Phase 4: Digester + Planner only (AEGIS observes but doesn't
           edit yet -- prove the diagnostic pipeline works)
  Phase 5: Evolver + Critic + Deterministic Gate (full AEGIS loop closes)
  Phase 6: Variant Isolation

Each phase must leave the system in a working, demoable state.
Each phase ends with a written phase-complete artifact.

====================================================================
FIRST OUTPUT REQUIRED (do not write code before this is approved)
====================================================================

1. UNDERSTANDING CONFIRMATION -- restate the harness/loop layering
   in your own words, confirm you understand AEGIS evolves the
   substrate while the Loop Engine mines inside it

2. DOMAIN METRIC PROPOSAL -- your proposed D6 (evaluation and reward)
   metric set for Polymarket binary-event signals specifically.
   Flag clearly where standard quant IC/ICIR does and doesn't
   transfer to this domain

3. PHASING PLAN -- your sequencing (using or revising the suggested
   shape above), with scope and exit-state per phase

4. OPEN QUESTIONS -- max 5, ranked by blocking severity. Specifically
   flag anything where you need me to supply domain specifics
   (orderbook primitives, Kelly constraints, historical data access)
   rather than guessing

Do not write any code until I approve the phasing plan.
```

---

## Glossary

| Term | Definition |
|---|---|
| **Harness** | The runtime wrapper around a model — prompts, tools, memory, control flow — that mediates how it observes, reasons, and acts |
| **Processor** | A typed, composable unit of harness behavior attached to a lifecycle hook, satisfying `process(event) -> AsyncIterator[Event]` |
| **Hook** | One of eight predefined lifecycle insertion points (e.g., `task_start`, `before_model`, `after_model`) where processors attach |
| **Substitution Algebra** | The set of typed builder operations (add/remove/replace/reorder processors) that define legal harness edits |
| **AEGIS** | The trace-driven, multi-agent harness evolution engine; implements the four-stage pipeline and the operational mirror |
| **Operational Mirror** | The formal mapping of harness evolution onto an MDP (state = harness + traces, action = typed edit, reward = verifier score) |
| **Digester** | AEGIS stage 1 — compresses raw execution traces into structured, task-level failure summaries |
| **Planner** | AEGIS stage 2 — builds an adaptation landscape, explicitly surfacing untried structural edit types |
| **Evolver** | AEGIS stage 3 — generates typed candidate harness edits with change manifests and smoke tests |
| **Critic** | AEGIS stage 4 — audits candidates for non-local effects (reward-hacking defense) and produces a ranked list |
| **Change Manifest** | A structured artifact attached to every candidate edit, declaring its intended effect |
| **Deterministic Acceptance Gate** | The non-LLM, code-level commit decision layer; applies the seesaw constraint and other hard checks |
| **Seesaw Constraint** | The rule that a candidate edit is rejected if it regresses any previously-passing scenario |
| **Variant Isolation / Ensemble Routing** | Maintaining multiple harness variants and routing tasks to the best-performing one, scoping the seesaw constraint per-variant |
| **Replay Buffer** | The shared, fixed-capacity store of trajectories (with their generating harness version) used by both AEGIS and Cross-Harness GRPO |
| **Cross-Harness GRPO** | Group Relative Policy Optimization where trajectories are grouped by task regardless of which harness/model version produced them |
| **Scaffolding Ceiling** | The performance limit reached by harness-only adaptation, broken by co-evolving the model itself |
| **Training-Signal Ceiling** | The performance limit reached by model-only RL, broken by co-evolving the harness itself |
| **Loop Engineering** | The discipline of designing systems that perceive, reason, act, and observe in a repeating cycle until explicit termination criteria are met |
| **Perceive / Reason / Act / Observe** | The four-stage runtime cycle (rooted in ReAct) underlying any single agentic loop |
| **LoopState** | The explicit, inspectable shared state object passed between loop iterations |
| **Stop Hook** | The mechanism that intercepts loop termination attempts and validates them against hard criteria before allowing exit |
| **Inverse Scaling Effect** | The empirical pattern where harness evolution yields larger gains for weaker baseline models than stronger ones |

---

*This README compiles material from arXiv:2606.14249 ("HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry," Chen et al., 12 Jun 2026) and "How To Apply Loop Engineering To Quantitative Research," alongside an original synthesis (Part III) and an original build prompt (Part V) prepared for the QuantForge war room.*
