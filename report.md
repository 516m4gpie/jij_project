# A structure-aware solver for maintenance scheduling

**Technical submission | solver architecture and 54-run benchmark | 9 October 2026**

The submitted solver code is unchanged from the benchmarked revision. 

### Report outline

1. Summary
2. Implementation choices
3. Problem structure
4. Baseline branch-and-bound
5. Constraint classification
6. Lifted representation and heuristics
7. Combined search and time allocation
8. Experiments and scaling
9. Solver architecture discussion
10. Limitations and future work
11. AI and external-tool usage
12. Reproduction instructions

## 1. Summary

The solver combines custom LP-based branch-and-bound with heuristics that operate on maintenance-job start choices. Its main design decision is to preserve the original mathematical model as the authority for feasibility and objective values while extracting a more useful representation for search. This lifted representation is shared by the heuristic stages.

The pipeline first classifies the model and builds its higher-level representation, then attempts to construct a schedule. Greedy relocations and bounded ejection chains repair remaining infeasibility in complete candidates. Once a feasible schedule exists, local search and destroy-and-repair improve its objective. A fresh full-model branch-and-bound search receives the resulting primal incumbent and uses the remaining time for further improvement and bounds.

Each stage has a role: construction prevents avoidable conflicts, repair seeks feasibility through increasingly coordinated moves, local search and destroy-and-repair improve feasible schedules, and B&B supplies relaxation-based search and potential certificates.

The completed evaluation covers 54 runs across six instances, three random seeds and three time limits. All 54 returned OMMX-evaluator-reported feasible solutions. Both small instances were certified optimal within tolerances; B&B improved the medium incumbents, reaching reported gaps of 7.61% and 9.74% at 600 seconds. Both large instances reached feasibility through construction and repair, but unresolved root LP attempts prevented global certification within the tested budgets. Feasibility, objective improvement and certification therefore show different scaling behavior.

## 2. Implementation choices

### Language, entry point and ownership

The implementation uses Rust, the assignment's recommended language, and retains `solver.rs::solve()` as the algorithm entry point. Python is used by the supplied notebook to generate the models; the Rust executable loads and evaluates OMMX directly without a Python process at solve time. HiGHS is used for continuous LP relaxations only. Node selection, branching, incumbent management and pruning are implemented in the submitted solver.

| Layer | Responsibility | Reuse boundary |
|---|---|---|
| Template I/O | Load the original Instance, call `solve()`, evaluate and save its State | Independent of the search policy |
| Classification and lift | Identify verified algebraic structures, domains and row incidences | Shared by all semantic heuristics |
| Heuristic state | Maintain selected starts, original-ID values, objective and row activities | Common atomic relocation operations used by heuristics |
| Search phases | Construction, repair, local search and destroy-and-repair | Phase-specific rankings and temporary caches |
| B&B and LP interface | Full-model relaxation search and bound reporting | Independent of maintenance-specific metadata |

The solver consumes the OMMX Instance, including names and subscripts. It does not load the optional business-parameter JSON into `solve()`, although the assignment permits this. This avoids maintaining a second input representation for the implemented method; the implications for richer customer problems are discussed in Section 9.

### Why I chose Rust

I had not used Rust for a substantial project before this assignment. I chose it because the assignment recommends it and JijZept Solver is implemented in Rust. I wanted experience with the environment I would work in at JIJ, even though another language would have been more familiar.

Rust also suits the implementation's many small state updates, sparse-row operations and candidate evaluations. Compiled native code avoids interpreter overhead in these loops, although language choice alone does not determine performance. Explicit allocation and the absence of garbage collection make memory-management costs easier to reason about; allocation and copying still require care. Ownership and borrowing force clear relationships between the optimization model, search nodes, cached LPs and heuristic states. Rust also provides tools for safe parallelism, but this solver executes sequentially (current D&R is sequential, but overall D&R is a good candidate for parallelization).

My background is primarily mathematical optimization rather than systems programming. Learning Rust was part of the work: I used ChatGPT to help me with implementation, debugging and tooling, while retaining responsibility for the algorithms and review of the resulting code. Section 11 describes that assistance.

### Development stages and focus

I concentrated on using a higher-level representation to find feasible schedules within one minute. Working with complete job choices lets the heuristics preserve exactly-one decisions and use available starts, resource conflicts and sparse row effects directly. I wanted the search to reason about scheduling moves rather than doing individual binary flips of 0-1 variables.

I deliberately allocated more effort to these heuristics than to sophisticated B&B. The latter remains a straightforward depth-first search with most-fractional binary branching, providing a generic relaxation-based component alongside the maintenance-specific search.

Development began with generic B&B, followed by classification and lifting. I then added simple construction, repair and local search. Restricted exact reoptimization was the next repair experiment, but it was inefficient at obtaining feasibility on the large instances (and thus cut from the final submission). I therefore developed dynamic construction and stronger repair, after which all instances reached feasibility within one minute. Destroy-and-repair was added later to improve feasible incumbents. Symmetry breaking was planned during development but was not implemented.

## 3. Problem structure

### Decisions and objective

Each job occupies one maintenance slot. Its line, crew, site, vendor and part type are fixed input attributes. Review occurs after a job-specific delay and does not occupy the maintenance line or crew. The cost is a composite operational score, not currency. 

The binary variable x[j,t] selects start t for job j:

$$
\min_x \sum_{j\in J}\sum_{t\in\mathcal{T}}c_{jt}x_{jt},\qquad \sum_{t\in\mathcal{T}}x_{jt}=1,\qquad x_{jt}\in\{0,1\}.
$$

The exactly-one equation suggests a start-choice representation: select one effective start s[j] for each job and recover x[j,t] from that choice. For accepted, disjoint job groups, this preserves the original binary decision rather than relaxing it. All other original variables remain explicitly represented.

### Constraint families and search implications

| Family | Business meaning | Consequence for the algorithm |
|---|---|---|
| Exactly one start | Every maintenance job must be scheduled | Move complete job choices, not unrelated 0-1 variables |
| Release, deadline, blackout | A start must respect the calendar; the deadline includes review completion | Remove verified forbidden starts from effective domains |
| Line and crew capacity | No simultaneous use of the same assigned line or crew | Conflict-directed ordering and relocation candidates |
| Regional outage | Job-specific outage units must fit regional capacity | Weighted packing pressure and repair |
| Delayed review | A start at t consumes review capacity at t + delay[j] | Different maintenance starts may compete for the same future review slot |
| Site/vendor entry | Limit concurrent entries for a vendor at a site | An additional overlapping packing constraint |
| Cumulative parts stock | Consumption through each checkpoint cannot exceed stock available then | Moving a job affects multiple inventory checkpoints |

Inventory is cumulative: consuming parts at t affects the checkpoint at t and every later checkpoint, not only a per-slot allowance. Similarly, a start that fits current line and crew capacity can still overload a delayed review slot. These dependencies explain why independent cheapest-start selection and purely single-job repair can stall.

### Instance sizes

| Instance | Jobs | Binary variables | Original constraints |
|---|---:|---:|---:|
| small_01 | 6 | 24 | 60 |
| small_02 | 15 | 75 | 110 |
| medium_01 | 320 | 3,840 | 2,206 |
| medium_02 | 700 | 9,800 | 5,039 |
| large_01 | 12,600 | 302,400 | 222,151 |
| large_02 | 12,600 | 302,400 | 221,672 |

These are the model sizes specified by the assignment.

## 4. Baseline branch-and-bound

The generic B&B solves LP relaxations of the original binary linear model, independently of maintenance metadata. It selects nodes depth-first and branches on the most fractional binary value, breaking ties by original variable ID. Children inherit ancestor fixings; LP column bounds are reset between nodes so restrictions cannot leak between siblings. [`bnb.rs`, `lp.rs`]

For minimization, an optimal relaxation provides a lower bound within numerical tolerances. Infeasible relaxations and valid bounds that cannot improve the incumbent permit pruning. Interrupted relaxations remain unresolved: their primal objectives are not pruning bounds. Unbounded, ambiguous and API-error statuses are distinguished from infeasibility. Unresolved frontier nodes retain valid inherited bounds; a missing bound cannot become a certificate.

Integral candidates are rounded within tolerance, checked against the original model, and checked for objective agreement with the LP bound. Numerical inconsistency leaves the node unresolved. Tolerances are 10^-7 for integrality, 10^-6 for feasibility, and 10^-6 absolute plus 10^-9 relative for objective agreement.

The heuristic incumbent is a validated primal warm start: it fixes no variables and supplies neither a dual bound nor an LP basis. B&B starts a fresh full-model tree and reuses its LP workspace internally. Normal search limits preserve the incumbent, including at zero remaining time. The final phase is therefore not a separately benchmarked cold-start baseline. Worst-case tree growth remains exponential; LP reuse does not remove the cost of solving a difficult root relaxation.

## 5. Constraint classification

Classification separates algebraic certificates from metadata-derived interpretations. Canonical linear coefficients identify fixed-zero, exactly-one, at-most-one and positive weighted-capacity rows. For example, a nonempty binary equality $a\sum_i x_i=a$, with equal nonzero coefficients, certifies exactly one choice. Stored coefficients are compared directly, without approximate rounding into the pattern. [`classify.rs`, `semantics.rs`, `lifted.rs`]

Exactly-one memberships are counted before bound filtering. A choice group is accepted only with disjoint ownership and compatible binary bounds; overlapping groups are rejected rather than resolved by processing order. Resource views may overlap. Metadata enriches an accepted group into a job only when names/subscripts identify one job, distinct starts and its complete known variable set, including excluded alternatives. Algebraic membership does not depend on that interpretation.

Effective domains intersect choices with original bounds and algebraically verified fixed-zero exclusions, respecting forced selections. Contradictions and empty domains are reported. These static domains do not encode every coupling constraint and must not be confused with heuristic live domains.

Each candidate retains its original variable ID and sparse coefficients in canonical rows. IDs need not be dense positions. Compatible labels add resource views, but a stock label alone does not certify a complete delivery profile or consistent checkpoint coefficients. Generic rows and unlifted variables remain represented.

The heuristic state stores selected starts, original-ID values, objective and one activity per canonical row, even when several views reference it. Relocating job $j$ from $u$ to $v$ clears one binary, sets another and updates the union of their incidences:

$$
\Delta a_r=A_{r,jv}-A_{r,ju},\qquad \Delta f=c_{jv}-c_{ju}.
$$

Multi-job transactions combine deltas before acceptance, including every affected cumulative checkpoint. Lifting changes the search representation, not the original feasible set. Labels guide discovery and ranking; original coefficients, bounds and validation remain authoritative. Unsupported interpretations retain weaker structure, and model changes require rebuilding the immutable lift.

## 6. Lifted representation and heuristics

### 6.1 Dynamic construction and cheap completion

Dynamic construction uses minimum remaining values (MRV): jobs with few live starts take priority, followed by exposure to scarce resources. Live domains track compatibility with current packing loads. Demand estimates and remaining-contribution intervals also inform generic-row scoring. Candidate ranking considers unavoidable violation, loss of other jobs' options, packing pressure and objective regret; bounded lookahead estimates future choice removal.

When the dynamic allowance expires, a cheaper capacity-aware pass completes jobs against current loads, using a least-bad start if none fits. Completeness therefore does not imply feasibility. Total exhaustion can leave an incomplete candidate, which is not repaired. The active policy is dynamic construction plus completion; the standalone static constructor remains available. [`constructive.rs`, `dynamic_constructive.rs`]

### 6.2 Greedy feasibility repair

Greedy repair targets violated constraints and relocates contributing jobs, scoring all affected original rows. Let $v_r(x)$ be equality residual magnitude or inequality excess, zero within feasibility tolerance. With $\mathrm{scale}_r$ the largest absolute row coefficient or RHS, and fallback one, its merit function is

$$
V(x)=\sum_r\frac{v_r(x)}{\mathrm{scale}_r}.
$$

Acceptance requires target relief and a reduction in $V$ exceeding 10^-12. Other rows may worsen and cost may increase: monotonicity concerns aggregate infeasibility. Repair stops on feasibility, no improving configured move, or move/time limits. Stalling is not proof of infeasibility. [`semantic_repair.rs`]

### 6.3 Propagating ejection chains

A coordinated relocation can require an initially worsening move that monotone single-job repair rejects. Ejection chains explore such prefixes privately: a move relieves one row, creates another blocker, and subsequent moves use the entire cumulative hypothetical schedule. Each job moves at most once per path; generic and recognized rows both participate.

A bounded beam explores alternatives and widens depth up to 32 jobs, subject to work, expansion and temporary-violation limits. Contribution ranges rank candidates without proving that a discrete relieving move exists. Seeded choices diversify exploration. The best improving transaction is retained across depths while search continues toward feasibility.

The committed center remains unchanged until acceptance. A transaction must reach zero canonical violations or strictly reduce $V$, pass sparse-union rechecking, and commit atomically. Full original-model validation precedes a feasibility declaration. Thus worsening prefixes can cross a local repair barrier without accepting an arbitrarily worsening center. An improved but infeasible center is never a primal incumbent. [`ejection_chain_repair.rs`]

### 6.4 Feasible objective improvement

Local search tests improving single-job relocations, then bounded paired relocations nominated through blocking rows. Pair components may be infeasible separately; their combined transaction must preserve original constraints and improve cost. Full validation precedes acceptance. This is not exhaustive two-opt.

Destroy-and-repair (D&R) selects jobs with cheaper alternatives using seeded gain weights, adds potential blockers and reconstructs the subset with the same dynamic constructor. Unreleased jobs stay fixed during reconstruction; subsequent repair may move others. Incomplete or unsuccessful trials stay private. A replacement must pass original-model validation and improve the incumbent; failed trials preserve it. Local search uses an absolute-plus-relative improvement threshold; D&R uses 10^-9 on the signed objective. 

[`semantic_local_search.rs`, `destroy_and_repair.rs`]

## 7. Combined search and time allocation

```mermaid
flowchart TD
  A["Classify and lift"] --> B["Dynamic construction and cheap tail"]
  B --> C["Complete infeasible: greedy, chains, greedy"]
  B --> D["Validated feasible incumbent"]
  B --> E["Incomplete: no heuristic seed"]
  C -->|"validated feasible"| D
  C -->|"still infeasible"| E
  D --> F["Local search, then destroy-and-repair"]
  F --> G["Fresh full-model B&B"]
  E --> G
  G --> H["Validated result or explicit error"]
```

Phases execute sequentially. Feasible construction bypasses repair; a second greedy pass runs only if chains leave a complete infeasible center. Objective improvement requires feasibility. Final B&B owns the returned result; a propagated Rust error differs from normal limited search retaining an incumbent.

For requested limit $T$, each phase recomputes the remaining time $R=\max(0,T-e)$ from elapsed solver time $e$. These are successive allowances, not a percentage partition. [`solver.rs`, `search_budget.rs`]

**Table 1. Requested allowances and principal stopping controls.**

| Phase | Time allowance | Other controls |
|---|---|---|
| Construction | min(0.10R, 5 s) | 500M total work units; large-call clock exception below |
| Greedy repair, each pass | min(0.05R, 1 s) | 500 relocations; feasibility or no improving move |
| Ejection chains | min(0.25R, 20 s) | 100M work units; bounded depth/expansions |
| Local search | min(0.10R, 5 s) | 100 accepted transactions; neighborhood exhaustion |
| Destroy-and-repair | min(0.20R, 30 s) | Six trials; bounded reconstruction/repair calls |
| B&B | Remaining R | No top-level node limit; LPs receive current remainder |

Construction reserves 30% of its shared allowance for cheap completion: dynamic and total work frontiers are 350M and 500M. Preparation also consumes that counter; work units are implementation operations, not seconds or comparable quantities across routines. With at least 5,000 lifted jobs, top-level construction disables clock cutoffs and stops on work instead. Raising $T$ therefore does not extend this dynamic phase. Smaller calls and D&R reconstruction retain timed limits.

Unused allowances pass forward, while heuristic time ceilings stay fixed. Once those ceilings saturate, extra time disproportionately reaches B&B. There is no guaranteed minimum B&B allocation, and the pipeline does not return to heuristics afterward.

Chains and D&R reserve finishing margins, but validation and atomic operations are not instantly interruptible. Classification, preparation and validation consume their enclosing clocks. B&B setup consumes its remaining slice before the LP receives a deadline. Consequently, requested allowances need not equal enclosing stage durations. Loading, final evaluation, saving and teardown also separate the search budget from process wall time; no hard external deadline is enforced.

## 8. Experiments and scaling

### 8.1 Methodology and evidence

The cumulative benchmark covers six instances, seeds 23/41/42 and independent search limits of 60/180/600 seconds: **54 completed configurations**. Each runs in a fresh, sequentially launched process; compilation is excluded. Longer limits are independent restarts, not checkpoints of one trajectory.

I ran the benchmarks on an Intel Core i7-12700H (14 physical cores, 20 logical processors), using Ubuntu 26.04.1 LTS under WSL2 with 7.6 GiB available memory. The software versions were Rust/Cargo 1.99.0, `x86_64-unknown-linux-gnu`, OMMX 2.6.1 and `highs-sys` 1.15.0, built with `--release --locked`. Solver stages are sequential; the LP backend uses simplex with `threads = 1`. Approximately 99% CPU utilization is consistent with this configuration, not independent proof of thread count. The native HiGHS version is unrecorded.

Pseudo-randomness enters ejection-chain row/job/path choices and D&R gain weighting; the latter can reorder unequal gains. Other stage policies do not directly use the supplied seed, but can receive seed-dependent states. B&B's `deterministic: true` diagnostic therefore does not describe the whole solver. Wall-clock cutoffs can also alter trajectories.

Two seed-42 large 600-second runs were executed afresh after an interrupted batch. One seed-42 `medium_02` 600-second outcome was reconstructed from consistent summary/run records and detailed stderr after extracted result files were empty. These are completed observations with documented archival qualifications, not extra configurations.

### 8.2 Feasibility, objective quality and certification

**All 54/54 runs report OMMX feasibility with zero violated constraints.** Table 2 preserves all objectives while grouping identical seed outcomes. Every instance has 3/3 feasible runs at each limit. For positive upper bound $U$ and global lower bound $L$, reported relative gap is $100(U-L)/U$ percent. Missing bounds imply unavailable gaps.

**Table 2. Final objectives and reported certificates.** Triples are seeds **23 / 41 / 42**; a single objective applies to all three. Lower bounds are unchanged across budgets and seeds; the last column gives the 600-second gap/status.

| Instance | Objective, 60 s | Objective, 180 s | Objective, 600 s | Global lower bound | 600-s gap / status |
|---|---|---|---|---:|---|
| small_01 | 165 | 165 | 165 | 165.000000 | 0%; optimal within tolerances |
| small_02 | 498 | 498 | 498 | 498.000000 | 0%; optimal within tolerances |
| medium_01 | 12,306 | 12,306 | 12,196 | 11,267.398357 | 7.614%; unresolved |
| medium_02 | 32,497 / 32,524 / 32,456 | 26,980 | 26,914 | 24,293.380569 | 9.737%; unresolved |
| large_01 | 764,539 / 765,055 / 764,534 | 764,535 / 764,697 / 764,321 | 764,535 / 764,697 / 764,321 | Unavailable | Unavailable; root unresolved |
| large_02 | 758,838 / 758,740 / 758,668 | 758,741 / 758,507 / 758,641 | 758,741 / 758,574 / 758,641 | Unavailable | Unavailable; root unresolved |

All 18 small configurations are reported optimal within Section 4's tolerances, with one root LP and no branching. Medium gaps improve through incumbents, not stronger recorded bounds. `medium_01` has an 8.440% gap at both shorter limits. `medium_02` has 60-second gaps of 25.244%/25.306%/25.150%, falling to 9.958% at 180 seconds; the final extension improves the objective function by only 66. All medium and large searches terminate at `lp_limit`, which does not imply infeasibility.

At 600 seconds, large cross-seed spreads are 376 and 167 cost units, approximately 0.0492% and 0.0220% of each instance's best cost at that budget. These are objective spreads, **not optimality gaps**. Every large run lacks a reported global bound. Independent longer runs need not dominate: seed 41's `large_02` costs 758,507 at 180 seconds and 758,574 at 600 seconds. This is not evidence of an invalid incumbent update within a run.

### 8.3 What the stages contribute

All variables belong to accepted disjoint choice groups, but 10,907/11,603 large-model rows remain semantically unclassified. Small construction is feasible immediately. Medium construction leaves one/two violated rows, resolved by two greedy moves per instance. Large construction hits its work limit; cheap completion assigns 12,015/12,600 and 12,025/12,600 jobs, approximately 95.4% each.

The large violation sequences are **129 → 24 → 0** and **82 → 13 → 0**, through construction, greedy repair and chains. Greedy stops at `no_improving_move`; chains achieve feasibility in all 18 large runs. At 600 seconds, `large_02` accepts length-22 chains under every seed, versus longest accepted lengths of four/six/four on `large_01`. Fewer residual violations therefore do not imply easier repair. These paths demonstrate useful coordination, not that their exact lengths are necessary.

Infeasible intermediate diagnostic objectives are not valid upper bounds. Once feasible, local search and D&R improve every large 600-second incumbent. Local search accepts only two or three single-job moves among roughly 487,000–730,000 candidate checks, with no accepted pairs. D&R accepts four to six of six trials, reducing cost by 184–443. Its large trials need no nested repair; some medium trials do invoke greedy repair. Medium local search reaches its 100-move cap, rather than demonstrating a local optimum.

B&B then reduces 600-second medium warm starts of 13,858–13,913 to 12,196 and 32,456–32,524 to 26,914. In contrast, every large search attempts one root LP, makes zero branches and retains its incoming objective. Warm-start acceptance is logged as an incumbent update but is not a new improvement. These are sequential contributions, not controlled ablation effects: removing a stage would change both downstream states and available time.

### 8.4 Runtime, memory and limits of inference

The dominant large bottleneck is the unresolved root LP: each 600-second attempt consumes approximately 566–569 seconds. B&B occupies around 95% of large solver-pipeline time without a bound or better incumbent. Medium B&B spends approximately 99.7–99.8% of its time in LP solving, but processes thousands of nodes. Large branching strategies are consequently untested by these experiments.

Within the large primal stages, chain validation occupies approximately 81–92% of its enclosing stage, far more than chain exploration. D&R takes about 10–11.5 seconds although its embedded reconstruction totals only about 0.05 seconds. The remainder has not been fully attributed among selection, setup, copying, checking and bookkeeping; calling all of it validation would overstate the evidence.

Large peak process RSS is approximately 2.05 GiB and changes little across budgets. Process-wide memory cannot identify the responsible representation. External wall time is around 605 seconds for nominal 600-second limits, roughly 64–65 seconds at 60 and 184–185.4 at 180. Search time, enclosing stage time and external wall time are different measurements; nested timers must not be added again. The unpartitioned overhead prevents treating the search limit as a hard process deadline.

Exact solver-wide time to first validated feasibility was not recorded; B&B's stage-relative timestamp measures warm-start acceptance. Nevertheless, every B&B phase receives an already validated feasible incumbent. Subtracting its enclosing duration from solver-pipeline time gives a conservative upper bound on when that earlier incumbent was available: approximately 32.7 seconds at most across all 54 configurations, with large-run upper bounds spanning 26.6–32.7 seconds. This timing inference supports feasibility within 40 seconds of solver entry on these runs. 

Three seeds provide a sensitivity check, not statistical guarantees. There are no identical-configuration timing repeats, external commercial-solver baseline, controlled ablations or known large optima. 

## 9. Solver architecture discussion

### 9.1 Changing customer constraints

I keep the original model authoritative so a semantic adapter cannot redefine the customer's problem. Changed capacities or calendars require rebuilding domains, incidences and caches, but usually preserve job relocation. New linear precedence or coupling rows remain in canonical evaluation and the full-model LP even without a specialized interpretation. This preserves feasibility checks.

Richer decisions need richer lifting. Multi-slot maintenance requires placements accounting for every occupied slot and delayed review. Crew reassignment requires expanded choices or coordinated assignment decisions, with disjoint ownership checked again. Typed business parameters could help building these, but the current entry point consumes only the Instance. 

### 9.2 Scaling

Sparse storage grows with variables, rows and nonzeros, plus auxiliary indexes. A relocation is cheap only when its affected incidence set is small: cumulative stock and shared resources can connect one decision to many rows. Live-domain refreshes and lookahead depend on competing choices; chain search depends on coupling and required coordination, not merely violated-row count. Full validation and state copying revisit global data even when a neighborhood changes few jobs.

LP cost additionally depends on matrix structure and numerical behavior, while B&B can grow exponentially after the root. Decomposition must follow the incidence graph: different sites need not separate when crews or stock connect them. 

### 9.3 Supporting other problem families

The reusable core is canonical evaluation, sparse effects, atomic transactions, budget handling and the supported binary-linear B&B. One entry point could dispatch using certified capabilities and family-specific adapters. Assignment-like families may reuse disjoint choices; routing requires route decisions, connectivity handling and different neighborhoods, replacing maintenance lifting and candidate generation. Unsupported classes need another backend or explicit rejection. The architecture can be extended to capture more constraint classes.

## 10. Limitations and future work

I would prioritize a usable bound and cheaper productive search over more elaborate branching machinery. Restricted exact reoptimization is absent from the active pipeline. The roadmap below proposes some extensions. 

**Table 3. Engineering priorities following Section 8's evidence.**

| Priority | Proposed work | Evaluation criterion |
|---|---|---|
| 1. Root relaxation | Separate setup/presolve/solve; test equivalent fixed-variable and redundant-row reductions, supported backend methods, and inexpensive original-model bounds | Completed root or earlier valid global bound |
| 2. Repeated global work | Profile full validation, state copying and D&R overhead; share immutable data and recheck affected rows | Lower overhead with unchanged original-model acceptance |
| 3. Time allocation | Compare capped exact-relaxation attempts with additional primal-improvement rounds | Better objective/certificate at matched total budgets |
| 4. Objective search | Improve D&R neighborhoods and local-search screening; parallelize D&R | Better final cost or time to feasibility, including repair cost; better feasible solutions |
| 5. B&B after the root | est best-bound/hybrid selection, supported LP-state reuse, and canonical pruning of exactly certified job symmetries |Bound progress, symmetry-pruned nodes and search time |

An inexpensive proposed relaxation drops coupling constraints and optimizes certified job choices independently:

$$
L_{\mathrm{choice}}=c_0+\sum_j\min_{s\in D_j}c_{js}.
$$

Validity requires a linear minimization objective, disjoint exactly-one groups and nonempty domains retaining every feasible choice. The formula assumes all objective-bearing variables are covered; otherwise add valid lower bounds for omitted objective contributions, accounting correctly for fixed variables and the constant. Only proven exclusions may shrink $D_j$. Heuristic live-domain filtering or fixing jobs to an incumbent cannot justify a global bound.

Every feasible assignment selects one option per group, whose cost is at least that group's minimum. Summing these inequalities and any valid bounds on remaining terms proves the claim. Dropping coupling enlarges the feasible set, so incompatibility between independently cheapest choices does not invalidate the bound. This bound is not implemented or numerically evaluated.

## 11. AI and external-tool usage

### AI-assisted development

I used ChatGPT 6 Astra throughout development for technical discussions and assistance with Rust implementation and debugging. I directed the overall architecture, algorithm selection, engineering priorities and was responsible for initial implementation, design decisions, acceptance of changes, verification and interpretation of results. AI assistance included identification of syntax and implementation issues, code revision and polishing, and generation of unit tests. I reviewed the resulting implementations and suggestions through code inspection, compilation, testing and solver experiments. 

The submitted tests cover B&B against exhaustive small-model oracles, interrupted-LP handling, warm-start validation, structural recognition, atomic cache updates, repair plateaus, paired local search and incumbent preservation in D&R. All tests pass on the final submitted code. The test command is provided in README.md; detailed test logs are not included in this report. [`solver_tests/`]

### Provided and implemented components

| Source / component | Use and attribution |
|---|---|
| JIJ assignment and starter package | Original model/data, notebook, template I/O and initial LP helper |
| JijModeling and Python environment | Generate the original OMMX instances through the supplied notebook |
| OMMX Rust SDK 2.6.1 | Load/save artifacts, represent State and evaluate original feasibility/objective |
| HiGHS through highs-sys | Continuous LP relaxation solving; the brief specifies highs-sys 1.15.0 |
| Submitted implementation | Custom B&B, structural classification/lift, construction, greedy/chains, local search, D&R and orchestration |


### Development time

**Development time:** Approximately 22–28 hours of hands-on work, including algorithm design, implementation review, debugging, verification, and documentation. Unattended computational experiments are excluded from this estimate. Some development time was devoted to learning Rust and its tooling.

## 12. Reproduction instructions

Build once, then run all six Section 3 inputs for every seed in {23,41,42} and limit in {60,180,600}, using a fresh process and distinct output per configuration. `benchmark_seed23.txt` contains the seed-23 runner. Change 23 to 41 and 42 for corresponding seeds. 

The corresponding result archives are:

- `benchmark_seed23_20261008T134626_808701Z.zip`
- `benchmark_seed41_20261009T120602_441996Z.zip`
- `benchmark_seed42_20261009T132547_549375Z.zip`
- `benchmark_seed42_large_600s_rerun_20261009T142351_652599Z.zip` (I needed to re-run large instances 600 sec seed 42 due to WSL crash)
