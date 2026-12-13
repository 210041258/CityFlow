/*
 * operational_factor_model.h
 *
 * Public API for operational_factor_model.c -- generic C99 factor
 * normalization and aggregation for three operational domains (people
 * management, software, hardware), plus an optional compute-resource
 * adjustment based on operation count, memory, runtime, and energy.
 *
 * Conventions
 *   - Status codes follow OfmStatus: 0 = success (OFM_OK), -1 = invalid
 *     arguments (OFM_INVALID).  ofm_aggregate_ex additionally returns
 *     1 (OFM_EMPTY) when the input carries no usable entries.
 *   - All-or-nothing: struct out-parameters are written only on success and
 *     are left unmodified on failure.  The sole exception is ofm_aggregate_ex's
 *     *out, which is set to NAN on every non-success path.
 *   - present arrays: any nonzero value means "value available"; passing NULL
 *     means "all entries present".
 *   - normalized[i] in OfmGroupScore is meaningful only where present[i] != 0;
 *     absent slots are zero-filled.  Missing factors are skipped, never
 *     imputed; coverage reports the fraction that contributed.
 *   - Scores are descriptive only: they do not authorize access, rank
 *     individuals, or establish causal effects.  Bounds shipped in the .c
 *     file are placeholders requiring local review, and factors describing
 *     people need a bias/fairness review before operational use.
 */
/*
 * ============================================================================
 * operational_factor_model.h -- extended reference
 * ============================================================================
 *
 * Companion documentation for the public API declared below. Non-normative:
 * in any conflict, the declarations and the .c file's behavior win. It exists
 * so callers can wire the model up correctly -- including managing several
 * tasks at once -- without reading the implementation.
 *
 * === PART I -- Foundations =================================================
 * 0. Scope and non-goals (read this first)
 * ---------------------------------------------------------------------------
 *
 * What the LIBRARY API actually does, and nothing more:
 *
 *   (1) Normalize one raw measurement into [0, 1]            ofm_normalize
 *   (2) Score one domain (normalize + aggregate its factors) ofm_score_group
 *   (3) Aggregate already-normalized values                  ofm_aggregate_ex
 *   (4) Adjust one base_score for one task's compute usage   ofm_adjust_for_compute
 *
 * That is the entire behavioral surface. Everything else in this file --
 * multi-task recipes, portfolio roll-ups, fair-share budget allocation, task
 * lifecycles, scheduling, ranking -- is CALLER-SIDE GUIDANCE: example
 * workflows you may build on top of the four primitives above. The library
 * has no task object, no portfolio, no scheduler, and no budget allocator;
 * it never ranks tasks, never compares them, and never decides what runs.
 *
 * Non-goals (explicitly out of scope, by design):
 *   - The library does NOT manage tasks or their lifecycles.
 *   - It does NOT rank tasks, pick winners, or produce a schedule.
 *   - It does NOT allocate compute budgets across tasks; the caller hands a
 *     budget to ofm_adjust_for_compute per call.
 *   - It does NOT compute a portfolio score; section 8.4's formula is the
 *     caller's to implement.
 *   - It does NOT impute missing factors; absent entries are skipped and
 *     reported via coverage.
 *   - Scores are descriptive ONLY. They do not authorize access, establish
 *     causation, or rank individuals. Factors describing people need a
 *     fairness review before operational use, and shipped bounds are
 *     placeholders requiring local review.
 *
 * Reading guide: if a section title or phrase below could be read as a
 * feature, check it against this list. If it is not (1)-(4), it is guidance.
 *
 * ---------------------------------------------------------------------------
 * 1. Data flow
 * ---------------------------------------------------------------------------
 *
 *   raw_values  -->  ofm_normalize (per factor)  -->  normalized[]
 *        |                                                |
 *        |                                                v
 *        +------>  ofm_score_group  -------------->  OfmGroupScore
 *                                                           |
 *                                                           v
 *   base_score  +  OfmComputeUsage/Budget  -->  ofm_adjust_for_compute
 *                                                           |
 *                                                           v
 *                                                   OfmComputeScore
 *
 * A single-task caller runs ofm_score_group once per OfmDomainSpec, picks one
 * aggregate field (mean / weighted_mean / sum / weighted_sum) as the domain
 * score, combines domain scores into one base_score in [0, 1] by whatever
 * weighting the caller owns, then calls ofm_adjust_for_compute to attenuate
 * that base_score for resource use. A multi-task caller repeats this whole
 * pipeline per task; the comparison, ranking, and scheduling of those tasks
 * are caller-side work (see section 8), NOT library functions.
 *
 * ---------------------------------------------------------------------------
 * 2. Error reference
 * ---------------------------------------------------------------------------
 *
 *   OFM_OK       0   Success. All out-params written.
 *   OFM_EMPTY    1   No usable input. ofm_aggregate_ex sets *out = NAN;
 *                    ofm_score_group leaves *out untouched (it is a struct).
 *   OFM_INVALID -1   Bad arguments (NULL spec, bad domain, non-finite bound,
 *                    maximum <= minimum, factor_count out of range, etc.).
 *                    Struct out-params untouched; double out-params NAN.
 *
 * ofm_aggregate (the legacy wrapper) collapses OFM_EMPTY and OFM_INVALID into a
 * single NAN return; callers that need to distinguish them must use
 * ofm_aggregate_ex. In a multi-task loop, treat OFM_INVALID as a programming
 * bug (assert / log and drop the task) and OFM_EMPTY as "no data this tick"
 * (skip the task, do not let it pull the portfolio toward zero).
 *
 * === PART II -- Scoring mechanics ==========================================
 * 3. Normalization formulas (per OfmDirection)
 * ---------------------------------------------------------------------------
 *
 * Let raw be the input value, m = minimum, M = maximum, t = target. After
 * computing the raw formula the result is clipped to [0, 1].
 *
 *   OFM_BENEFIT :  score = (raw - m) / (M - m)
 *   OFM_COST    :  score = (M - raw) / (M - m)
 *   OFM_TARGET  :  score = 1 - |raw - t| / max(t - m, M - t)
 *
 * For OFM_TARGET the denominator is the larger of the two half-ranges so that
 * a value sitting exactly on the target yields 1.0 and a value on either bound
 * yields 0.0 (or higher if the two half-ranges are unequal, in which case the
 * tighter side clips at the bound and the looser side can still reach 0).
 *
 * ---------------------------------------------------------------------------
 * 4. Single-domain worked example (numbers verified by generator script)
 * ---------------------------------------------------------------------------
 *
 * Domain "runtime health" with three factors:
 *
 *   factor            direction  min     max     weight
 *   ----------------  ---------  ------  ------  ------
 *   ops_latency_ms    COST       50      400     0.5
 *   memory_pressure   COST       10      100     0.3
 *   cpu_idle_ratio    BENEFIT    0.0     1.0     0.2
 *
 * Observed raw values: latency = 180 ms, memory = 62%, cpu_idle = 0.85.
 *
 *   latency  : (400 - 180) / (400 - 50)        = 0.6286
 *   memory   : (100 - 62)  / (100 - 10)        = 0.4222
 *   cpu_idle : (0.85 - 0)  / (1.0 - 0)         = 0.8500
 *   weighted_mean                          = 0.6110
 *
 * Compute usage (operation_count=720k of 1M, memory=5.5GiB of 10GiB,
 * runtime=4000ms of 10000ms, energy=300mJ of 1000mJ) gives ratios
 * [0.72, 0.55, 0.40, 0.30], so:
 *
 *   mean_cost      = 0.4925
 *   adj_multiplier = 1 - 0.25 * 0.4925 = 0.8769
 *   adjusted_score = 0.6110 * 0.8769 = 0.5357
 *
 * ---------------------------------------------------------------------------
 * 5. Aggregation modes (ofm_aggregate_ex / ofm_aggregate)
 * ---------------------------------------------------------------------------
 *
 *   OFM_SUM           : sum of present values
 *   OFM_WEIGHTED_SUM  : sum of present value * weight
 *   OFM_MEAN          : sum / n_present
 *   OFM_WEIGHTED_MEAN : sum(v*w) / sum(w), over present entries with w >= 0
 *
 * WEIGHTED_MEAN with weights summing to zero over the present set is undefined
 * for this library: ofm_aggregate_ex returns OFM_EMPTY and writes NAN. NULL
 * weights are treated as equal weights (1/n_present for MEAN, 1 for SUM and
 * WEIGHTED_SUM). Present arrays use any nonzero byte as "available"; NULL means
 * all entries are available.
 *
 * ---------------------------------------------------------------------------
 * 6. Aggregation-mode selection guide
 * ---------------------------------------------------------------------------
 *
 *   You want...                                  Use
 *   -------------------------------------------  --------------------
 *   a 0..1 health grade per domain               OFM_WEIGHTED_MEAN
 *   a 0..1 grade, all factors equally important  OFM_MEAN
 *   total "work done" (scales with factor_count) OFM_SUM / WEIGHTED_SUM
 *   to compare two domains with different        OFM_MEAN or WEIGHTED_MEAN
 *   factor counts                                 (never SUM across them)
 *   a single task score from several domain      OFM_WEIGHTED_MEAN with
 *   scores                                        caller-chosen weights
 *
 * Rule of thumb: sums are sensitive to factor_count, means are not. Use a mean
 * whenever you will compare scores across domains or tasks that have different
 * factor counts. Weighted means let you express "this domain matters more".
 *
 * ---------------------------------------------------------------------------
 * 7. Struct field reference (non-obvious invariants only)
 * ---------------------------------------------------------------------------
 *
 * The inline comments on the declarations below cover each field's type and
 * range. This section lists only the invariants that are NOT obvious from
 * those comments, so callers do not have to reverse-engineer them:
 *
 *   OfmFactorSpec.name / OfmDomainSpec.name
 *       Borrowed, non-owning. Must outlive every call that reads the spec;
 *       the library never copies or frees these strings.
 *   OfmFactorSpec.weight == 0
 *       Allowed. Drops the factor from WEIGHTED_MEAN only; it still counts
 *       toward factor_count and coverage.
 *   OfmFactorSpec.target
 *       Must lie within [minimum, maximum]; used only by OFM_TARGET.
 *   OfmDomainSpec.factor_count
 *       Must be in [1, OFM_MAX_FACTORS]; anything else is OFM_INVALID.
 *   OfmGroupScore.present[]
 *       A copy of the effective present flags (all set if NULL was passed).
 *       Absent slots are zero-filled, never imputed.
 *   OfmGroupScore.mean / weighted_mean
 *       NAN when factors_used == 0 (mean) or when the used weights sum to 0
 *       (weighted_mean). Check with isnan before combining across domains.
 *   OfmComputeUsage
 *       Every field finite, >= 0. Pass present[] to ofm_adjust_for_compute to
 *       mark which dimensions apply; clear a dimension's flag if you do not
 *       track it (e.g. energy).
 *   OfmComputeBudget.dimension_weights
 *       NULL = equal weights. If non-NULL, OFM_COMPUTE_FACTOR_COUNT finite,
 *       >= 0 entries; at least one present dimension must carry a positive
 *       weight, else OFM_INVALID.
 *   OfmComputeScore.over_budget[]
 *       Per-dimension flag set when usage exceeded budget; alert on it
 *       independently of adjusted_score.
 *   OfmComputeScore.adjusted_score
 *       base_score * adjustment_multiplier; the task's final, comparable score.
 *
 * === PART III -- Managing multiple tasks (caller-side guidance) ============
 * 8. Managing multiple tasks  (CALLER-SIDE guidance; not library API)
 * ---------------------------------------------------------------------------
 *
 * The library scores one domain at a time and never sees "tasks". Multi-task
 * management is entirely the caller's job: the API exposes no task object, no
 * portfolio, no scheduler, and no budget allocator. The structs and functions
 * are designed to support multi-task workflows, but the workflow itself is
 * yours to build. This section gives one concrete, repeatable recipe using
 * ONLY the four primitives in section 0. Treat every formula here as example
 * caller code, not as a library feature.
 *
 * 6.1 Terms
 *
 *   factor     a single raw measurement (latency, memory pressure, ...).
 *   domain     a named bundle of factors (people / software / hardware).
 *   task       one unit of concurrent work the operator is tracking. A task
 *              is scored on every domain and consumes compute resources.
 *   portfolio  the set of tasks currently in flight.
 *   base_score a task's [0,1] quality across domains, before resource penalty.
 *   adj_score  base_score after ofm_adjust_for_compute; the task's final score.
 *
 * 6.2 Per-task scoring recipe (run for every task, every reporting tick)
 *
 *   for each domain D in {people, software, hardware}:
 *       ofm_score_group(D, task.raw[D], task.present[D], &group[D])
 *       domain_score[D] = group[D].weighted_mean   # or .mean
 *   base_score = sum(domain_score[D] * domain_weight[D]) / sum(domain_weight)
 *   ofm_adjust_for_compute(base_score, &task.usage, &budget,
 *                          task.compute_present, &task.compute)
 *   task.adj_score = task.compute.adjusted_score
 *
 * Keep domain_weight fixed across all tasks and ticks so scores stay
 * comparable; only change it during a deliberate re-weighting event.
 *
 * 6.3 Cross-task comparison and scheduling
 *
 *   - Rank tasks by adj_score descending; this is the natural schedule order
 *     (best-scoring, least-penalized work first).
 *   - When two tasks tie on adj_score, break ties by priority, then by
 *     coverage (higher coverage = more trustworthy score).
 *   - Watch the per-dimension over_budget[] flags on each task: a task can
 *     have an acceptable adj_score yet still blow a single dimension (e.g.
 *     energy). Alert on over_budget independently of the score.
 *
 * 6.4 Portfolio roll-up
 *
 *   portfolio_score = sum(task.adj_score * task.priority) / sum(task.priority)
 *
 * This is a priority-weighted mean of adjusted task scores. It is the single
 * number to trend over time for "how is the whole portfolio doing". Because it
 * is a weighted mean, adding a low-scoring task pulls it down and adding a
 * high-scoring task pulls it up -- which is the desired behavior.
 *
 * 6.5 Fair-share compute budget allocation
 *
 *   share[t] = task.priority[t] / sum(priority over portfolio)
 *
 * Allocate each task's compute budget (operation_budget, memory_budget_bytes,
 * runtime_budget_ms, energy_budget_mj) proportionally to its priority share,
 * then run ofm_adjust_for_compute with that task-specific budget. Higher
 * priority gets a larger budget and therefore a milder penalty, which keeps
 * important work from being starved by a flat budget shared equally.
 *
 * 6.6 Missing data across tasks (coverage)
 *
 *   portfolio_coverage = (# present task x domain slots) / (# possible slots)
 *
 * Track this alongside portfolio_score. A falling coverage means scores are
 * being computed over shrinking evidence and the portfolio_score becomes less
 * trustworthy even if the number itself looks fine. Do not impute missing
 * factors; ofm_score_group already skips them and reports per-group coverage.
 *
 * 6.7 Concurrency
 *
 * Every function here is reentrant and allocation-free, so scoring many tasks
 * in parallel is safe: give each worker thread its own OfmGroupScore and
 * OfmComputeScore out-params (they are plain stack structs) and a read-only
 * view of the OfmDomainSpec array. Do not share a single out-param across
 * threads. The OfmDomainSpec returned by ofm_default_domains is static and
 * read-only, so it is safe to share between threads.
 *
 * 6.8 Common multi-task pitfalls
 *
 *   - Weight drift: changing domain_weight per task makes tasks
 *     incomparable. Fix weights portfolio-wide; re-weight deliberately.
 *   - Coverage bias: a task with one missing domain is not "worse", it is
 *     "less certain". Report coverage next to adj_score, not folded into it.
 *   - Penalty double-counting: do not also subtract a resource penalty in the
 *     caller's domain combination; ofm_adjust_for_compute already applies it.
 *   - Comparing SUM-based domain scores across tasks with different
 *     factor_counts: meaningless. Use MEAN or WEIGHTED_MEAN for any
 *     cross-task comparison.
 *   - Mixing penalty_strength across tasks: if you want comparable adj_scores
 *     across the portfolio, use the same penalty_strength for every task and
 *     vary the budget (6.5) instead.
 *
 * ---------------------------------------------------------------------------
 * 9. Multi-task worked example (numbers verified by generator script)
 * ---------------------------------------------------------------------------
 *
 * Portfolio of three concurrent tasks, each scored on three domains with fixed
 * domain weights people=0.40, software=0.35, hardware=0.25. Penalty strength
 * 0.25 for every task; compute ratios are per-task usage/budget.
 *
 *   task        people  software  hardware  | base    mean_cost  mult    adj
 *   ----------  ------  --------  --------  | ------  ---------  ------  ------
 *   T1-render   0.72    0.81      0.66      | 0.7365  0.4875     0.8781  0.6467
 *   T2-ingest   0.55    0.60      0.78      | 0.6250  0.3425     0.9144  0.5715
 *   T3-train    0.40    0.50      0.45      | 0.4475  0.8825     0.7794  0.3488
 *
 * Priorities: T1=0.50, T2=0.30, T3=0.20.
 *
 *   portfolio_score = (0.6467*0.50 + 0.5715*0.30 + 0.3488*0.20) / 1.00
 *                   = 0.5646
 *   schedule order  = T1-render, T2-ingest, T3-train
 *   fair-share      = T1 0.5000, T2 0.3000, T3 0.2000  (== priorities,
 *                     since they already sum to 1.0)
 *
 * Coverage: T2 is missing its people-domain reading, so 8 of 9 task x domain
 * slots are present:
 *
 *   portfolio_coverage = 8 / 9 = 0.8889
 *
 * Reading: the portfolio is at 0.5646 with 88.89% coverage. T3-train is the
 * weakest task (0.3488) and also the heaviest compute consumer (mean_cost
 * 0.8825); it is correctly scheduled last and gets the smallest budget share.
 *
 * ---------------------------------------------------------------------------
 * 10. Task lifecycle state machine (caller-owned; not library API)
 * ---------------------------------------------------------------------------
 *
 * The library has no task object. This is a recommended caller-side state
 * machine, with the library call each transition uses:
 *
 *   NEW       -> register task; allocate raw_values[], present[], usage.
 *   READY     -> each tick: ofm_score_group per domain, ofm_adjust_for_compute.
 *                OFM_INVALID -> DROPPED (a bug; fix, do not retry).
 *                OFM_EMPTY   -> stay READY (no data yet; do not score).
 *   SCORED    -> caller ranks by adj_score; picks tasks to run this tick.
 *   SCHEDULED -> allocate budget by priority share (6.5); start work.
 *   RUNNING   -> update OfmComputeUsage, re-score each tick, alert on over_budget.
 *   DONE | BLOCKED -> DONE is terminal; BLOCKED returns to READY when unblocked.
 *   DROPPED   -> terminal; fix the cause rather than retry blindly.
 *
 * A READY task with OFM_EMPTY is not failed: it has no evidence yet and must
 * not influence portfolio_score.
 *
 * ---------------------------------------------------------------------------
 * 11. Multi-task tick pseudocode (C-like, illustrative, CALLER code)
 * ---------------------------------------------------------------------------
 *
 *   const double DW[NDOMAIN] = {0.40, 0.35, 0.25};  // fixed portfolio-wide
 *   const double PENALTY     = 0.25;
 *   double port_num = 0.0, port_den = 0.0;
 *   size_t slots_present = 0, slots_total = 0;
 *
 *   for each task t in portfolio {
 *     double dom[NDOMAIN], base = 0, wsum = 0;
 *     for (d = 0; d < NDOMAIN; ++d) {
 *       OfmGroupScore g;
 *       int r = ofm_score_group(&domains[d], t.raw[d], t.present[d], &g);
 *       if (r == OFM_OK)      { dom[d] = g.weighted_mean; slots_present++; }
 *       else if (r == OFM_INVALID) { drop(t); continue; }      // bug; do not retry
 *       else                  { dom[d] = NAN; }                // OFM_EMPTY
 *       ++slots_total;
 *     }
 *     for (d = 0; d < NDOMAIN; ++d)
 *       if (!isnan(dom[d])) { base += dom[d]*DW[d]; wsum += DW[d]; }
 *     base = (wsum > 0) ? base / wsum : NAN;
 *
 *     OfmComputeBudget b = portfolio_budget; b.penalty_strength = PENALTY;
 *     scale_budget(&b, t.priority, prio_sum);   // fair-share (section 8.5)
 *     OfmComputeScore cs;
 *     if (base is finite &&
 *         ofm_adjust_for_compute(base, &t.usage, &b, t.compute_present, &cs)
 *           == OFM_OK) {
 *       t.adj_score = cs.adjusted_score;
 *       port_num += t.adj_score * t.priority;  port_den += t.priority;
 *       alert_on_over_budget(t, cs.over_budget);
 *     }
 *   }
 *   portfolio_score = (port_den > 0) ? port_num / port_den : NAN;
 *   portfolio_cov   = (slots_total > 0) ? slots_present / slots_total : 0;
 *
 * Illustrative caller code only; error handling and locking omitted. Invariants
 * it keeps: fixed domain weights, priority-weighted roll-up, fair-share
 * budgets, separate over_budget alerting, explicit coverage tracking. None of
 * the helper names (drop, scale_budget, alert_on_over_budget, portfolio_score,
 * portfolio_cov) are library symbols.
 *
 * ---------------------------------------------------------------------------
 * 12. Frequently asked questions (multi-task focus)
 * ---------------------------------------------------------------------------
 *
 *   Q: How many tasks can I score in one tick?
 *   A: There is no library-side limit. ofm_score_group and
 *      ofm_adjust_for_compute do not allocate and run in time linear in
 *      factor_count / OFM_COMPUTE_FACTOR_COUNT. The bound is your memory for
 *      the per-task out-params (two small structs per task) and your tick
 *      budget. Scoring thousands of tasks per tick is realistic on commodity
 *      hardware; profile if you go higher.
 *
 *      untouched on failure; reusing one buffer across tasks in a loop is fine
 *      only if you never need the previous task's result. For concurrency,
 *      never share one out-param between threads.
 *
 *      more trustworthy score), then by recency of last update. Avoid using
 *      raw operation_count as a tiebreaker: it favors chatty tasks.
 *
 *   Q: A task's people-domain reading is missing this tick. Do I drop it?
 *   A: No. ofm_score_group skips the absent factor and computes the domain
 *      score over the present set; coverage drops below 1.0 to flag the
 *      reduced evidence. Only drop a task on OFM_INVALID, never on OFM_EMPTY.
 *
 *   Q: How do I make a high-priority task win its share of compute?
 *   A: Allocate budgets by priority share (section 8.5) so a high-priority
 *      task gets a larger budget and therefore a smaller penalty. Do not
 *      change penalty_strength per task; that breaks score comparability.
 *
 * === PART IV -- Operational reference ======================================
 * 13. Function contract table
 * ---------------------------------------------------------------------------
 *
 *   function                 in                              out            ret
 *   -----------------------  ------------------------------  -------------  ----
 *   ofm_normalize            spec, raw_value                 score, clip?   OK/INVALID
 *   ofm_score_group          domain, raw_values, present?    OfmGroupScore  OK/INVALID
 *   ofm_aggregate_ex         values, weights?, present?,     *out (double)  OK/EMPTY/INVALID
 *                            count, mode
 *   ofm_aggregate            (same as above)                 return double  double (NAN)
 *   ofm_adjust_for_compute   base_score, usage, budget,      OfmComputeScore OK/INVALID
 *                            present?
 *   ofm_default_domains      &count                          static array   ptr
 *   ofm_compute_factor_name  index                           static string  ptr (NULL oor)
 *   ofm_compute_factor_count (void)                          --             OFM_COMPUTE_FACTOR_COUNT
 *
 * "?" = optional (NULL allowed). "static" = process-lifetime, do not free.
 * All struct out-params are written only on OFM_OK and left untouched
 * otherwise; ofm_aggregate_ex's *out is set to NAN on every non-OK path.
 *
 * ---------------------------------------------------------------------------
 * 14. Edge cases and boundary behavior
 * ---------------------------------------------------------------------------
 *
 *   raw exactly on minimum or maximum  -> score 0 or 1 (BENEFIT/COST); no
 *                                          clip reported.
 *   raw outside [minimum, maximum]      -> clipped to [0,1]; *was_clipped = 1.
 *   OFM_TARGET with raw == target       -> score 1.0.
 *   OFM_TARGET with unequal half-ranges -> the tighter side reaches 0 at its
 *                                          bound; the looser side may still be
 *                                          > 0 at the opposite bound.
 *   maximum <= minimum                  -> OFM_INVALID (divide by zero guard).
 *   target outside [minimum, maximum]   -> OFM_INVALID.
 *   non-finite raw_value or bound       -> OFM_INVALID.
 *   all present flags zero              -> ofm_score_group writes an empty
 *                                          OfmGroupScore (factors_used 0,
 *                                          coverage 0, mean/weighted_mean
 *                                          NAN); ofm_aggregate_ex returns
 *                                          OFM_EMPTY with *out = NAN.
 *   weight 0 on a present factor        -> factor still counted in
 *                                          factor_count/coverage; dropped from
 *                                          weighted_mean only.
 *   usage 0 on a present compute dim    -> ratio 0; no penalty from that dim.
 *   usage > budget on a compute dim     -> ratio clipped to 1; over_budget set.
 *   base_score outside [0,1]            -> OFM_INVALID (caller bug).
 *   penalty_strength 0                  -> multiplier 1.0; adjusted == base.
 *
 * ---------------------------------------------------------------------------
 * 15. Numerical precision
 * ---------------------------------------------------------------------------
 *
 * All scores and ratios are IEEE-754 double. The library makes no guarantee
 * about summation order, so bit-identical reproduction across builds is not
 * promised; if you need it, pre-sort inputs and use the same compiler flags.
 * weighted_mean divides by the sum of used weights; if that sum underflows to
 * exactly 0.0 the call returns OFM_EMPTY (NAN), not a spurious large number.
 * Ratios are computed as usage/budget and then clipped, so a huge usage
 * against a small budget saturates at 1.0 rather than overflowing the score.
 * Coverage is a size_t ratio cast to double; for factor_count up to
 * OFM_MAX_FACTORS (16) this is exact.
 *
 * ---------------------------------------------------------------------------
 * 16. Constants and limits
 * ---------------------------------------------------------------------------
 *
 *   OFM_MAX_FACTORS            16  max factors per domain. normalized[] and
 *                                 present[] in OfmGroupScore are sized to it.
 *   OFM_DOMAIN_COUNT            3  default number of domains (people, software,
 *                                 hardware) returned by ofm_default_domains.
 *   OFM_COMPUTE_FACTOR_COUNT    4  compute dimensions (operation_count,
 *                                 memory_bytes, runtime_ms, energy_mj).
 *
 * Increasing these changes struct layout and is an ABI break; ship a new .so
 * major version if you do. Callers should prefer ofm_compute_factor_count()
 * over hardcoding 4.
 *
 * ---------------------------------------------------------------------------
 * 17. Integration guide
 * ---------------------------------------------------------------------------
 *
 *   - Single translation unit: #include this header and link the .c file.
 *   - C++: the extern "C" guard is already in place; just #include it.
 *   - Threading: every function is reentrant and performs no I/O. OfmGroupScore
 *     and OfmComputeScore are plain structs safe to copy. The OfmDomainSpec
 *     returned by ofm_default_domains points at static storage with process
 *     lifetime; do not free it. Score many tasks in parallel by giving each
 *     worker thread its own out-params.
 *   - Memory: no function allocates. Callers own every buffer passed in.
 *   - Numerics: inputs must be finite (isfinite). NAN/INF in raw_values or
 *     budgets yields OFM_INVALID. Output fields documented as NAN stay NAN
 *     rather than being silently replaced.
 *   - Multi-task integration:
 *       (a) Fix domain weights portfolio-wide; store them with the portfolio,
 *           not per task.
 *       (b) Per task, keep raw_values[], present[], OfmComputeUsage, and an
 *           OfmComputeScore. Recompute every reporting tick.
 *       (c) Roll up with a priority-weighted mean (section 8.4) and trend it.
 *       (d) Allocate compute budgets by priority share (section 8.5) so the
 *           penalty model and the scheduler agree on what matters.
 *   - Review gates before operational use:
 *       (a) Confirm every minimum/maximum/target against local data.
 *       (b) Run a bias/fairness review on any factor describing people.
 *       (c) Decide whether OFM_SUM or a mean better fits your reporting need;
 *           sums are sensitive to factor_count, means are not.
 *       (d) For multi-task, confirm priorities are reviewed periodically so a
 *           stale high priority does not starve newer, higher-value work.
 *
 * ---------------------------------------------------------------------------
 * 18. Testing checklist
 * ---------------------------------------------------------------------------
 *
 *   [ ] ofm_normalize: BENEFIT/COST/TARGET each at min, target, max, below
 *       min (clip), above max (clip); was_clipped flags correct.
 *   [ ] ofm_score_group: all-present, one-absent, all-absent (empty), bad
 *       domain (NULL, factor_count 0, factor_count > OFM_MAX_FACTORS).
 *   [ ] ofm_aggregate_ex: each of the 4 modes; NULL weights; all-zero
 *       present (OFM_EMPTY); weights summing to 0 (OFM_EMPTY); non-finite
 *       input (OFM_INVALID).
 *   [ ] ofm_adjust_for_compute: penalty_strength 0 and 1; one dim over
 *       budget (over_budget set, ratio clipped); all dims absent (mean_cost
 *       0, multiplier 1, adjusted == base); base_score outside [0,1]
 *       (OFM_INVALID).
 *   [ ] Multi-task: two tasks, same domains/weights, verify ranking by
 *       adj_score matches a hand-computed order; verify portfolio_score is
 *       the priority-weighted mean; verify a missing domain lowers coverage
 *       but not the score of present domains.
 *   [ ] Concurrency: run the per-task loop from N threads with independent
 *       out-params and a shared read-only OfmDomainSpec; no data races.
 *   [ ] Numerics: NaN inputs do not propagate into outputs; they surface as
 *       OFM_INVALID. Coverage is in [0,1] for every input.
 *
 * === PART V -- Appendix ====================================================
 * 19. Glossary
 * ---------------------------------------------------------------------------
 *
 *   coverage         fraction of factors that contributed to an aggregate,
 *                    i.e. factors_used / factor_count. A coverage below 1.0
 *                    means some factors were absent; the aggregate is still
 *                    computed over the present set. At portfolio level it is
 *                    the fraction of present task x domain slots.
 *   present          per-entry availability flag. Any nonzero byte means the
 *                    value is available; zero means absent (skipped). NULL
 *                    present arrays mean "all entries present".
 *   direction        how a raw value maps to a [0,1] score: BENEFIT (higher is
 *                    better), COST (lower is better), TARGET (closer to a
 *                    target is better).
 *   penalty_strength in [0,1]; 0 disables compute adjustment, 1 applies it at
 *                    full strength. multiplier = 1 - strength * mean_cost.
 *                    Use the same value across a portfolio for comparability.
 *   mean_cost        weighted mean of usage/budget ratios across the compute
 *                    dimensions that are present; 0 when none are present.
 *   over_budget      per-dimension flag set when usage exceeded budget for
 *                    that dimension. Useful for alerting independently of the
 *                    score attenuation.
 *   base_score       a task's [0,1] quality across domains before the compute
 *                    penalty; the caller combines domain scores to form it.
 *   adj_score        base_score after ofm_adjust_for_compute; the task's final
 *                    comparable score.
 *   portfolio_score  priority-weighted mean of task adj_scores; the single
 *                    number to trend for the whole set of tasks.
 *   fair-share       allocating each task's compute budget proportional to its
 *                    priority so important work is not starved.
 *
 * ---------------------------------------------------------------------------
 * 20. Versioning
 * ---------------------------------------------------------------------------
 *
 *   1.0  initial public API (this header).
 *   1.1  documentation-only expansion (no API change; no ABI change).
 *   1.2  documentation-only: multi-task management guidance, multi-task worked
 *        example, aggregation-mode selection guide, function contract table,
 *        struct field reference, task lifecycle, tick pseudocode, edge cases,
 *        numerical precision, constants, testing checklist.
 *        No API change; no ABI change.
 *   1.3  documentation-only: add "Scope and non-goals" (section 0) to mark the
 *        boundary between library API (normalize/score/aggregate/adjust) and
 *        caller-side multi-task guidance; reword sections 1 and 8 accordingly.
 *        No API change; no ABI change.
 *   1.4  documentation-only: re-segment the docs into 5 Parts (Foundations,
 *        Scoring mechanics, Managing multiple tasks, Operational reference,
 *        Appendix), renumber sections 0..20, and remap every cross-reference.
 *        No API change; no ABI change.
 */
#ifndef OPERATIONAL_FACTOR_MODEL_H
#define OPERATIONAL_FACTOR_MODEL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OFM_MAX_FACTORS 16
#define OFM_DOMAIN_COUNT 3
#define OFM_COMPUTE_FACTOR_COUNT 4

typedef enum {
    OFM_BENEFIT = 0, /* larger raw value maps to a larger score */
    OFM_COST    = 1, /* smaller raw value maps to a larger score */
    OFM_TARGET  = 2  /* values closer to target map to a larger score */
} OfmDirection;

typedef enum {
    OFM_SUM           = 0,
    OFM_WEIGHTED_SUM  = 1,
    OFM_MEAN          = 2,
    OFM_WEIGHTED_MEAN = 3
} OfmAggregate;

typedef enum {
    OFM_OK      =  0, /* success */
    OFM_EMPTY   =  1, /* no usable input; the double out-param is NAN */
    OFM_INVALID = -1  /* invalid arguments; outputs are NAN / untouched */
} OfmStatus;

typedef struct {
    const char *name;   /* non-empty identifier */
    double minimum;     /* finite; clip bound */
    double maximum;     /* finite; > minimum */
    double target;      /* used only by OFM_TARGET; within [minimum, maximum] */
    double weight;      /* finite, >= 0; zero weight drops out of weighted_mean */
    OfmDirection direction;
} OfmFactorSpec;

typedef struct {
    const char *name;             /* non-empty identifier */
    const OfmFactorSpec *factors; /* factor_count entries */
    size_t factor_count;          /* 1 .. OFM_MAX_FACTORS */
} OfmDomainSpec;

typedef struct {
    double normalized[OFM_MAX_FACTORS]; /* valid where present[i] != 0 */
    unsigned char present[OFM_MAX_FACTORS];
    size_t factor_count;  /* equals domain->factor_count */
    size_t factors_used;  /* present and successfully normalized */
    double coverage;      /* factors_used / factor_count, [0, 1] */
    double sum;           /* unweighted sum of used scores */
    double weighted_sum;  /* sum of score * weight */
    double mean;          /* NAN if factors_used == 0 */
    double weighted_mean; /* NAN if the used weights sum to 0 */
} OfmGroupScore;

typedef struct {
    double operation_count;
    double memory_bytes;
    double runtime_ms;
    double energy_mj;
} OfmComputeUsage;

typedef struct {
    double operation_budget;    /* > 0 */
    double memory_budget_bytes; /* > 0 */
    double runtime_budget_ms;   /* > 0 */
    double energy_budget_mj;    /* > 0 */
    double penalty_strength;    /* [0, 1] */
    const double *dimension_weights; /* optional: NULL = equal weights;
        entries must be finite and >= 0, and at least one present dimension
        must carry a positive weight */
} OfmComputeBudget;

typedef struct {
    double normalized[OFM_COMPUTE_FACTOR_COUNT]; /* usage/budget clipped to [0, 1] */
    double mean_cost;             /* weighted mean over used dimensions; 0 if none */
    double adjustment_multiplier; /* 1 - penalty_strength * mean_cost, [0, 1] */
    double adjusted_score;        /* base_score * adjustment_multiplier */
    size_t factors_used;
    unsigned char over_budget[OFM_COMPUTE_FACTOR_COUNT]; /* usage exceeded budget */
    double coverage;              /* factors_used / OFM_COMPUTE_FACTOR_COUNT */
} OfmComputeScore;

/* Built-in example domains (placeholder bounds; review before use). */
const OfmDomainSpec *ofm_default_domains(size_t *count);

/* Normalize one raw value into [0, 1].  *was_clipped (optional) reports
 * whether raw_value fell outside [minimum, maximum].  Returns OFM_OK or
 * OFM_INVALID; *score is written only on success. */
int ofm_normalize(const OfmFactorSpec *spec, double raw_value,
                  double *score, int *was_clipped);

/* Normalize and aggregate one domain.  All-or-nothing: *out is untouched
 * when the return value is not OFM_OK. */
int ofm_score_group(const OfmDomainSpec *domain,
                    const double *raw_values,
                    const unsigned char *present, /* NULL = all present */
                    OfmGroupScore *out);

/* Aggregate already-normalized values.  SUM/MEAN ignore weights;
 * WEIGHTED_* use them (NULL = equal weights; finite, >= 0 required).
 * Returns OFM_OK, OFM_EMPTY (*out = NAN), or OFM_INVALID (*out = NAN). */
int ofm_aggregate_ex(const double *values, const double *weights,
                     const unsigned char *present, size_t count,
                     OfmAggregate mode, double *out);

/* Legacy convenience wrapper: NAN on OFM_EMPTY or OFM_INVALID. */
double ofm_aggregate(const double *values, const double *weights,
                     const unsigned char *present, size_t count,
                     OfmAggregate mode);

/* Compute-resource adjustment of a base score in [0, 1].  All-or-nothing. */
int ofm_adjust_for_compute(double base_score,
                           const OfmComputeUsage *usage,
                           const OfmComputeBudget *budget,
                           const unsigned char present[OFM_COMPUTE_FACTOR_COUNT], /* NULL = all */
                           OfmComputeScore *out);

/* Introspection for the compute dimensions. */
const char *ofm_compute_factor_name(size_t index);
size_t ofm_compute_factor_count(void);

#ifdef __cplusplus
}
#endif

#endif /* OPERATIONAL_FACTOR_MODEL_H */
/* ............................................................................................................................................................................................................................................................................................. */
/* .............................................................................................. */
