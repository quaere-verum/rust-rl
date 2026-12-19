//! Fast-path root planning, collision-safe deterministic evaluation caching,
//! optional batched policy/value evaluator boundaries, and structured decision records.
//!
//! All algorithms here are game-agnostic and strictly respect public-information
//! boundaries. Deterministic caching is strictly opt-in via
//! [`ContinuationSemantics::DeterministicExact`] and is never applied to
//! stochastic rollouts or imperfect-information particle sampling.

use super::{
    ActionEstimate, PlanStatus, PlanningWork,
    guidance::{ValueGuide, validate_prior, validate_support},
    targets::PolicyTarget,
};
use crate::{
    Result,
    core::ensure,
    models::predictive::{PlanningReturns, PredictiveModel, ReturnObjective},
};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    num::{NonZeroU16, NonZeroU32, NonZeroUsize},
    time::{Duration, Instant},
};

/// End-to-end decision timer created at the start of a planning decision
/// (before observation encoding, candidate proposal, inference, or simulation).
#[derive(Debug, Clone, Copy)]
pub struct DecisionTimer {
    started: Instant,
    budget: Option<Duration>,
    deadline: Option<Instant>,
}

impl DecisionTimer {
    /// Start an end-to-end decision timer with an optional hard wall-clock budget.
    pub fn start(budget: Option<Duration>) -> Self {
        let started = Instant::now();
        let deadline = budget.map(|limit| started.checked_add(limit).unwrap_or(started));
        Self {
            started,
            budget,
            deadline,
        }
    }

    #[inline]
    pub fn started(&self) -> Instant {
        self.started
    }

    #[inline]
    pub fn budget(&self) -> Option<Duration> {
        self.budget
    }

    #[inline]
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    #[inline]
    pub fn is_expired(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    /// Strict zero-slack deadline miss predicate: true whenever elapsed exceeds budget.
    #[inline]
    pub fn is_strict_miss(&self, elapsed: Duration) -> bool {
        self.budget.is_some_and(|limit| elapsed > limit)
    }

    #[inline]
    pub fn remaining(&self) -> Option<Duration> {
        self.deadline
            .map(|d| d.saturating_duration_since(Instant::now()))
    }
}

/// Declares whether hypothetical transitions and rollout continuations are strictly
/// deterministic from an exact root state, or involve stochastic sampling / hidden particles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ContinuationSemantics {
    /// Exact deterministic simulator fork + deterministic continuation policy.
    /// Equivalent `(scope, state, action)` evaluations produce identical returns.
    DeterministicExact,
    /// Stochastic dynamics, stochastic rollout policy, or hidden particle sampling.
    /// Repeated evaluations are independent draws and MUST NEVER be memoized.
    StochasticOrImperfectInfo,
}

/// Reason a planning call stopped and produced its selected action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    /// All requested candidate evaluations / simulations finished.
    Completed,
    /// End-to-end wall-clock budget expired before finishing all candidates.
    TimeBudgetExpired,
    /// Configured transition / simulation / value-eval work cap reached.
    WorkBudgetExpired,
    /// Remaining unevaluated or active candidates were provably dominated by a valid upper bound.
    ExactBoundPruned,
    /// Trivial single-action support returned directly without search.
    SingleAction,
    /// Empty legal action support.
    NoCandidates,
    /// Model or evaluator returned an error; safe legal fallback returned if available.
    ModelFailure,
}

/// Per-candidate telemetry inside a [`DecisionRecord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateRecord<A> {
    pub action: A,
    pub prior: f64,
    pub estimated_return: Option<f64>,
    pub upper_bound: Option<f64>,
    pub visits: u32,
    /// Completed evaluations computed directly (not served from deterministic cache).
    pub fresh_evaluations: u32,
    /// Evaluations served from an equivalence-preserving deterministic cache or alias match.
    pub cache_hits: u32,
    /// Simulated transitions consumed on behalf of this candidate.
    pub transitions: u32,
    /// True if eliminated cleanly by a valid upper bound before reaching termination.
    pub pruned_by_bound: bool,
    /// True if an in-progress evaluation was discarded due to budget/deadline expiry.
    pub discarded_incomplete: bool,
}

/// Structured planning decision receipt suitable for deployment logging,
/// strict real-time auditing, and downstream policy-improvement target extraction (B2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRecord<A> {
    pub planner: &'static str,
    pub continuation: ContinuationSemantics,
    pub selected: Option<A>,
    pub fallback_action: Option<A>,
    pub used_fallback: bool,
    pub stop_reason: StopReason,
    pub status: PlanStatus,
    pub failure: Option<String>,
    pub candidates: Vec<CandidateRecord<A>>,
    pub work: PlanningWork,
    pub truncated_rollouts: u32,
    pub discarded_incomplete: u32,
    pub value_evals: u32,
    pub elapsed: Duration,
    pub budget_limit: Option<Duration>,
    /// True strictly when `budget_limit.is_some_and(|limit| elapsed > limit)` (zero slack).
    pub strict_deadline_miss: bool,
}

impl<A: Clone + PartialEq> DecisionRecord<A> {
    /// Extract standard [`ActionEstimate`] rows for all fully evaluated candidates (`visits > 0`).
    pub fn action_estimates(&self) -> Vec<ActionEstimate<A>> {
        self.candidates
            .iter()
            .filter_map(|c| {
                let value = c.estimated_return?;
                (c.visits > 0).then(|| ActionEstimate {
                    action: c.action.clone(),
                    value,
                    upper_bound: c.upper_bound,
                    visits: Some(c.visits),
                })
            })
            .collect()
    }

    /// Ordered feasible action slice matching [`Self::candidates`].
    pub fn feasible_actions(&self) -> Vec<A> {
        self.candidates.iter().map(|c| c.action.clone()).collect()
    }

    /// Ordered prior slice matching [`Self::candidates`].
    pub fn priors(&self) -> Vec<f64> {
        self.candidates.iter().map(|c| c.prior).collect()
    }

    /// Build a B2 policy-improvement target via MPO E-step over candidate action values.
    /// Requires all candidates to have at least `minimum_visits` completed evaluations.
    pub fn policy_target_from_values(
        &self,
        epsilon: f64,
        minimum_visits: NonZeroU32,
    ) -> Result<PolicyTarget> {
        let feasible = self.feasible_actions();
        let priors = self.priors();
        let estimates = self.action_estimates();
        PolicyTarget::from_action_values(&feasible, &estimates, &priors, epsilon, minimum_visits)
    }

    /// Build a B2 policy-improvement target from completed visit counts.
    pub fn policy_target_from_visits(&self, temperature: f64) -> Result<PolicyTarget> {
        let feasible = self.feasible_actions();
        let estimates = self.action_estimates();
        PolicyTarget::from_visits(&feasible, &estimates, temperature)
    }

    /// Estimated advantage of `selected` over `fallback_action` when both were evaluated.
    pub fn selected_advantage(&self) -> Option<f64> {
        let sel = self.selected.as_ref()?;
        let fb = self.fallback_action.as_ref()?;
        let q_sel = self
            .candidates
            .iter()
            .find(|c| &c.action == sel)?
            .estimated_return?;
        let q_fb = self
            .candidates
            .iter()
            .find(|c| &c.action == fb)?
            .estimated_return?;
        Some(q_sel - q_fb)
    }
}

/// Optional batched policy-action evaluator boundary for rollout continuations.
///
/// Downstream neural kernel backends (e.g. B4) can implement [`Self::choose_batch`]
/// to evaluate all compacted active rollout lanes together without modifying search.
pub trait BatchedPolicyEvaluator<C, A> {
    fn choose_one(&self, context: &C, rng: &mut u64) -> Result<Option<A>>;

    fn choose_batch(&self, contexts: &[&C], rngs: &mut [u64]) -> Result<Vec<Option<A>>> {
        ensure(
            contexts.len() == rngs.len(),
            "batched policy evaluator rng stream count mismatch",
        )?;
        let mut out = Vec::with_capacity(contexts.len());
        for (ctx, rng) in contexts.iter().zip(rngs.iter_mut()) {
            out.push(self.choose_one(ctx, rng)?);
        }
        Ok(out)
    }
}

/// Optional batched public leaf-value evaluator boundary.
///
/// Downstream learned evaluation modules (e.g. B3) or batched neural kernels (B4)
/// can implement [`Self::values_batch`] to score all active cutoff leaves in one pass.
pub trait BatchedValueEvaluator<C> {
    fn values_batch(
        &self,
        contexts: &[&C],
        remaining: &[u16],
        returns: &PlanningReturns,
    ) -> Result<Vec<f64>>;
}

/// Adapter letting any existing [`ValueGuide`] satisfy [`BatchedValueEvaluator`].
pub struct SequentialValueBatch<'a, G: ValueGuide<C> + ?Sized, C> {
    guide: &'a G,
    _marker: std::marker::PhantomData<fn(&C)>,
}

impl<'a, G: ValueGuide<C> + ?Sized, C> SequentialValueBatch<'a, G, C> {
    pub fn new(guide: &'a G) -> Self {
        Self {
            guide,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<G: ValueGuide<C> + ?Sized, C> BatchedValueEvaluator<C> for SequentialValueBatch<'_, G, C> {
    fn values_batch(
        &self,
        contexts: &[&C],
        remaining: &[u16],
        returns: &PlanningReturns,
    ) -> Result<Vec<f64>> {
        ensure(
            contexts.len() == remaining.len(),
            "batched value evaluator remaining-depth length mismatch",
        )?;
        let mut out = Vec::with_capacity(contexts.len());
        for (ctx, &rem) in contexts.iter().zip(remaining) {
            out.push(self.guide.value(ctx, rem, returns)?);
        }
        Ok(out)
    }
}

/// Full semantic scope required to make a deterministic evaluation cache key valid.
///
/// Any change in policy parameters/version, horizon, reward objective, discount factor,
/// or rollout continuation policy produces a distinct scope key so stale entries can
/// never be returned across mismatched settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicCacheScope {
    pub policy_id: u64,
    pub horizon: u16,
    pub objective: ReturnObjective,
    pub gamma_bits: u64,
    pub continuation_id: u64,
}

impl Hash for DeterministicCacheScope {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.policy_id.hash(state);
        self.horizon.hash(state);
        match self.objective {
            ReturnObjective::Physical => 0u8.hash(state),
            ReturnObjective::PhysicalVersioned(id) => {
                1u8.hash(state);
                id.hash(state);
            }
            ReturnObjective::Surrogate(id) => {
                2u8.hash(state);
                id.hash(state);
            }
        }
        self.gamma_bits.hash(state);
        self.continuation_id.hash(state);
    }
}

impl DeterministicCacheScope {
    pub fn new(
        policy_id: u64,
        horizon: u16,
        returns: PlanningReturns,
        continuation_id: u64,
    ) -> Result<Self> {
        returns.validate()?;
        // Canonicalize -0.0 and +0.0 to identical bit representation.
        let canonical_gamma = if returns.gamma == 0.0 {
            0.0_f64
        } else {
            returns.gamma
        };
        Ok(Self {
            policy_id,
            horizon,
            objective: returns.objective,
            gamma_bits: canonical_gamma.to_bits(),
            continuation_id,
        })
    }
}

/// Complete collision-safe cache key storing the full canonical state and action
/// (`Eq`), never relying solely on a truncated hash digest.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeterministicCacheKey<S, A> {
    pub scope: DeterministicCacheScope,
    pub state: S,
    pub action: A,
}

/// Cached outcome of one complete deterministic evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeterministicCacheEntry {
    pub value: f64,
    pub truncated: bool,
    pub transitions: u32,
}

/// Collision-safe, scope-keyed cache for strictly deterministic planning evaluations.
///
/// Lookup and insertion verify [`ContinuationSemantics::DeterministicExact`] on every
/// operation and refuse to store or return entries under stochastic or imperfect-info
/// semantics. Bucket collisions in `HashMap` are always resolved by full `Eq` on
/// `(scope, state, action)`.
#[derive(Debug, Clone)]
pub struct DeterministicEvalCache<S, A> {
    entries: HashMap<DeterministicCacheKey<S, A>, DeterministicCacheEntry>,
    max_entries: usize,
    hits: u64,
    misses: u64,
}

impl<S: Eq + Hash, A: Eq + Hash> Default for DeterministicEvalCache<S, A> {
    fn default() -> Self {
        Self::new(65_536)
    }
}

impl<S: Eq + Hash, A: Eq + Hash> DeterministicEvalCache<S, A> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries: max_entries.max(1),
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Remove all cached entries belonging to `policy_id`.
    pub fn invalidate_policy(&mut self, policy_id: u64) {
        self.entries.retain(|k, _| k.scope.policy_id != policy_id);
    }

    /// Remove all cached entries matching `scope`.
    pub fn invalidate_scope(&mut self, scope: DeterministicCacheScope) {
        self.entries.retain(|k, _| k.scope != scope);
    }

    pub fn get(
        &mut self,
        semantics: ContinuationSemantics,
        key: &DeterministicCacheKey<S, A>,
    ) -> Option<DeterministicCacheEntry> {
        if semantics != ContinuationSemantics::DeterministicExact {
            return None;
        }
        if let Some(&entry) = self.entries.get(key) {
            self.hits += 1;
            Some(entry)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(
        &mut self,
        semantics: ContinuationSemantics,
        key: DeterministicCacheKey<S, A>,
        entry: DeterministicCacheEntry,
    ) {
        if semantics != ContinuationSemantics::DeterministicExact || !entry.value.is_finite() {
            return;
        }
        if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
            self.entries.clear();
        }
        self.entries.insert(key, entry);
    }
}

/// Helper hashing any `Hash` type with SipHash-like std `DefaultHasher` when callers
/// want a fast fingerprint alongside full `Eq` keys.
pub fn stable_key_hash<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Optional leaf value cutoff for fast-path evaluators.
pub struct BatchedValueCutoff<'a, C> {
    pub depth: NonZeroU16,
    pub evaluator: &'a dyn BatchedValueEvaluator<C>,
}

/// Configuration shared by [`evaluate_deterministic_once`] and [`evaluate_batched_lanes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastEvalConfig {
    pub max_depth: NonZeroU16,
    pub gamma: f64,
    pub max_transitions: NonZeroU32,
    pub max_value_evals: Option<NonZeroU32>,
    /// Number of independent samples per root candidate. Must be 1 for
    /// [`ContinuationSemantics::DeterministicExact`] unless explicitly testing variance.
    pub samples_per_candidate: NonZeroU32,
    /// Number of root lanes stepped together per wave in [`evaluate_batched_lanes`].
    pub wave_size: NonZeroUsize,
    pub continuation: ContinuationSemantics,
}

impl FastEvalConfig {
    pub fn deterministic_once(
        max_depth: NonZeroU16,
        gamma: f64,
        max_transitions: NonZeroU32,
    ) -> Self {
        Self {
            max_depth,
            gamma,
            max_transitions,
            max_value_evals: None,
            samples_per_candidate: NonZeroU32::MIN,
            wave_size: NonZeroUsize::MAX,
            continuation: ContinuationSemantics::DeterministicExact,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure(
            self.max_depth.get() <= super::pomcp::MAX_TREE_DEPTH
                && (0.0..=1.0).contains(&self.gamma)
                && self.gamma.is_finite(),
            "invalid FastEvalConfig max_depth or gamma",
        )
    }
}

/// Select the legal fallback index: first candidate attaining the highest valid prior
/// (ties broken in feasible-action order).
fn fallback_index(priors: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..priors.len() {
        if priors[i] > priors[best] {
            best = i;
        }
    }
    best
}

/// Pick the best fully supported candidate (`visits > 0`, `estimated_return.is_some()`),
/// breaking exact ties stably by earliest feasible index (matching POMCP `stable_max`).
fn best_completed_index<A>(candidates: &[CandidateRecord<A>]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, c) in candidates.iter().enumerate() {
        if c.visits > 0
            && let Some(v) = c.estimated_return
            && best.is_none_or(|(_, bv)| v > bv)
        {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i)
}

/// Optional valid upper-bound callback `(context, acc_reward, acc_discount) -> Option<upper_bound>`.
pub type UpperBoundFn<'a, C> = &'a dyn Fn(&C, f64, f64) -> Option<f64>;

/// Optional post-step canonical state key extractor for exact deterministic alias deduplication.
pub type PostStepKeyFn<'a, C, H, K> = &'a dyn Fn(&C, &H) -> Option<K>;

/// Borrowed deterministic evaluation cache bound to a validated scope, canonical
/// root state key, and caller-provided canonical action key extractor.
///
/// Accepting an action-key extractor means `evaluate_deterministic_once` works for
/// any `PlanningModel` whose `Action` implements `Clone + Eq` without requiring `Hash`.
pub struct DeterministicCacheBind<'a, S, K, A> {
    pub cache: &'a mut DeterministicEvalCache<S, K>,
    pub scope: DeterministicCacheScope,
    pub state: S,
    pub action_key: &'a dyn Fn(&A) -> K,
}

/// Reference deterministic evaluator: rolls each distinct feasible candidate to
/// termination (or configured value cutoff) at most once under a fixed deterministic
/// continuation, checking the end-to-end [`DecisionTimer`] at every single step.
///
/// Incomplete trajectories interrupted by the timer or transition cap are discarded
/// cleanly and never corrupt candidate estimates. Always returns a legal action
/// (falling back to the highest-prior feasible candidate when zero rollouts finish).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_deterministic_once<M, S, K>(
    model: &M,
    root: &M::Context,
    feasible: &[M::Action],
    priors: &[f64],
    config: FastEvalConfig,
    timer: DecisionTimer,
    rng: &mut ChaCha8Rng,
    value_cutoff: Option<BatchedValueCutoff<'_, M::Context>>,
    upper_bound: Option<UpperBoundFn<'_, M::Context>>,
    mut cache: Option<DeterministicCacheBind<'_, S, K, M::Action>>,
) -> Result<DecisionRecord<M::Action>>
where
    M: PredictiveModel,
    S: Clone + Eq + Hash,
    K: Eq + Hash,
{
    config.validate()?;
    ensure(
        config.continuation == ContinuationSemantics::DeterministicExact,
        "evaluate_deterministic_once requires DeterministicExact semantics",
    )?;
    let returns = model.planning_returns();
    ensure(
        returns.gamma == config.gamma,
        "evaluate_deterministic_once discount differs from model return contract",
    )?;
    if let Some(ref vc) = value_cutoff {
        ensure(
            vc.depth < config.max_depth,
            "value cutoff must precede max_depth",
        )?;
    }

    if feasible.is_empty() {
        let elapsed = timer.elapsed();
        return Ok(DecisionRecord {
            planner: "deterministic_eval_once",
            continuation: config.continuation,
            selected: None,
            fallback_action: None,
            used_fallback: false,
            stop_reason: StopReason::NoCandidates,
            status: PlanStatus::NoAction,
            failure: None,
            candidates: Vec::new(),
            work: PlanningWork::default(),
            truncated_rollouts: 0,
            discarded_incomplete: 0,
            value_evals: 0,
            elapsed,
            budget_limit: timer.budget(),
            strict_deadline_miss: timer.is_strict_miss(elapsed),
        });
    }
    validate_prior(feasible, priors)?;

    let fb_idx = fallback_index(priors);
    let fallback_action = feasible[fb_idx].clone();
    let mut candidates: Vec<CandidateRecord<M::Action>> = feasible
        .iter()
        .zip(priors)
        .map(|(a, &p)| CandidateRecord {
            action: a.clone(),
            prior: p,
            estimated_return: None,
            upper_bound: None,
            visits: 0,
            fresh_evaluations: 0,
            cache_hits: 0,
            transitions: 0,
            pruned_by_bound: false,
            discarded_incomplete: false,
        })
        .collect();

    if feasible.len() == 1 {
        let elapsed = timer.elapsed();
        return Ok(DecisionRecord {
            planner: "deterministic_eval_once",
            continuation: config.continuation,
            selected: Some(fallback_action.clone()),
            fallback_action: Some(fallback_action),
            used_fallback: true,
            stop_reason: StopReason::SingleAction,
            status: PlanStatus::Exact,
            failure: None,
            candidates,
            work: PlanningWork::default(),
            truncated_rollouts: 0,
            discarded_incomplete: 0,
            value_evals: 0,
            elapsed,
            budget_limit: timer.budget(),
            strict_deadline_miss: timer.is_strict_miss(elapsed),
        });
    }

    let mut work = PlanningWork {
        expansions: 1,
        ..PlanningWork::default()
    };
    let mut truncated_rollouts = 0u32;
    let mut discarded_incomplete = 0u32;
    let mut value_evals = 0u32;
    let mut stop_reason = StopReason::Completed;
    let mut failure: Option<String> = None;
    let mut candidate_rng = rng.clone();

    let mut best_done: Option<(usize, f64)> = None;

    for idx in 0..feasible.len() {
        if timer.is_expired() {
            stop_reason = StopReason::TimeBudgetExpired;
            break;
        }
        if work.transitions >= config.max_transitions.get() {
            stop_reason = StopReason::WorkBudgetExpired;
            break;
        }

        // Check collision-safe deterministic evaluation cache first.
        if let Some(ref mut cb) = cache {
            let key = DeterministicCacheKey {
                scope: cb.scope,
                state: cb.state.clone(),
                action: (cb.action_key)(&feasible[idx]),
            };
            if let Some(entry) = cb.cache.get(config.continuation, &key) {
                work.cache_hits += 1;
                work.simulations += 1;
                if entry.truncated {
                    truncated_rollouts += 1;
                }
                let rec = &mut candidates[idx];
                rec.estimated_return = Some(entry.value);
                rec.visits = 1;
                rec.cache_hits = 1;
                if best_done.is_none_or(|(_, bv)| entry.value > bv) {
                    best_done = Some((idx, entry.value));
                }
                continue;
            }
        }

        let mut hidden = match model.sample_root(root, &mut candidate_rng) {
            Ok(h) => h,
            Err(err) => {
                stop_reason = StopReason::ModelFailure;
                failure = Some(err.to_string());
                break;
            }
        };
        let mut ctx = root.clone();
        let mut acc_reward = 0.0_f64;
        let mut acc_discount = 1.0_f64;
        let mut cand_trans = 0u32;
        let mut completed = false;
        let mut truncated = false;
        let mut pruned = false;
        let mut pruned_ub: Option<f64> = None;
        let mut failed = false;

        for depth in 0..config.max_depth.get() {
            if timer.is_expired() {
                stop_reason = StopReason::TimeBudgetExpired;
                break;
            }
            if let Some(ref vc) = value_cutoff
                && depth >= vc.depth.get()
            {
                if config
                    .max_value_evals
                    .is_some_and(|cap| value_evals >= cap.get())
                {
                    stop_reason = StopReason::WorkBudgetExpired;
                    break;
                }
                let is_term = match model.is_terminal(&ctx) {
                    Some(t) => t,
                    None => {
                        let mut acts = Vec::new();
                        model.actions(&ctx, &mut acts);
                        acts.is_empty()
                    }
                };
                if is_term {
                    completed = true;
                    break;
                }
                value_evals += 1;
                let rem = config.max_depth.get() - depth;
                match vc.evaluator.values_batch(&[&ctx], &[rem], &returns) {
                    Ok(vals) if vals.len() == 1 && vals[0].is_finite() => {
                        acc_reward += acc_discount * vals[0];
                        completed = true;
                        break;
                    }
                    Ok(_) => {
                        stop_reason = StopReason::ModelFailure;
                        failure = Some("batched value cutoff returned invalid value".into());
                        failed = true;
                        break;
                    }
                    Err(err) => {
                        stop_reason = StopReason::ModelFailure;
                        failure = Some(err.to_string());
                        failed = true;
                        break;
                    }
                }
            }

            let action = if depth == 0 {
                feasible[idx].clone()
            } else {
                match model.rollout(&ctx) {
                    Some(a) => a,
                    None => {
                        completed = true;
                        break;
                    }
                }
            };

            if work.transitions >= config.max_transitions.get() {
                stop_reason = StopReason::WorkBudgetExpired;
                break;
            }
            work.transitions += 1;
            cand_trans += 1;

            let tr = match model.simulate(&ctx, &mut hidden, &action, &mut candidate_rng) {
                Ok(tr) => tr,
                Err(err) => {
                    stop_reason = StopReason::ModelFailure;
                    failure = Some(err.to_string());
                    failed = true;
                    break;
                }
            };
            if !tr.reward.is_finite() {
                stop_reason = StopReason::ModelFailure;
                failure = Some("nonfinite simulated reward".into());
                failed = true;
                break;
            }
            acc_reward += acc_discount * tr.reward;
            acc_discount *= config.gamma.powi(i32::from(tr.duration.get()));
            if !acc_reward.is_finite() {
                stop_reason = StopReason::ModelFailure;
                failure = Some("simulated return overflow".into());
                failed = true;
                break;
            }

            let Some(next_ctx) = tr.next else {
                completed = true;
                break;
            };
            ctx = next_ctx;

            // Lossless valid upper-bound pruning: if an already-completed candidate
            // strictly dominates this trajectory's mathematical upper bound (or ties
            // with an earlier feasible index), stop immediately.
            if let (Some(ub_fn), Some((best_idx, best_val))) = (upper_bound, best_done)
                && let Some(ub) = ub_fn(&ctx, acc_reward, acc_discount)
                && ub.is_finite()
                && (ub < best_val || (ub <= best_val && idx > best_idx))
            {
                pruned = true;
                pruned_ub = Some(ub);
                break;
            }

            if depth + 1 == config.max_depth.get() {
                truncated = true;
                completed = true;
            }
        }

        candidates[idx].transitions += cand_trans;

        if failed {
            candidates[idx].discarded_incomplete = true;
            discarded_incomplete += 1;
            break;
        }
        if pruned {
            candidates[idx].pruned_by_bound = true;
            candidates[idx].upper_bound = pruned_ub;
            work.simulations += 1;
            continue;
        }
        if !completed {
            candidates[idx].discarded_incomplete = true;
            discarded_incomplete += 1;
            break;
        }

        work.simulations += 1;
        if truncated {
            truncated_rollouts += 1;
        }
        candidates[idx].estimated_return = Some(acc_reward);
        candidates[idx].visits = 1;
        candidates[idx].fresh_evaluations = 1;
        if best_done.is_none_or(|(_, bv)| acc_reward > bv) {
            best_done = Some((idx, acc_reward));
        }

        if let Some(ref mut cb) = cache {
            let key = DeterministicCacheKey {
                scope: cb.scope,
                state: cb.state.clone(),
                action: (cb.action_key)(&feasible[idx]),
            };
            cb.cache.insert(
                config.continuation,
                key,
                DeterministicCacheEntry {
                    value: acc_reward,
                    truncated,
                    transitions: cand_trans,
                },
            );
        }
    }

    if stop_reason != StopReason::ModelFailure {
        *rng = candidate_rng;
    }

    let best_idx = best_completed_index(&candidates);
    let used_fallback = best_idx.is_none();
    let selected = best_idx
        .map(|i| feasible[i].clone())
        .unwrap_or_else(|| fallback_action.clone());

    let any_pruned = candidates.iter().any(|c| c.pruned_by_bound);
    let all_resolved = candidates.iter().all(|c| c.visits > 0 || c.pruned_by_bound);
    if stop_reason == StopReason::Completed && any_pruned && all_resolved {
        stop_reason = StopReason::ExactBoundPruned;
    }

    let status = match stop_reason {
        StopReason::ModelFailure => PlanStatus::Failed,
        StopReason::Completed | StopReason::ExactBoundPruned => {
            if value_cutoff.is_none() && truncated_rollouts == 0 {
                PlanStatus::Exact
            } else {
                PlanStatus::Approximate
            }
        }
        StopReason::TimeBudgetExpired | StopReason::WorkBudgetExpired => PlanStatus::Exhausted,
        StopReason::SingleAction => PlanStatus::Exact,
        StopReason::NoCandidates => PlanStatus::NoAction,
    };

    let elapsed = timer.elapsed();
    Ok(DecisionRecord {
        planner: "deterministic_eval_once",
        continuation: config.continuation,
        selected: Some(selected),
        fallback_action: Some(fallback_action),
        used_fallback,
        stop_reason,
        status,
        failure,
        candidates,
        work,
        truncated_rollouts,
        discarded_incomplete,
        value_evals,
        elapsed,
        budget_limit: timer.budget(),
        strict_deadline_miss: timer.is_strict_miss(elapsed),
    })
}

/// Batched, active-lane-compacted root evaluator supporting both deterministic exact
/// rollouts and stochastic / imperfect-information rollouts.
///
/// - Calls `policy_eval.choose_batch` on only the live compacted lanes at each tick.
/// - Calls `value_cutoff.evaluator.values_batch` in one batch when lanes reach cutoff.
/// - Deduplicates identical post-step-1 canonical states ONLY when
///   `config.continuation == ContinuationSemantics::DeterministicExact`.
/// - Never equates repeated stochastic samples or distinct hidden particles.
/// - Checks [`DecisionTimer`] before every wave step and cleanly discards unfinished lanes.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_batched_lanes<M, P, K>(
    model: &M,
    root: &M::Context,
    feasible: &[M::Action],
    priors: &[f64],
    config: FastEvalConfig,
    timer: DecisionTimer,
    rng: &mut ChaCha8Rng,
    policy_eval: &P,
    value_cutoff: Option<BatchedValueCutoff<'_, M::Context>>,
    upper_bound: Option<UpperBoundFn<'_, M::Context>>,
    post_step_dedup_key: Option<PostStepKeyFn<'_, M::Context, M::Hidden, K>>,
) -> Result<DecisionRecord<M::Action>>
where
    M: PredictiveModel,
    P: BatchedPolicyEvaluator<M::Context, M::Action> + ?Sized,
    K: Eq + Hash,
{
    config.validate()?;
    let returns = model.planning_returns();
    ensure(
        returns.gamma == config.gamma,
        "evaluate_batched_lanes discount differs from model return contract",
    )?;
    if let Some(ref vc) = value_cutoff {
        ensure(
            vc.depth < config.max_depth,
            "value cutoff must precede max_depth",
        )?;
    }

    if feasible.is_empty() {
        let elapsed = timer.elapsed();
        return Ok(DecisionRecord {
            planner: "batched_lane_eval",
            continuation: config.continuation,
            selected: None,
            fallback_action: None,
            used_fallback: false,
            stop_reason: StopReason::NoCandidates,
            status: PlanStatus::NoAction,
            failure: None,
            candidates: Vec::new(),
            work: PlanningWork::default(),
            truncated_rollouts: 0,
            discarded_incomplete: 0,
            value_evals: 0,
            elapsed,
            budget_limit: timer.budget(),
            strict_deadline_miss: timer.is_strict_miss(elapsed),
        });
    }
    validate_prior(feasible, priors)?;

    let fb_idx = fallback_index(priors);
    let fallback_action = feasible[fb_idx].clone();
    let mut candidates: Vec<CandidateRecord<M::Action>> = feasible
        .iter()
        .zip(priors)
        .map(|(a, &p)| CandidateRecord {
            action: a.clone(),
            prior: p,
            estimated_return: None,
            upper_bound: None,
            visits: 0,
            fresh_evaluations: 0,
            cache_hits: 0,
            transitions: 0,
            pruned_by_bound: false,
            discarded_incomplete: false,
        })
        .collect();

    if feasible.len() == 1 {
        let elapsed = timer.elapsed();
        return Ok(DecisionRecord {
            planner: "batched_lane_eval",
            continuation: config.continuation,
            selected: Some(fallback_action.clone()),
            fallback_action: Some(fallback_action),
            used_fallback: true,
            stop_reason: StopReason::SingleAction,
            status: PlanStatus::Exact,
            failure: None,
            candidates,
            work: PlanningWork::default(),
            truncated_rollouts: 0,
            discarded_incomplete: 0,
            value_evals: 0,
            elapsed,
            budget_limit: timer.budget(),
            strict_deadline_miss: timer.is_strict_miss(elapsed),
        });
    }

    let is_det = config.continuation == ContinuationSemantics::DeterministicExact;
    let samples = if is_det {
        1
    } else {
        config.samples_per_candidate.get()
    };

    // Build flat schedule of (cand_idx, sample_idx) jobs in round-robin passes so
    // every candidate gets sample 0 before any candidate gets sample 1.
    let mut jobs: Vec<(usize, u32)> = Vec::with_capacity(feasible.len() * samples as usize);
    for s in 0..samples {
        for c_idx in 0..feasible.len() {
            jobs.push((c_idx, s));
        }
    }

    let mut work = PlanningWork {
        expansions: 1,
        ..PlanningWork::default()
    };
    let mut truncated_rollouts = 0u32;
    let mut discarded_incomplete = 0u32;
    let mut value_evals = 0u32;
    let mut stop_reason = StopReason::Completed;
    let mut failure: Option<String> = None;
    let mut candidate_rng = rng.clone();

    // Only used in `DeterministicExact` mode to share identical post-step-1 continuations.
    struct DedupCompleted {
        tail_value: f64,
        truncated: bool,
    }
    let mut completed_post_states: HashMap<K, DedupCompleted> = HashMap::new();
    let mut best_det_done: Option<(usize, f64)> = None;

    struct ActiveLane<C, H> {
        cand_idx: usize,
        /// Additional candidate indices sharing the exact same post-step-1 state
        /// (with their own immediate `(reward0, discount0)`). Strictly empty unless `is_det`.
        aliases: Vec<(usize, f64, f64)>,
        ctx: C,
        hidden: H,
        r0: f64,
        d0: f64,
        tail_reward: f64,
        tail_discount: f64,
        depth: u16,
        policy_rng: u64,
        dedup_key_idx: Option<usize>,
    }

    let record_sample = |candidates: &mut [CandidateRecord<M::Action>],
                         best_det: &mut Option<(usize, f64)>,
                         cand_idx: usize,
                         val: f64,
                         fresh: bool,
                         is_det: bool| {
        let rec = &mut candidates[cand_idx];
        rec.visits += 1;
        if fresh {
            rec.fresh_evaluations += 1;
        } else {
            rec.cache_hits += 1;
        }
        let prev = rec.estimated_return.unwrap_or(0.0);
        let n = f64::from(rec.visits);
        let mean = ((n - 1.0) / n) * prev + val / n;
        rec.estimated_return = Some(mean);
        if is_det && best_det.is_none_or(|(_, bv)| mean > bv) {
            *best_det = Some((cand_idx, mean));
        }
    };

    let wave_size = config.wave_size.get().min(jobs.len().max(1));
    let mut cursor = 0usize;

    'waves: while cursor < jobs.len() {
        if timer.is_expired() {
            stop_reason = StopReason::TimeBudgetExpired;
            break;
        }
        if work.transitions >= config.max_transitions.get() {
            stop_reason = StopReason::WorkBudgetExpired;
            break;
        }

        let end = (cursor + wave_size).min(jobs.len());
        let wave_jobs = &jobs[cursor..end];
        cursor = end;

        let mut active: Vec<ActiveLane<M::Context, M::Hidden>> =
            Vec::with_capacity(wave_jobs.len());
        let mut wave_keys: Vec<Option<K>> = Vec::new();
        let mut wave_key_to_lane: HashMap<usize, usize> = HashMap::new();
        // Map from hash(K) -> indices in `wave_keys` for intra-wave exact post-step deduplication.
        let mut wave_key_lookup: HashMap<u64, Vec<usize>> = HashMap::new();

        // Step 0: fork and execute each job's root action.
        for &(cand_idx, sample_idx) in wave_jobs {
            if timer.is_expired() {
                stop_reason = StopReason::TimeBudgetExpired;
                break;
            }
            if work.transitions >= config.max_transitions.get() {
                stop_reason = StopReason::WorkBudgetExpired;
                break;
            }

            let mut hidden = match model.sample_root(root, &mut candidate_rng) {
                Ok(h) => h,
                Err(err) => {
                    stop_reason = StopReason::ModelFailure;
                    failure = Some(err.to_string());
                    break;
                }
            };
            work.transitions += 1;
            candidates[cand_idx].transitions += 1;
            let tr =
                match model.simulate(root, &mut hidden, &feasible[cand_idx], &mut candidate_rng) {
                    Ok(tr) => tr,
                    Err(err) => {
                        stop_reason = StopReason::ModelFailure;
                        failure = Some(err.to_string());
                        break;
                    }
                };
            if !tr.reward.is_finite() {
                stop_reason = StopReason::ModelFailure;
                failure = Some("nonfinite simulated reward".into());
                break;
            }
            let d0 = config.gamma.powi(i32::from(tr.duration.get()));
            let Some(next_ctx) = tr.next else {
                work.simulations += 1;
                record_sample(
                    &mut candidates,
                    &mut best_det_done,
                    cand_idx,
                    tr.reward,
                    true,
                    is_det,
                );
                continue;
            };

            if config.max_depth.get() == 1 {
                work.simulations += 1;
                truncated_rollouts += 1;
                record_sample(
                    &mut candidates,
                    &mut best_det_done,
                    cand_idx,
                    tr.reward,
                    true,
                    is_det,
                );
                continue;
            }

            // Lossless upper-bound check right after step 0 (strictly deterministic exact only).
            if is_det
                && let (Some(ub_fn), Some((b_idx, b_val))) = (upper_bound, best_det_done)
                && let Some(ub) = ub_fn(&next_ctx, tr.reward, d0)
                && ub.is_finite()
                && (ub < b_val || (ub <= b_val && cand_idx > b_idx))
            {
                candidates[cand_idx].pruned_by_bound = true;
                candidates[cand_idx].upper_bound = Some(ub);
                work.simulations += 1;
                continue;
            }

            // Post-step-1 exact state deduplication (strictly deterministic exact only!).
            let mut key_slot = None;
            if is_det
                && let Some(key_fn) = post_step_dedup_key
                && let Some(key) = key_fn(&next_ctx, &hidden)
            {
                if let Some(prev) = completed_post_states.get(&key) {
                    let val = tr.reward + d0 * prev.tail_value;
                    work.simulations += 1;
                    work.cache_hits += 1;
                    if prev.truncated {
                        truncated_rollouts += 1;
                    }
                    record_sample(
                        &mut candidates,
                        &mut best_det_done,
                        cand_idx,
                        val,
                        false,
                        is_det,
                    );
                    continue;
                }
                let h = stable_key_hash(&key);
                let existing = wave_key_lookup.get(&h).and_then(|idxs| {
                    idxs.iter()
                        .copied()
                        .find(|&ki| wave_keys[ki].as_ref() == Some(&key))
                });
                if let Some(ki) = existing
                    && let Some(&lane_pos) = wave_key_to_lane.get(&ki)
                {
                    active[lane_pos].aliases.push((cand_idx, tr.reward, d0));
                    continue;
                }
                let ki = wave_keys.len();
                wave_keys.push(Some(key));
                wave_key_lookup.entry(h).or_default().push(ki);
                wave_key_to_lane.insert(ki, active.len());
                key_slot = Some(ki);
            }

            let lane_rng = (cand_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (u64::from(sample_idx) + 1).wrapping_mul(0x517c_c1b7_2722_0a95);
            active.push(ActiveLane {
                cand_idx,
                aliases: Vec::new(),
                ctx: next_ctx,
                hidden,
                r0: tr.reward,
                d0,
                tail_reward: 0.0,
                tail_discount: 1.0,
                depth: 1,
                policy_rng: lane_rng,
                dedup_key_idx: key_slot,
            });
        }

        if stop_reason != StopReason::Completed {
            // Discard any incomplete active lanes cleanly.
            for lane in active.drain(..) {
                candidates[lane.cand_idx].discarded_incomplete = true;
                discarded_incomplete += 1;
                for (a_idx, _, _) in lane.aliases {
                    candidates[a_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                }
            }
            break 'waves;
        }

        // Reusable scratch slices for batched evaluation and lane compaction.
        let mut ctx_refs: Vec<usize> = Vec::with_capacity(active.len());
        let mut batch_rngs: Vec<u64> = Vec::with_capacity(active.len());
        let mut cutoff_indices: Vec<usize> = Vec::new();
        let mut cutoff_rems: Vec<u16> = Vec::new();
        let mut next_active: Vec<ActiveLane<M::Context, M::Hidden>> =
            Vec::with_capacity(active.len());

        // Lockstep continuation rollout loop with immediate active-lane compaction.
        while !active.is_empty() {
            if timer.is_expired() {
                stop_reason = StopReason::TimeBudgetExpired;
                break;
            }

            // 0. Sweep any lanes pushed earlier in the previous tick that are now
            //    strictly dominated by a lane that finished later in that same tick!
            if is_det && let (Some(ub_fn), Some((b_idx, b_val))) = (upper_bound, best_det_done) {
                next_active.clear();
                for lane in active.drain(..) {
                    let total_acc = lane.r0 + lane.d0 * lane.tail_reward;
                    let total_disc = lane.d0 * lane.tail_discount;
                    let primary_pruned = ub_fn(&lane.ctx, total_acc, total_disc).filter(|ub| {
                        ub.is_finite() && (*ub < b_val || (*ub <= b_val && lane.cand_idx > b_idx))
                    });
                    if let Some(p_ub) = primary_pruned {
                        let aliases_all_pruned = lane.aliases.iter().all(|&(a_idx, ar0, ad0)| {
                            let a_acc = ar0 + ad0 * lane.tail_reward;
                            let a_disc = ad0 * lane.tail_discount;
                            ub_fn(&lane.ctx, a_acc, a_disc).is_some_and(|ub| {
                                ub.is_finite() && (ub < b_val || (ub <= b_val && a_idx > b_idx))
                            })
                        });
                        if aliases_all_pruned {
                            candidates[lane.cand_idx].pruned_by_bound = true;
                            candidates[lane.cand_idx].upper_bound = Some(p_ub);
                            work.simulations += 1;
                            for &(a_idx, ar0, ad0) in &lane.aliases {
                                let a_acc = ar0 + ad0 * lane.tail_reward;
                                let a_disc = ad0 * lane.tail_discount;
                                candidates[a_idx].pruned_by_bound = true;
                                candidates[a_idx].upper_bound = ub_fn(&lane.ctx, a_acc, a_disc);
                                work.simulations += 1;
                            }
                            continue;
                        }
                    }
                    next_active.push(lane);
                }
                std::mem::swap(&mut active, &mut next_active);
                if active.is_empty() {
                    break;
                }
            }

            // 1. Check value cutoff across active lanes in one batched value call.
            if let Some(ref vc) = value_cutoff {
                cutoff_indices.clear();
                cutoff_rems.clear();
                for (i, lane) in active.iter().enumerate() {
                    if lane.depth >= vc.depth.get() {
                        cutoff_indices.push(i);
                        cutoff_rems.push(config.max_depth.get() - lane.depth);
                    }
                }
                if !cutoff_indices.is_empty() {
                    let needed = cutoff_indices.len() as u32;
                    if config
                        .max_value_evals
                        .is_some_and(|cap| value_evals.saturating_add(needed) > cap.get())
                    {
                        stop_reason = StopReason::WorkBudgetExpired;
                        break;
                    }
                    let c_refs: Vec<&M::Context> =
                        cutoff_indices.iter().map(|&i| &active[i].ctx).collect();
                    let vals = match vc.evaluator.values_batch(&c_refs, &cutoff_rems, &returns) {
                        Ok(v)
                            if v.len() == cutoff_indices.len()
                                && v.iter().all(|x| x.is_finite()) =>
                        {
                            v
                        }
                        Ok(_) => {
                            stop_reason = StopReason::ModelFailure;
                            failure = Some(
                                "batched value cutoff returned invalid length or nonfinite value"
                                    .into(),
                            );
                            break;
                        }
                        Err(err) => {
                            stop_reason = StopReason::ModelFailure;
                            failure = Some(err.to_string());
                            break;
                        }
                    };
                    value_evals += needed;
                    let mut done_flags = vec![false; active.len()];
                    for (&lane_i, &leaf_v) in cutoff_indices.iter().zip(&vals) {
                        done_flags[lane_i] = true;
                        let lane = &active[lane_i];
                        let tail = lane.tail_reward + lane.tail_discount * leaf_v;
                        let total = lane.r0 + lane.d0 * tail;
                        work.simulations += 1;
                        record_sample(
                            &mut candidates,
                            &mut best_det_done,
                            lane.cand_idx,
                            total,
                            true,
                            is_det,
                        );
                        for &(a_idx, ar0, ad0) in &lane.aliases {
                            work.simulations += 1;
                            work.cache_hits += 1;
                            record_sample(
                                &mut candidates,
                                &mut best_det_done,
                                a_idx,
                                ar0 + ad0 * tail,
                                false,
                                is_det,
                            );
                        }
                        if is_det
                            && let Some(ki) = lane.dedup_key_idx
                            && let Some(k) = wave_keys.get_mut(ki).and_then(Option::take)
                        {
                            completed_post_states.insert(
                                k,
                                DedupCompleted {
                                    tail_value: tail,
                                    truncated: false,
                                },
                            );
                        }
                    }
                    // Compact out cutoff-completed lanes.
                    next_active.clear();
                    for (i, lane) in active.drain(..).enumerate() {
                        if !done_flags[i] {
                            next_active.push(lane);
                        }
                    }
                    std::mem::swap(&mut active, &mut next_active);
                    if active.is_empty() {
                        break;
                    }
                }
            }

            if timer.is_expired() {
                stop_reason = StopReason::TimeBudgetExpired;
                break;
            }

            // 2. Batched policy action query across all currently active lanes.
            ctx_refs.clear();
            batch_rngs.clear();
            for (i, lane) in active.iter().enumerate() {
                ctx_refs.push(i);
                batch_rngs.push(lane.policy_rng);
            }
            let borrowed_ctxs: Vec<&M::Context> =
                ctx_refs.iter().map(|&i| &active[i].ctx).collect();
            let chosen_actions = match policy_eval.choose_batch(&borrowed_ctxs, &mut batch_rngs) {
                Ok(acts) if acts.len() == active.len() => acts,
                Ok(_) => {
                    stop_reason = StopReason::ModelFailure;
                    failure =
                        Some("batched policy evaluator returned mismatched action count".into());
                    break;
                }
                Err(err) => {
                    stop_reason = StopReason::ModelFailure;
                    failure = Some(err.to_string());
                    break;
                }
            };

            // 3. Step each active lane and compact out completed / pruned lanes immediately.
            next_active.clear();
            let mut aborted = false;
            let mut iter = active.drain(..).enumerate();
            for (i, mut lane) in iter.by_ref() {
                lane.policy_rng = batch_rngs[i];
                let Some(act) = chosen_actions[i].as_ref() else {
                    let tail = lane.tail_reward;
                    let total = lane.r0 + lane.d0 * tail;
                    work.simulations += 1;
                    record_sample(
                        &mut candidates,
                        &mut best_det_done,
                        lane.cand_idx,
                        total,
                        true,
                        is_det,
                    );
                    for &(a_idx, ar0, ad0) in &lane.aliases {
                        work.simulations += 1;
                        work.cache_hits += 1;
                        record_sample(
                            &mut candidates,
                            &mut best_det_done,
                            a_idx,
                            ar0 + ad0 * tail,
                            false,
                            is_det,
                        );
                    }
                    if is_det
                        && let Some(ki) = lane.dedup_key_idx
                        && let Some(k) = wave_keys.get_mut(ki).and_then(Option::take)
                    {
                        completed_post_states.insert(
                            k,
                            DedupCompleted {
                                tail_value: tail,
                                truncated: false,
                            },
                        );
                    }
                    continue;
                };

                if timer.is_expired() {
                    stop_reason = StopReason::TimeBudgetExpired;
                    candidates[lane.cand_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                    for (a_idx, _, _) in lane.aliases {
                        candidates[a_idx].discarded_incomplete = true;
                        discarded_incomplete += 1;
                    }
                    aborted = true;
                    break;
                }
                if work.transitions >= config.max_transitions.get() {
                    stop_reason = StopReason::WorkBudgetExpired;
                    candidates[lane.cand_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                    for (a_idx, _, _) in lane.aliases {
                        candidates[a_idx].discarded_incomplete = true;
                        discarded_incomplete += 1;
                    }
                    aborted = true;
                    break;
                }

                work.transitions += 1;
                candidates[lane.cand_idx].transitions += 1;
                let tr = match model.simulate(&lane.ctx, &mut lane.hidden, act, &mut candidate_rng)
                {
                    Ok(tr) => tr,
                    Err(err) => {
                        stop_reason = StopReason::ModelFailure;
                        failure = Some(err.to_string());
                        candidates[lane.cand_idx].discarded_incomplete = true;
                        discarded_incomplete += 1;
                        for (a_idx, _, _) in lane.aliases {
                            candidates[a_idx].discarded_incomplete = true;
                            discarded_incomplete += 1;
                        }
                        aborted = true;
                        break;
                    }
                };
                if !tr.reward.is_finite() {
                    stop_reason = StopReason::ModelFailure;
                    failure = Some("nonfinite simulated reward".into());
                    candidates[lane.cand_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                    for (a_idx, _, _) in lane.aliases {
                        candidates[a_idx].discarded_incomplete = true;
                        discarded_incomplete += 1;
                    }
                    aborted = true;
                    break;
                }
                lane.tail_reward += lane.tail_discount * tr.reward;
                lane.tail_discount *= config.gamma.powi(i32::from(tr.duration.get()));
                lane.depth += 1;

                let finished = tr.next.is_none() || lane.depth >= config.max_depth.get();
                if finished {
                    let trunc = tr.next.is_some();
                    let tail = lane.tail_reward;
                    let total = lane.r0 + lane.d0 * tail;
                    work.simulations += 1;
                    if trunc {
                        truncated_rollouts += 1;
                    }
                    record_sample(
                        &mut candidates,
                        &mut best_det_done,
                        lane.cand_idx,
                        total,
                        true,
                        is_det,
                    );
                    for &(a_idx, ar0, ad0) in &lane.aliases {
                        work.simulations += 1;
                        work.cache_hits += 1;
                        if trunc {
                            truncated_rollouts += 1;
                        }
                        record_sample(
                            &mut candidates,
                            &mut best_det_done,
                            a_idx,
                            ar0 + ad0 * tail,
                            false,
                            is_det,
                        );
                    }
                    if is_det
                        && let Some(ki) = lane.dedup_key_idx
                        && let Some(k) = wave_keys.get_mut(ki).and_then(Option::take)
                    {
                        completed_post_states.insert(
                            k,
                            DedupCompleted {
                                tail_value: tail,
                                truncated: trunc,
                            },
                        );
                    }
                    continue;
                }

                lane.ctx = tr.next.expect("checked live");

                // Lossless upper-bound pruning for the primary lane (and aliases only if all pruned).
                if is_det && let (Some(ub_fn), Some((b_idx, b_val))) = (upper_bound, best_det_done)
                {
                    let total_acc = lane.r0 + lane.d0 * lane.tail_reward;
                    let total_disc = lane.d0 * lane.tail_discount;
                    let primary_pruned = ub_fn(&lane.ctx, total_acc, total_disc).filter(|ub| {
                        ub.is_finite() && (*ub < b_val || (*ub <= b_val && lane.cand_idx > b_idx))
                    });
                    if let Some(p_ub) = primary_pruned {
                        let aliases_all_pruned = lane.aliases.iter().all(|&(a_idx, ar0, ad0)| {
                            let a_acc = ar0 + ad0 * lane.tail_reward;
                            let a_disc = ad0 * lane.tail_discount;
                            ub_fn(&lane.ctx, a_acc, a_disc).is_some_and(|ub| {
                                ub.is_finite() && (ub < b_val || (ub <= b_val && a_idx > b_idx))
                            })
                        });
                        if aliases_all_pruned {
                            candidates[lane.cand_idx].pruned_by_bound = true;
                            candidates[lane.cand_idx].upper_bound = Some(p_ub);
                            work.simulations += 1;
                            for &(a_idx, ar0, ad0) in &lane.aliases {
                                let a_acc = ar0 + ad0 * lane.tail_reward;
                                let a_disc = ad0 * lane.tail_discount;
                                candidates[a_idx].pruned_by_bound = true;
                                candidates[a_idx].upper_bound = ub_fn(&lane.ctx, a_acc, a_disc);
                                work.simulations += 1;
                            }
                            continue;
                        }
                    }
                }

                next_active.push(lane);
            }

            if aborted {
                // Discard remaining lanes from both iter and next_active.
                for (_, rem) in iter {
                    candidates[rem.cand_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                    for (a_idx, _, _) in rem.aliases {
                        candidates[a_idx].discarded_incomplete = true;
                        discarded_incomplete += 1;
                    }
                }
                for rem in next_active.drain(..) {
                    candidates[rem.cand_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                    for (a_idx, _, _) in rem.aliases {
                        candidates[a_idx].discarded_incomplete = true;
                        discarded_incomplete += 1;
                    }
                }
                break;
            }
            drop(iter);
            std::mem::swap(&mut active, &mut next_active);
        }

        // Discard any active lanes left if the outer `while` broke early (e.g., timer/error).
        if !active.is_empty() {
            for lane in active.drain(..) {
                candidates[lane.cand_idx].discarded_incomplete = true;
                discarded_incomplete += 1;
                for (a_idx, _, _) in lane.aliases {
                    candidates[a_idx].discarded_incomplete = true;
                    discarded_incomplete += 1;
                }
            }
            break 'waves;
        }
    }

    if stop_reason != StopReason::ModelFailure {
        *rng = candidate_rng;
    }

    let best_idx = best_completed_index(&candidates);
    let used_fallback = best_idx.is_none();
    let selected = best_idx
        .map(|i| feasible[i].clone())
        .unwrap_or_else(|| fallback_action.clone());

    let any_pruned = candidates.iter().any(|c| c.pruned_by_bound);
    let all_resolved = candidates
        .iter()
        .all(|c| c.visits >= samples || c.pruned_by_bound);
    if stop_reason == StopReason::Completed && any_pruned && all_resolved {
        stop_reason = StopReason::ExactBoundPruned;
    }

    let status = match stop_reason {
        StopReason::ModelFailure => PlanStatus::Failed,
        StopReason::Completed | StopReason::ExactBoundPruned => {
            if is_det && value_cutoff.is_none() && truncated_rollouts == 0 {
                PlanStatus::Exact
            } else {
                PlanStatus::Approximate
            }
        }
        StopReason::TimeBudgetExpired | StopReason::WorkBudgetExpired => PlanStatus::Exhausted,
        StopReason::SingleAction => PlanStatus::Exact,
        StopReason::NoCandidates => PlanStatus::NoAction,
    };

    let elapsed = timer.elapsed();
    Ok(DecisionRecord {
        planner: "batched_lane_eval",
        continuation: config.continuation,
        selected: Some(selected),
        fallback_action: Some(fallback_action),
        used_fallback,
        stop_reason,
        status,
        failure,
        candidates,
        work,
        truncated_rollouts,
        discarded_incomplete,
        value_evals,
        elapsed,
        budget_limit: timer.budget(),
        strict_deadline_miss: timer.is_strict_miss(elapsed),
    })
}

/// Convenience adapter wrapping a `PredictiveModel`'s own `rollout` method as a
/// [`BatchedPolicyEvaluator`].
pub struct ModelRolloutPolicy<'a, M: ?Sized> {
    model: &'a M,
}

impl<'a, M: ?Sized> ModelRolloutPolicy<'a, M> {
    pub fn new(model: &'a M) -> Self {
        Self { model }
    }
}

impl<M: PredictiveModel + ?Sized> BatchedPolicyEvaluator<M::Context, M::Action>
    for ModelRolloutPolicy<'_, M>
{
    fn choose_one(&self, context: &M::Context, _rng: &mut u64) -> Result<Option<M::Action>> {
        Ok(self.model.rollout(context))
    }
}

/// Convenience helper validating root support before building a [`DecisionRecord`].
pub fn validate_root_inputs<A: PartialEq>(feasible: &[A], priors: &[f64]) -> Result<()> {
    validate_support(feasible)?;
    if !feasible.is_empty() {
        validate_prior(feasible, priors)?;
    }
    Ok(())
}

/// Convert a [`pomcp::Search`] + root `(feasible, priors)` into a unified [`DecisionRecord`].
pub fn decision_record_from_pomcp<A: Clone + PartialEq, O>(
    planner: &'static str,
    continuation: ContinuationSemantics,
    feasible: &[A],
    priors: &[f64],
    search: &super::pomcp::Search<A, O>,
    timer: DecisionTimer,
) -> Result<DecisionRecord<A>> {
    validate_root_inputs(feasible, priors)?;
    let elapsed = timer.elapsed();
    if feasible.is_empty() {
        return Ok(DecisionRecord {
            planner,
            continuation,
            selected: None,
            fallback_action: None,
            used_fallback: false,
            stop_reason: StopReason::NoCandidates,
            status: PlanStatus::NoAction,
            failure: search.failure.clone(),
            candidates: Vec::new(),
            work: search.work,
            truncated_rollouts: search.truncated_rollouts,
            discarded_incomplete: 0,
            value_evals: search.value_evals,
            elapsed,
            budget_limit: timer.budget(),
            strict_deadline_miss: timer.is_strict_miss(elapsed),
        });
    }
    let fb_idx = fallback_index(priors);
    let fallback_action = feasible[fb_idx].clone();
    let candidates: Vec<CandidateRecord<A>> = feasible
        .iter()
        .zip(priors)
        .map(|(a, &p)| {
            let est = search.estimates.iter().find(|e| &e.action == a);
            let visits = est.and_then(|e| e.visits).unwrap_or(0);
            CandidateRecord {
                action: a.clone(),
                prior: p,
                estimated_return: est.map(|e| e.value),
                upper_bound: est.and_then(|e| e.upper_bound),
                visits,
                fresh_evaluations: visits,
                cache_hits: 0,
                transitions: 0,
                pruned_by_bound: false,
                discarded_incomplete: false,
            }
        })
        .collect();

    let (selected, used_fallback) = match (&search.status, &search.action) {
        (PlanStatus::Failed, _) | (_, None) => (Some(fallback_action.clone()), true),
        (_, Some(a)) => (Some(a.clone()), false),
    };
    let stop_reason = match search.status {
        PlanStatus::Failed => StopReason::ModelFailure,
        PlanStatus::NoAction => StopReason::NoCandidates,
        PlanStatus::Exhausted => {
            if timer.is_expired() {
                StopReason::TimeBudgetExpired
            } else {
                StopReason::WorkBudgetExpired
            }
        }
        PlanStatus::Exact | PlanStatus::Bounded | PlanStatus::Approximate => StopReason::Completed,
    };
    Ok(DecisionRecord {
        planner,
        continuation,
        selected,
        fallback_action: Some(fallback_action),
        used_fallback,
        stop_reason,
        status: search.status,
        failure: search.failure.clone(),
        candidates,
        work: search.work,
        truncated_rollouts: search.truncated_rollouts,
        discarded_incomplete: 0,
        value_evals: search.value_evals,
        elapsed,
        budget_limit: timer.budget(),
        strict_deadline_miss: timer.is_strict_miss(elapsed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Error,
        models::predictive::{PlanningModel, Transition},
        planning::{
            PlanningBudget,
            guidance::{
                Backup, PolicyGuide, RootSelection, SearchOptions, SearchStrategy, TreeSelection,
                search_with_strategy,
            },
            pomcp,
        },
    };
    use rand::{Rng, SeedableRng};
    use std::cell::{Cell, RefCell};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct CollidingKey(u64);
    impl Hash for CollidingKey {
        fn hash<H: Hasher>(&self, state: &mut H) {
            // Deliberate total hash collision: every distinct key hashes to 0!
            0u64.hash(state);
        }
    }

    #[test]
    fn cache_guards_against_hash_collisions_and_invalidates_scope_fields() {
        let mut cache: DeterministicEvalCache<CollidingKey, u8> = DeterministicEvalCache::new(32);
        let ret = PlanningReturns {
            objective: ReturnObjective::Physical,
            gamma: 0.99,
        };
        let scope = DeterministicCacheScope::new(100, 64, ret, 7).unwrap();
        let k1 = DeterministicCacheKey {
            scope,
            state: CollidingKey(1),
            action: 0,
        };
        let k2 = DeterministicCacheKey {
            scope,
            state: CollidingKey(2),
            action: 0,
        };
        let e1 = DeterministicCacheEntry {
            value: 1.25,
            truncated: false,
            transitions: 10,
        };
        let e2 = DeterministicCacheEntry {
            value: -3.5,
            truncated: true,
            transitions: 64,
        };

        // Stochastic / imperfect-info mode MUST refuse both insert and lookup.
        cache.insert(
            ContinuationSemantics::StochasticOrImperfectInfo,
            k1.clone(),
            e1,
        );
        assert!(cache.is_empty());
        assert_eq!(
            cache.get(ContinuationSemantics::StochasticOrImperfectInfo, &k1),
            None
        );

        // Deterministic insert with colliding keys must never alias.
        cache.insert(ContinuationSemantics::DeterministicExact, k1.clone(), e1);
        cache.insert(ContinuationSemantics::DeterministicExact, k2.clone(), e2);
        assert_eq!(cache.len(), 2);
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &k1),
            Some(e1)
        );
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &k2),
            Some(e2)
        );
        // Stochastic lookup against populated cache still returns None.
        assert_eq!(
            cache.get(ContinuationSemantics::StochasticOrImperfectInfo, &k1),
            None
        );

        // Any scope field change (policy_id, horizon, objective, gamma, continuation_id) misses.
        let mut diff_policy = k1.clone();
        diff_policy.scope.policy_id = 101;
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &diff_policy),
            None
        );
        let mut diff_horizon = k1.clone();
        diff_horizon.scope.horizon = 32;
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &diff_horizon),
            None
        );
        let mut diff_obj = k1.clone();
        diff_obj.scope.objective = ReturnObjective::Surrogate([1; 32]);
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &diff_obj),
            None
        );
        let mut diff_gamma = k1.clone();
        diff_gamma.scope.gamma_bits = 1.0_f64.to_bits();
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &diff_gamma),
            None
        );
        let mut diff_cont = k1.clone();
        diff_cont.scope.continuation_id = 8;
        assert_eq!(
            cache.get(ContinuationSemantics::DeterministicExact, &diff_cont),
            None
        );

        // Explicit policy invalidation removes matching entries.
        cache.invalidate_policy(100);
        assert!(cache.is_empty());
    }

    /// Deterministic multi-step model where actions 0..6 reach distinct terminal horizons
    /// and rewards, and action 4 aliases action 2's exact post-step-1 state.
    struct DetRaceModel {
        sleep_on_action: Option<(u8, Duration)>,
        fail_on_action: Option<u8>,
        sim_calls: Cell<u32>,
    }

    impl DetRaceModel {
        fn new() -> Self {
            Self {
                sleep_on_action: None,
                fail_on_action: None,
                sim_calls: Cell::new(0),
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct RaceCtx {
        step: u16,
        lane_id: u8,
        target_steps: u16,
        done: bool,
    }

    impl PlanningModel for DetRaceModel {
        type Context = RaceCtx;
        type Action = u8;
        type Observation = u64;

        fn actions(&self, context: &RaceCtx, actions: &mut Vec<u8>) {
            if context.done {
                return;
            }
            if context.step == 0 {
                actions.extend(0..6);
            } else {
                actions.push(0);
            }
        }

        fn is_terminal(&self, context: &RaceCtx) -> Option<bool> {
            Some(context.done)
        }

        fn planning_returns(&self) -> PlanningReturns {
            PlanningReturns {
                objective: ReturnObjective::Physical,
                gamma: 1.0,
            }
        }
    }

    impl PredictiveModel for DetRaceModel {
        type Hidden = RaceCtx;

        fn sample_root(&self, context: &RaceCtx, _rng: &mut ChaCha8Rng) -> Result<RaceCtx> {
            Ok(context.clone())
        }

        fn rollout(&self, context: &RaceCtx) -> Option<u8> {
            (!context.done).then_some(0)
        }

        fn simulate(
            &self,
            context: &RaceCtx,
            hidden: &mut RaceCtx,
            action: &u8,
            _rng: &mut ChaCha8Rng,
        ) -> Result<Transition<RaceCtx, u64>> {
            self.sim_calls.set(self.sim_calls.get() + 1);
            if self.fail_on_action == Some(*action) && context.step == 0 {
                return Err(Error::State("injected model failure".into()));
            }
            if let Some((a, dur)) = self.sleep_on_action
                && context.step == 0
                && *action == a
            {
                std::thread::sleep(dur);
            }
            if context.step == 0 {
                // Action 4 is a true state alias of action 2 (same lane_id & target_steps).
                let (lane_id, target_steps) = match *action {
                    0 => (0, 8),
                    1 => (1, 10),
                    2 | 4 => (2, 4), // Fastest completion (4 steps -> reward 2.0 - 4/12)
                    3 => (3, 12),    // Timeout failure (0.0)
                    5 => (5, 6),
                    _ => (9, 12),
                };
                *hidden = RaceCtx {
                    step: 1,
                    lane_id,
                    target_steps,
                    done: false,
                };
                return Ok(Transition {
                    observation: u64::from(lane_id),
                    reward: 0.0,
                    duration: NonZeroU16::MIN,
                    next: Some(hidden.clone()),
                });
            }
            hidden.step += 1;
            if hidden.step >= hidden.target_steps {
                hidden.done = true;
                let reward = if hidden.target_steps < 12 {
                    2.0 - f64::from(hidden.target_steps) / 12.0
                } else {
                    0.0
                };
                Ok(Transition {
                    observation: (u64::from(hidden.lane_id) << 16) | u64::from(hidden.step),
                    reward,
                    duration: NonZeroU16::MIN,
                    next: None,
                })
            } else {
                Ok(Transition {
                    observation: (u64::from(hidden.lane_id) << 16) | u64::from(hidden.step),
                    reward: 0.0,
                    duration: NonZeroU16::MIN,
                    next: Some(hidden.clone()),
                })
            }
        }
    }

    struct UniformGuide;
    impl PolicyGuide<RaceCtx, u8> for UniformGuide {
        fn prior(&self, _: &RaceCtx, feasible: &[u8]) -> Result<Vec<f64>> {
            Ok(vec![1.0 / feasible.len() as f64; feasible.len()])
        }
    }

    #[test]
    fn deterministic_root_memo_preserves_exact_flat_sh_and_puct_results() {
        let root = RaceCtx {
            step: 0,
            lane_id: 0,
            target_steps: 0,
            done: false,
        };
        let feasible: Vec<u8> = (0..6).collect();
        let cfg = pomcp::Config {
            max_depth: NonZeroU16::new(32).unwrap(),
            gamma: 1.0,
            exploration: 1.25,
        };
        let budget = PlanningBudget::Simulations {
            trajectories: NonZeroU32::new(20).unwrap(),
            transitions: NonZeroU32::new(1000).unwrap(),
        };

        for root_sel in [RootSelection::SequentialHalving, RootSelection::TreePolicy] {
            let m_legacy = DetRaceModel::new();
            let mut opts_legacy = SearchOptions::new(m_legacy.planning_returns());
            opts_legacy.selection = TreeSelection::Puct { exploration: 1.25 };
            opts_legacy.policy = Some(&UniformGuide);
            opts_legacy.tree_layers = Some(NonZeroU16::MIN);
            let s_legacy = search_with_strategy(
                &m_legacy,
                &root,
                &feasible,
                cfg,
                budget,
                &mut ChaCha8Rng::seed_from_u64(42),
                opts_legacy.with_strategy(SearchStrategy {
                    backup: Backup::MonteCarloMean,
                    root_selection: root_sel,
                }),
            )
            .unwrap();

            let m_memo = DetRaceModel::new();
            let mut opts_memo = SearchOptions::new(m_memo.planning_returns());
            opts_memo.selection = TreeSelection::Puct { exploration: 1.25 };
            opts_memo.policy = Some(&UniformGuide);
            opts_memo.tree_layers = Some(NonZeroU16::MIN);
            opts_memo.deterministic_root_memo = true;
            let s_memo = search_with_strategy(
                &m_memo,
                &root,
                &feasible,
                cfg,
                budget,
                &mut ChaCha8Rng::seed_from_u64(42),
                opts_memo.with_strategy(SearchStrategy {
                    backup: Backup::MonteCarloMean,
                    root_selection: root_sel,
                }),
            )
            .unwrap();

            assert_eq!(s_memo.action, s_legacy.action);
            assert_eq!(s_memo.estimates, s_legacy.estimates);
            assert_eq!(s_memo.status, s_legacy.status);
            assert_eq!(s_memo.work.simulations, s_legacy.work.simulations);
            assert_eq!(s_memo.work.cache_hits, 14); // 20 sims - 6 unique actions = 14 exact duplicates!
            assert!(m_memo.sim_calls.get() < m_legacy.sim_calls.get());
        }

        // Guard: enabling deterministic_root_memo on multi-layer tree search is rejected.
        let m_bad = DetRaceModel::new();
        let mut opts_bad = SearchOptions::new(m_bad.planning_returns());
        opts_bad.tree_layers = Some(NonZeroU16::new(2).unwrap());
        opts_bad.deterministic_root_memo = true;
        assert!(
            search_with_strategy(
                &m_bad,
                &root,
                &feasible,
                cfg,
                budget,
                &mut ChaCha8Rng::seed_from_u64(42),
                opts_bad.with_strategy(SearchStrategy::default()),
            )
            .is_err()
        );
    }

    #[test]
    fn eval_once_handles_zero_budget_interruption_slow_first_empty_and_failure() {
        let root = RaceCtx {
            step: 0,
            lane_id: 0,
            target_steps: 0,
            done: false,
        };
        let feasible: Vec<u8> = (0..6).collect();
        let priors = vec![0.40, 0.20, 0.15, 0.10, 0.10, 0.05];
        let cfg = FastEvalConfig::deterministic_once(
            NonZeroU16::new(32).unwrap(),
            1.0,
            NonZeroU32::new(500).unwrap(),
        );

        // 1. Empty support
        let m = DetRaceModel::new();
        let empty = evaluate_deterministic_once::<_, u8, u8>(
            &m,
            &root,
            &[],
            &[],
            cfg,
            DecisionTimer::start(Some(Duration::from_millis(10))),
            &mut ChaCha8Rng::seed_from_u64(1),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(empty.stop_reason, StopReason::NoCandidates);
        assert_eq!(empty.selected, None);

        // 2. Zero budget -> immediate legal fallback, zero work
        let zero = evaluate_deterministic_once::<_, u8, u8>(
            &m,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(Some(Duration::ZERO)),
            &mut ChaCha8Rng::seed_from_u64(1),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(zero.stop_reason, StopReason::TimeBudgetExpired);
        assert!(zero.used_fallback);
        assert_eq!(zero.selected, Some(0)); // highest prior fallback
        assert_eq!(zero.work.simulations, 0);

        // 3. Slow first evaluation -> discards incomplete candidate 0, returns legal fallback
        let m_slow0 = DetRaceModel {
            sleep_on_action: Some((0, Duration::from_millis(15))),
            ..DetRaceModel::new()
        };
        let slow0 = evaluate_deterministic_once::<_, u8, u8>(
            &m_slow0,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(Some(Duration::from_millis(5))),
            &mut ChaCha8Rng::seed_from_u64(1),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(slow0.stop_reason, StopReason::TimeBudgetExpired);
        assert!(slow0.used_fallback);
        assert_eq!(slow0.discarded_incomplete, 1);
        assert!(slow0.candidates[0].discarded_incomplete);
        assert_eq!(slow0.candidates[0].estimated_return, None);
        assert_eq!(slow0.selected, Some(0));

        // 4. Forced mid-rollout interruption on candidate 1 -> keeps completed candidate 0
        let m_slow1 = DetRaceModel {
            sleep_on_action: Some((1, Duration::from_millis(20))),
            ..DetRaceModel::new()
        };
        let slow1 = evaluate_deterministic_once::<_, u8, u8>(
            &m_slow1,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(Some(Duration::from_millis(5))),
            &mut ChaCha8Rng::seed_from_u64(1),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(slow1.stop_reason, StopReason::TimeBudgetExpired);
        assert!(!slow1.used_fallback);
        assert_eq!(slow1.work.simulations, 1);
        assert_eq!(slow1.discarded_incomplete, 1);
        assert!(slow1.candidates[0].estimated_return.is_some());
        assert_eq!(slow1.candidates[1].estimated_return, None);
        assert_eq!(slow1.selected, Some(0));

        // 5. Model failure -> returns legal fallback cleanly
        let m_fail = DetRaceModel {
            fail_on_action: Some(0),
            ..DetRaceModel::new()
        };
        let failed = evaluate_deterministic_once::<_, u8, u8>(
            &m_fail,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(None),
            &mut ChaCha8Rng::seed_from_u64(1),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(failed.stop_reason, StopReason::ModelFailure);
        assert_eq!(failed.status, PlanStatus::Failed);
        assert!(failed.used_fallback);
        assert_eq!(failed.selected, Some(0));
        assert!(failed.failure.is_some());

        // 6. Repeatability under deterministic work limit + exact upper-bound pruning
        let ub = |ctx: &RaceCtx, _acc: f64, _disc: f64| -> Option<f64> {
            // Best possible remaining completion is at `ctx.step + 1`.
            Some(2.0 - f64::from(ctx.step + 1) / 12.0)
        };
        let m_a = DetRaceModel::new();
        let rec_a = evaluate_deterministic_once::<_, u8, u8>(
            &m_a,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(None),
            &mut ChaCha8Rng::seed_from_u64(99),
            None,
            Some(&ub),
            None,
        )
        .unwrap();
        let m_b = DetRaceModel::new();
        let rec_b = evaluate_deterministic_once::<_, u8, u8>(
            &m_b,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(None),
            &mut ChaCha8Rng::seed_from_u64(99),
            None,
            Some(&ub),
            None,
        )
        .unwrap();
        assert_eq!(rec_a.selected, Some(2)); // beats tie with alias 4 via earlier index
        assert_eq!(rec_a.stop_reason, StopReason::ExactBoundPruned);
        assert_eq!(rec_a.candidates, rec_b.candidates);
        assert_eq!(rec_a.work, rec_b.work);
        assert!(rec_a.candidates[3].pruned_by_bound);
    }

    #[test]
    fn batched_lanes_compacts_active_lanes_dedups_det_aliases_and_preserves_stochastic_independence()
     {
        struct RecordingPolicy {
            batch_sizes: RefCell<Vec<usize>>,
        }
        impl BatchedPolicyEvaluator<RaceCtx, u8> for RecordingPolicy {
            fn choose_one(&self, ctx: &RaceCtx, _rng: &mut u64) -> Result<Option<u8>> {
                Ok((!ctx.done).then_some(0))
            }
            fn choose_batch(
                &self,
                contexts: &[&RaceCtx],
                rngs: &mut [u64],
            ) -> Result<Vec<Option<u8>>> {
                self.batch_sizes.borrow_mut().push(contexts.len());
                ensure(contexts.len() == rngs.len(), "len")?;
                Ok(contexts.iter().map(|c| (!c.done).then_some(0)).collect())
            }
        }

        let root = RaceCtx {
            step: 0,
            lane_id: 0,
            target_steps: 0,
            done: false,
        };
        let feasible: Vec<u8> = (0..6).collect();
        let priors = vec![0.40, 0.20, 0.15, 0.10, 0.10, 0.05];
        let cfg = FastEvalConfig::deterministic_once(
            NonZeroU16::new(32).unwrap(),
            1.0,
            NonZeroU32::new(500).unwrap(),
        );
        let model = DetRaceModel::new();
        let rec_pol = RecordingPolicy {
            batch_sizes: RefCell::new(Vec::new()),
        };
        let dedup = |_ctx: &RaceCtx, h: &RaceCtx| Some(h.clone());
        let ub = |ctx: &RaceCtx, _acc: f64, _disc: f64| -> Option<f64> {
            Some(2.0 - f64::from(ctx.step + 1) / 12.0)
        };

        let dec = evaluate_batched_lanes(
            &model,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(None),
            &mut ChaCha8Rng::seed_from_u64(7),
            &rec_pol,
            None,
            Some(&ub),
            Some(&dedup),
        )
        .unwrap();
        assert_eq!(dec.selected, Some(2));
        // Action 4 was deduplicated against action 2 -> only 5 active lanes at step 1!
        let sizes = rec_pol.batch_sizes.borrow();
        assert_eq!(sizes[0], 5);
        // Once action 2 finishes at step 4, upper bound prunes ALL remaining lanes immediately!
        assert_eq!(sizes.len(), 3); // depths 1, 2, 3 -> step 4 finishes lane 2 and prunes the rest!
        assert_eq!(dec.candidates[4].cache_hits, 1);
        assert_eq!(
            dec.candidates[4].estimated_return,
            dec.candidates[2].estimated_return
        );
        assert!(dec.candidates[0].pruned_by_bound);
        assert!(dec.candidates[3].pruned_by_bound);

        // Verify batched leaf-value cutoff invokes values_batch once for all active lanes.
        struct RecordingValues {
            calls: Cell<u32>,
            last_batch: Cell<usize>,
        }
        impl BatchedValueEvaluator<RaceCtx> for RecordingValues {
            fn values_batch(
                &self,
                contexts: &[&RaceCtx],
                remaining: &[u16],
                _: &PlanningReturns,
            ) -> Result<Vec<f64>> {
                assert_eq!(contexts.len(), remaining.len());
                self.calls.set(self.calls.get() + 1);
                self.last_batch.set(contexts.len());
                Ok(contexts
                    .iter()
                    .map(|c| 2.0 - f64::from(c.target_steps) / 12.0)
                    .collect())
            }
        }
        let rv = RecordingValues {
            calls: Cell::new(0),
            last_batch: Cell::new(0),
        };
        let dec_v = evaluate_batched_lanes(
            &model,
            &root,
            &feasible,
            &priors,
            cfg,
            DecisionTimer::start(None),
            &mut ChaCha8Rng::seed_from_u64(7),
            &ModelRolloutPolicy::new(&model),
            Some(BatchedValueCutoff {
                depth: NonZeroU16::new(2).unwrap(),
                evaluator: &rv,
            }),
            None,
            Some(&dedup),
        )
        .unwrap();
        assert_eq!(rv.calls.get(), 1);
        assert_eq!(rv.last_batch.get(), 5);
        assert_eq!(dec_v.selected, Some(2));
        // B2 target extraction works cleanly when all candidates have visits >= 1.
        let tgt = dec_v
            .policy_target_from_values(0.5, NonZeroU32::MIN)
            .unwrap();
        assert!(matches!(tgt, PolicyTarget::Probabilities(p) if p.len() == 6));
        assert!(dec_v.selected_advantage().unwrap() > 0.0);

        // Stochastic model: repeated samples MUST NOT be deduplicated even if dedup_key is passed!
        struct NoisyBandit {
            calls: Cell<u32>,
        }
        impl PlanningModel for NoisyBandit {
            type Context = u8;
            type Action = u8;
            type Observation = u8;
            fn actions(&self, &c: &u8, acts: &mut Vec<u8>) {
                if c == 0 {
                    acts.extend([0, 1]);
                } else {
                    acts.push(0);
                }
            }
            fn planning_returns(&self) -> PlanningReturns {
                PlanningReturns {
                    objective: ReturnObjective::Physical,
                    gamma: 1.0,
                }
            }
        }
        impl PredictiveModel for NoisyBandit {
            type Hidden = ();
            fn sample_root(&self, _: &u8, _: &mut ChaCha8Rng) -> Result<()> {
                Ok(())
            }
            fn rollout(&self, &c: &u8) -> Option<u8> {
                (c == 1).then_some(0)
            }
            fn simulate(
                &self,
                &c: &u8,
                _: &mut (),
                &a: &u8,
                rng: &mut ChaCha8Rng,
            ) -> Result<Transition<u8, u8>> {
                self.calls.set(self.calls.get() + 1);
                if c == 0 {
                    // Both actions lead to identical public context `1`, yet stochastic continuation varies!
                    Ok(Transition {
                        observation: 1,
                        reward: if a == 1 { 0.5 } else { 0.0 },
                        duration: NonZeroU16::MIN,
                        next: Some(1),
                    })
                } else {
                    let r = if rng.random_bool(0.5) { 1.0 } else { 0.0 };
                    Ok(Transition {
                        observation: 2,
                        reward: r,
                        duration: NonZeroU16::MIN,
                        next: None,
                    })
                }
            }
        }
        let bandit = NoisyBandit {
            calls: Cell::new(0),
        };
        let stoch_cfg = FastEvalConfig {
            max_depth: NonZeroU16::new(4).unwrap(),
            gamma: 1.0,
            max_transitions: NonZeroU32::new(500).unwrap(),
            max_value_evals: None,
            samples_per_candidate: NonZeroU32::new(16).unwrap(),
            wave_size: NonZeroUsize::new(8).unwrap(),
            continuation: ContinuationSemantics::StochasticOrImperfectInfo,
        };
        let stoch_dedup = |c: &u8, _: &()| Some(*c);
        let stoch_dec = evaluate_batched_lanes(
            &bandit,
            &0,
            &[0, 1],
            &[0.5, 0.5],
            stoch_cfg,
            DecisionTimer::start(None),
            &mut ChaCha8Rng::seed_from_u64(123),
            &ModelRolloutPolicy::new(&bandit),
            None,
            None,
            Some(&stoch_dedup),
        )
        .unwrap();
        // 2 actions x 16 independent samples x 2 steps = 64 transitions, ZERO cache hits!
        assert_eq!(bandit.calls.get(), 64);
        assert_eq!(stoch_dec.work.cache_hits, 0);
        assert_eq!(stoch_dec.candidates[0].visits, 16);
        assert_eq!(stoch_dec.candidates[1].visits, 16);
        assert_eq!(stoch_dec.candidates[0].cache_hits, 0);
        assert_eq!(stoch_dec.selected, Some(1));
    }
}
