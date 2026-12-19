//! Lazy, typed action trees with lossless behavior supports.
//! The policy only sees the current public state and the visited supports.
use crate::{
    Error, Result,
    core::{ensure, reward::Reward},
};
use serde::{Deserialize, Serialize};
pub const VERSION: u32 = 1;
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Schema {
    pub namespace: String,
    pub version: u32,
    pub max_len: usize,
    pub heads: usize,
    pub global: usize,
    pub entity: usize,
    pub kinds: usize,
    pub candidate: usize,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub key: u64,
    pub kind: usize,
    pub features: Vec<f32>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub global: Vec<f32>,
    pub entities: Vec<Entity>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Value {
    Category(u32),
    Quantity(u32),
    Flag(bool),
    Entity(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Token {
    pub head: u16,
    pub value: Value,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub token: Token,
    pub features: Vec<f32>,
    pub bias: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Support {
    More(Vec<Candidate>),
    Complete,
    Terminal,
}
/// Supply only continuations with a valid completion in the remaining
/// budget. Return an error for an invalid prefix. Completion and a terminal
/// environment are distinct. Roots must offer at least one choice when live.
/// Stable semantic token order is imposed by the policy on each support.
pub trait Provider {
    fn schema(&self) -> Schema;
    fn revision(&self) -> u64;
    fn next(&self, prefix: &[Token]) -> Result<Support>;
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub candidates: Vec<Candidate>,
    pub chosen: usize,
    pub probabilities: Vec<f64>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trace {
    pub schema: Schema,
    pub revision: u64,
    pub state: State,
    pub choices: Vec<Choice>,
    pub log_prob: f64,
    pub value: f64,
}
impl Trace {
    /// Extract tokens from a model-produced trace. Call check() first on
    /// data from an external source. Malformed choice indices can panic.
    pub fn tokens(&self) -> Vec<Token> {
        self.choices
            .iter()
            .map(|c| c.candidates[c.chosen].token)
            .collect()
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    pub trace: Trace,
    pub reward: Reward,
    /// Already discounted training aggregate. None uses factual reward.
    pub training: Option<f64>,
    pub terminated: bool,
    pub truncated: bool,
    /// Successor prediction (factual boundary, including truncations).
    pub next_value: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Target {
    pub advantage: f64,
    pub target: f64,
    pub delta: f64,
    pub discount: f64,
    pub reward: f64,
}

/// Complete legal token path scored during single-encode beam search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoredPath {
    pub tokens: Vec<Token>,
    /// Joint log-probability under the temperature-scaled conditional laws.
    pub log_prob: f64,
}

/// Single-encode critic evaluation and bounded beam + anchor path proposals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamOutput {
    /// Unnormalized critic value prediction for the requested PopArt task.
    pub value: f64,
    /// Distinct complete legal paths sorted by descending `log_prob`, then ascending `tokens`.
    pub paths: Vec<ScoredPath>,
    /// Sum of `exp(log_prob)` across `paths` (equals `1.0` within float precision when `exhaustive`).
    pub covered_mass: f64,
    /// True when zero legal branches were pruned at any depth.
    pub exhaustive: bool,
}

#[cfg(feature = "neural")]
mod learn;
#[cfg(feature = "neural")]
pub use learn::*;

/// Validation is intentionally independent of neural features.
impl Schema {
    pub fn validate(&self) -> Result<()> {
        ensure(
            !self.namespace.trim().is_empty()
                && self.version > 0
                && (1..=256).contains(&self.max_len)
                && (1..=4096).contains(&self.heads)
                && (1..=4096).contains(&self.kinds)
                && [self.entity, self.global, self.candidate]
                    .iter()
                    .all(|&d| d <= 65536),
            "invalid action tree schema",
        )
    }
}
impl State {
    pub fn validate(&self, s: &Schema) -> Result<()> {
        s.validate()?;
        ensure(
            self.global.len() == s.global
                && self.global.iter().all(|v| v.is_finite())
                && self.entities.iter().all(|e| {
                    e.kind < s.kinds
                        && e.features.len() == s.entity
                        && e.features.iter().all(|v| v.is_finite())
                }),
            "invalid observation or duplicate entity key",
        )?;
        if !self.entities.windows(2).all(|p| p[0].key < p[1].key) {
            let mut ids: Vec<u64> = self.entities.iter().map(|e| e.key).collect();
            ids.sort_unstable();
            ensure(
                ids.windows(2).all(|p| p[0] < p[1]),
                "invalid observation or duplicate entity key",
            )?;
        }
        Ok(())
    }
}
#[cfg(feature = "neural")]
fn check_support(s: &Schema, state: &State, candidates: &[Candidate]) -> Result<()> {
    let first = candidates
        .first()
        .ok_or_else(|| Error::Action("empty live support".into()))?;
    let mut seen = std::collections::HashSet::new();
    ensure(
        usize::from(first.token.head) < s.heads
            && candidates.iter().all(|c| {
                c.token.head == first.token.head
                    && seen.insert(c.token)
                    && c.features.len() == s.candidate
                    && c.features.iter().all(|v| v.is_finite())
                    && c.bias.abs() <= 100.
                    && match c.token.value {
                        Value::Entity(k) => state.entities.iter().any(|e| e.key == k),
                        _ => true,
                    }
            }),
        "invalid candidate, mixed head, missing entity or duplicate binding",
    )
}
/// Validate the complete path against the current public state before the
/// dispatcher sees it. A provider must never reuse a revision after reset.
pub fn validate_path<P: Provider + ?Sized>(
    provider: &P,
    revision: u64,
    path: &[Token],
) -> Result<()> {
    let schema = provider.schema();
    schema.validate()?;
    ensure(provider.revision() == revision, "stale path")?;
    ensure(
        !path.is_empty() && path.len() <= schema.max_len,
        "invalid path length",
    )?;
    for (depth, token) in path.iter().enumerate() {
        match provider.next(&path[..depth])? {
            Support::More(c) if c.iter().filter(|v| v.token == *token).count() == 1 => (),
            _ => {
                return Err(Error::Action(format!(
                    "invalid token {token:?} at prefix {depth}"
                )));
            }
        }
    }
    ensure(
        matches!(provider.next(path)?, Support::Complete) && provider.revision() == revision,
        "incomplete or stale path",
    )
}
impl Trace {
    pub fn check(&self) -> Result<()> {
        self.state.validate(&self.schema)?;
        ensure(
            !self.choices.is_empty()
                && self.choices.len() <= self.schema.max_len
                && self.value.is_finite(),
            "malformed trace",
        )?;
        let already_sorted = self.state.entities.windows(2).all(|p| p[0].key < p[1].key);
        let sorted_ids: Vec<u64> = if already_sorted {
            vec![]
        } else {
            let mut ids: Vec<u64> = self.state.entities.iter().map(|e| e.key).collect();
            ids.sort_unstable();
            ids
        };
        let has_entity = |k: u64| {
            if already_sorted {
                self.state
                    .entities
                    .binary_search_by_key(&k, |e| e.key)
                    .is_ok()
            } else {
                sorted_ids.binary_search(&k).is_ok()
            }
        };
        let mut logp = 0.;
        for c in &self.choices {
            let first = c
                .candidates
                .first()
                .ok_or_else(|| Error::Action("empty live support".into()))?;
            ensure(
                usize::from(first.token.head) < self.schema.heads
                    && c.candidates
                        .windows(2)
                        .all(|pair| pair[0].token < pair[1].token)
                    && c.candidates.iter().all(|cand| {
                        cand.token.head == first.token.head
                            && cand.features.len() == self.schema.candidate
                            && cand.features.iter().all(|v| v.is_finite())
                            && cand.bias.abs() <= 100.
                            && match cand.token.value {
                                Value::Entity(k) => has_entity(k),
                                _ => true,
                            }
                    }),
                "invalid candidate, mixed head, missing entity or duplicate binding",
            )?;
            ensure(
                c.chosen < c.candidates.len()
                    && c.candidates.len() == c.probabilities.len()
                    && c.probabilities.iter().all(|&p| p > 0. && p <= 1.)
                    && (c.probabilities.iter().sum::<f64>() - 1.).abs() < 1e-8,
                "malformed categorical record",
            )?;
            logp += c.probabilities[c.chosen].ln();
        }
        ensure(
            (self.log_prob - logp).abs() < 1e-8,
            "joint log likelihood mismatch",
        )
    }
    pub fn validate<P: Provider + ?Sized>(&self, provider: &P) -> Result<()> {
        self.check()?;
        ensure(
            self.schema == provider.schema() && self.revision == provider.revision(),
            "schema or revision mismatch",
        )?;
        let path = self.tokens();
        for (i, c) in self.choices.iter().enumerate() {
            let Support::More(mut support) = provider.next(&path[..i])? else {
                return Err(Error::Action(format!("unexpected completion at {i}")));
            };
            support.sort_by_key(|v| v.token);
            ensure(support == c.candidates, "public support changed")?;
        }
        ensure(
            matches!(provider.next(&path)?, Support::Complete)
                && self.revision == provider.revision(),
            "incomplete or stale path",
        )
    }
}
impl<P: Provider + ?Sized> Provider for &P {
    fn schema(&self) -> Schema {
        (**self).schema()
    }
    fn revision(&self) -> u64 {
        (**self).revision()
    }
    fn next(&self, prefix: &[Token]) -> Result<Support> {
        (**self).next(prefix)
    }
}

/// A lambda specified per physical tick. None disables decay.
pub fn physical_lambda(half_life_seconds: Option<f64>, ticks_per_second: f64) -> Result<f64> {
    ensure(
        ticks_per_second.is_finite() && ticks_per_second > 0.,
        "invalid tick rate",
    )?;
    match half_life_seconds {
        None => Ok(1.),
        Some(h) => {
            ensure(h.is_finite() && h > 0., "invalid half life")?;
            Ok((-1. / (ticks_per_second * h)).exp2())
        }
    }
}
/// Chronological steps from one lane. A fragment end has no following
/// advantage. A factual truncation retains its bootstrap but cuts the trace.
pub fn targets(steps: &[Transition], gamma: f64, lambda: f64) -> Result<Vec<Target>> {
    ensure(
        !steps.is_empty() && (0.0..=1.).contains(&lambda) && (0.0..=1.).contains(&gamma),
        "invalid trace or physical discount",
    )?;
    let mut tail = 0.;
    let mut out = Vec::with_capacity(steps.len());
    for s in steps.iter().rev() {
        ensure(
            !(s.terminated && s.truncated) && s.next_value.is_finite() && s.trace.value.is_finite(),
            "invalid bootstrap",
        )?;
        let (factual, discount) = s.reward.discounted_f64(gamma)?;
        let reward = s.training.unwrap_or(factual);
        let delta = reward
            + if s.terminated {
                0.
            } else {
                discount * s.next_value
            }
            - s.trace.value;
        let continuation = if s.terminated || s.truncated {
            0.
        } else {
            tail
        };
        tail = delta + discount * lambda.powf(s.reward.duration() as f64) * continuation;
        let target = tail + s.trace.value;
        ensure(tail.is_finite() && target.is_finite(), "nonfinite target")?;
        out.push(Target {
            advantage: tail,
            delta,
            target,
            discount,
            reward,
        });
    }
    out.reverse();
    Ok(out)
}

/// Public protocol for a lazy environment. The dispatcher must validate all
/// tokens before mutating, including on direct calls independent of a learner.
pub trait Environment: Provider {
    fn observe(&self) -> State;
    fn dispatch(&mut self, revision: u64, path: &[Token]) -> Result<Receipt>;
}
#[derive(Clone, Debug)]
pub struct Receipt {
    pub reward: Reward,
    pub terminated: bool,
    pub truncated: bool,
}
impl Trace {
    pub fn execute(&self, env: &mut impl Environment) -> Result<Receipt> {
        self.validate(env)?;
        let mut present = env.observe();
        let mut recorded = self.state.clone();
        present.entities.sort_unstable_by_key(|e| e.key);
        recorded.entities.sort_unstable_by_key(|e| e.key);
        ensure(present == recorded, "state changed before dispatch")?;
        env.dispatch(self.revision, &self.tokens())
    }
}
