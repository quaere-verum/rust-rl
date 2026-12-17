//! Generic on-policy multi-task curriculum schedulers.
//!
//! Allocates rollout lanes across a fixed list of task slots using freshly
//! collected on-policy episode outcomes (no off-policy trajectory reuse).
use crate::{Error, Result, core::ensure};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn draw(word: &mut u64) -> f64 {
    *word = word.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut v = *word;
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((v ^ (v >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlrMetric {
    #[default]
    PositiveValueLoss,
    AbsGae,
    SuccessGap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum SchedulerConfig {
    /// Equal weight across all tasks.
    Uniform,
    /// Static weights (normalized to sum to 1).
    Fixed { weights: Vec<f64> },
    /// Teacher-Student Curriculum Learning (Matiisen et al., 2020) with
    /// optional forgetting boost and minimum per-task probability floor.
    Tscl {
        window: usize,
        ema: f64,
        temp: f64,
        floor: f64,
        #[serde(default)]
        forgetting_weight: f64,
        #[serde(default)]
        use_abs_lp: bool,
    },
    /// Prioritized Level Replay (Jiang et al., 2021) at task-family granularity,
    /// combining a value-loss/regret proxy with staleness weighting.
    Plr {
        ema: f64,
        score_temp: f64,
        staleness_coef: f64,
        floor: f64,
        #[serde(default)]
        metric: PlrMetric,
    },
    /// Non-stationary adversarial bandit (EXP3.S) over absolute learning progress.
    Exp3S {
        window: usize,
        gamma: f64,
        alpha: f64,
        eta: f64,
        floor: f64,
    },
    /// Hybrid combining learning progress, positive value loss, forgetting, and staleness.
    Hybrid {
        window: usize,
        ema: f64,
        lp_weight: f64,
        pvl_weight: f64,
        forget_weight: f64,
        staleness_coef: f64,
        temp: f64,
        floor: f64,
    },
}

/// Summary of fresh on-policy episodes observed for one task slot in an update.
#[derive(Clone, Copy, Debug, Default)]
pub struct TaskObservation {
    /// Mean task competence (e.g. completion rate or normalized score in `[0, 1+]`).
    pub score: f64,
    /// Mean positive value loss `mean(max(GAE_t, 0))` across decisions.
    pub pvl: f64,
    /// Mean `|GAE_t|` across decisions.
    pub abs_gae: f64,
    /// Optional target ceiling for `SuccessGap` (defaults to `1.0`).
    pub ceiling: f64,
    /// Number of episodes collected for this task in the current update.
    pub episodes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SlotState {
    history: VecDeque<f64>,
    ema_score: Option<f64>,
    peak_score: f64,
    ema_pvl: f64,
    ema_abs_gae: f64,
    ema_gap: f64,
    ema_lp: f64,
    last_seen: u64,
    total_episodes: u64,
    exp3_log_w: f64,
}

impl Default for SlotState {
    fn default() -> Self {
        Self {
            history: VecDeque::new(),
            ema_score: None,
            peak_score: 0.,
            ema_pvl: 0.,
            ema_abs_gae: 0.,
            ema_gap: 1.,
            ema_lp: 0.,
            last_seen: 0,
            total_episodes: 0,
            exp3_log_w: 0.,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskScheduler {
    pub config: SchedulerConfig,
    slots: Vec<SlotState>,
    weights: Vec<f64>,
    step: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchedulerSnapshot {
    pub step: u64,
    pub weights: Vec<f64>,
    pub ema_score: Vec<f64>,
    pub peak_score: Vec<f64>,
    pub ema_lp: Vec<f64>,
    pub ema_pvl: Vec<f64>,
    pub staleness: Vec<u64>,
    pub total_episodes: Vec<u64>,
}

fn slope(hist: &VecDeque<f64>) -> f64 {
    let n = hist.len();
    if n < 2 {
        return 0.;
    }
    let nf = n as f64;
    let mx = 0.5 * (nf - 1.);
    let my = hist.iter().sum::<f64>() / nf;
    let mut num = 0.;
    let mut den = 0.;
    for (i, &y) in hist.iter().enumerate() {
        let dx = i as f64 - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den > 0. { num / den } else { 0. }
}

fn softmax_temp(scores: &[f64], temp: f64) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let inv = 1. / temp.max(1e-6);
    let exps: Vec<f64> = scores.iter().map(|&s| ((s - max) * inv).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0. && sum.is_finite() {
        exps.into_iter().map(|e| e / sum).collect()
    } else {
        vec![1. / scores.len() as f64; scores.len()]
    }
}

fn apply_floor(probs: &mut [f64], floor: f64) {
    let k = probs.len();
    let f = floor.clamp(0., 1. / k as f64);
    let rem = 1. - f * k as f64;
    for p in probs.iter_mut() {
        *p = f + rem * (*p);
    }
    let sum: f64 = probs.iter().sum();
    if sum > 0. {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self, n_tasks: usize) -> Result<()> {
        ensure(n_tasks > 0, "scheduler requires at least one task")?;
        let check_floor = |floor: f64| {
            ensure(
                floor.is_finite() && floor >= 0. && floor * n_tasks as f64 <= 1. + 1e-12,
                "scheduler floor exceeds 1 / n_tasks",
            )
        };
        let check_ema = |ema: f64| {
            ensure(
                ema.is_finite() && ema > 0. && ema <= 1.,
                "scheduler ema must be in (0, 1]",
            )
        };
        match self {
            Self::Uniform => Ok(()),
            Self::Fixed { weights } => ensure(
                weights.len() == n_tasks && weights.iter().all(|w| w.is_finite() && *w > 0.),
                "fixed scheduler weights must match n_tasks and be positive finite",
            ),
            Self::Tscl {
                window,
                ema,
                temp,
                floor,
                forgetting_weight,
                ..
            } => {
                ensure(*window >= 2, "tscl window must be >= 2")?;
                check_ema(*ema)?;
                ensure(temp.is_finite() && *temp > 0., "tscl temp must be positive")?;
                ensure(
                    forgetting_weight.is_finite() && *forgetting_weight >= 0.,
                    "forgetting_weight must be non-negative",
                )?;
                check_floor(*floor)
            }
            Self::Plr {
                ema,
                score_temp,
                staleness_coef,
                floor,
                ..
            } => {
                check_ema(*ema)?;
                ensure(
                    score_temp.is_finite() && *score_temp > 0.,
                    "plr score_temp must be positive",
                )?;
                ensure(
                    staleness_coef.is_finite() && (0.0..=1.0).contains(staleness_coef),
                    "plr staleness_coef must be in [0, 1]",
                )?;
                check_floor(*floor)
            }
            Self::Exp3S {
                window,
                gamma,
                alpha,
                eta,
                floor,
            } => {
                ensure(*window >= 2, "exp3s window must be >= 2")?;
                ensure(
                    gamma.is_finite()
                        && (0.0..=1.0).contains(gamma)
                        && alpha.is_finite()
                        && (0.0..=1.0).contains(alpha)
                        && eta.is_finite()
                        && *eta > 0.,
                    "invalid exp3s parameters",
                )?;
                check_floor(*floor)
            }
            Self::Hybrid {
                window,
                ema,
                lp_weight,
                pvl_weight,
                forget_weight,
                staleness_coef,
                temp,
                floor,
            } => {
                ensure(*window >= 2, "hybrid window must be >= 2")?;
                check_ema(*ema)?;
                ensure(
                    [lp_weight, pvl_weight, forget_weight]
                        .iter()
                        .all(|w| w.is_finite() && **w >= 0.)
                        && staleness_coef.is_finite()
                        && (0.0..=1.0).contains(staleness_coef)
                        && temp.is_finite()
                        && *temp > 0.,
                    "invalid hybrid scheduler parameters",
                )?;
                check_floor(*floor)
            }
        }
    }
}

impl TaskScheduler {
    pub fn new(config: SchedulerConfig, n_tasks: usize) -> Result<Self> {
        config.validate(n_tasks)?;
        let weights = match &config {
            SchedulerConfig::Fixed { weights } => {
                let s: f64 = weights.iter().sum();
                weights.iter().map(|w| w / s).collect()
            }
            _ => vec![1. / n_tasks as f64; n_tasks],
        };
        Ok(Self {
            config,
            slots: vec![SlotState::default(); n_tasks],
            weights,
            step: 0,
        })
    }

    pub fn validate(&self, n_tasks: usize) -> Result<()> {
        self.config.validate(n_tasks)?;
        if self.slots.len() != n_tasks || self.weights.len() != n_tasks {
            return Err(Error::Config("scheduler slot count mismatch".into()));
        }
        Ok(())
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            step: self.step,
            weights: self.weights.clone(),
            ema_score: self
                .slots
                .iter()
                .map(|s| s.ema_score.unwrap_or(0.))
                .collect(),
            peak_score: self.slots.iter().map(|s| s.peak_score).collect(),
            ema_lp: self.slots.iter().map(|s| s.ema_lp).collect(),
            ema_pvl: self.slots.iter().map(|s| s.ema_pvl).collect(),
            staleness: self
                .slots
                .iter()
                .map(|s| self.step.saturating_sub(s.last_seen))
                .collect(),
            total_episodes: self.slots.iter().map(|s| s.total_episodes).collect(),
        }
    }

    /// Deterministically allocate `lanes` slots in proportion to current weights
    /// using systematic stochastic rounding, then shuffle.
    pub fn allocate_lanes(&self, lanes: usize, seed: u64) -> Vec<usize> {
        let total: f64 = self.weights.iter().sum();
        let exact: Vec<f64> = self
            .weights
            .iter()
            .map(|&w| w / total * lanes as f64)
            .collect();
        let mut counts: Vec<usize> = exact.iter().map(|&x| x.floor() as usize).collect();
        let mut rem = lanes.saturating_sub(counts.iter().sum());
        let mut fracs: Vec<(usize, f64)> = exact
            .iter()
            .enumerate()
            .map(|(i, &x)| (i, x - x.floor()))
            .collect();
        let mut rng = seed ^ self.step.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
        if rem > 0 {
            let mut offset = draw(&mut rng);
            let frac_sum: f64 = fracs.iter().map(|&(_, f)| f).sum();
            if frac_sum > 1e-12 {
                let mut acc = 0.;
                for &(i, f) in &fracs {
                    acc += f;
                    while rem > 0 && acc + 1e-12 >= offset {
                        counts[i] += 1;
                        rem -= 1;
                        offset += 1.;
                    }
                }
            }
            fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut k = 0;
            while rem > 0 {
                counts[fracs[k % fracs.len()].0] += 1;
                rem -= 1;
                k += 1;
            }
        }
        let mut out = Vec::with_capacity(lanes);
        for (i, c) in counts.into_iter().enumerate() {
            out.extend(std::iter::repeat_n(i, c));
        }
        for k in (1..out.len()).rev() {
            let j = (draw(&mut rng) * (k + 1) as f64) as usize;
            out.swap(k, j);
        }
        out
    }

    pub fn observe(&mut self, obs: &[TaskObservation]) -> Result<()> {
        ensure(obs.len() == self.slots.len(), "observation slot mismatch")?;
        self.step += 1;
        let window = match self.config {
            SchedulerConfig::Tscl { window, .. }
            | SchedulerConfig::Exp3S { window, .. }
            | SchedulerConfig::Hybrid { window, .. } => window,
            _ => 8,
        };
        let ema = match self.config {
            SchedulerConfig::Tscl { ema, .. }
            | SchedulerConfig::Plr { ema, .. }
            | SchedulerConfig::Hybrid { ema, .. } => ema,
            _ => 0.2,
        };
        let prev_weights = self.weights.clone();
        for (slot, o) in self.slots.iter_mut().zip(obs) {
            if o.episodes == 0 {
                continue;
            }
            let sc = o.score.clamp(0., 10.);
            let ceil = if o.ceiling > 0. { o.ceiling } else { 1. };
            slot.history.push_back(sc);
            while slot.history.len() > window {
                slot.history.pop_front();
            }
            slot.ema_score = Some(match slot.ema_score {
                None => sc,
                Some(prev) => (1. - ema) * prev + ema * sc,
            });
            let cur = slot.ema_score.unwrap();
            if cur > slot.peak_score {
                slot.peak_score = cur;
            }
            if slot.total_episodes == 0 {
                slot.ema_pvl = o.pvl.max(0.);
                slot.ema_abs_gae = o.abs_gae.max(0.);
                slot.ema_gap = (ceil - sc).max(0.);
            } else {
                slot.ema_pvl = (1. - ema) * slot.ema_pvl + ema * o.pvl.max(0.);
                slot.ema_abs_gae = (1. - ema) * slot.ema_abs_gae + ema * o.abs_gae.max(0.);
                slot.ema_gap = (1. - ema) * slot.ema_gap + ema * (ceil - sc).max(0.);
            }
            let lp = slope(&slot.history);
            slot.ema_lp = (1. - ema) * slot.ema_lp + ema * lp;
            slot.last_seen = self.step;
            slot.total_episodes += o.episodes as u64;
        }
        let k = self.slots.len();
        let staleness_probs = || -> Vec<f64> {
            let vals: Vec<f64> = self
                .slots
                .iter()
                .map(|s| self.step.saturating_sub(s.last_seen) as f64)
                .collect();
            let sum: f64 = vals.iter().sum();
            if sum > 0. {
                vals.into_iter().map(|v| v / sum).collect()
            } else {
                vec![1. / k as f64; k]
            }
        };
        let norm_01 = |vals: &[f64]| -> Vec<f64> {
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
            let sd = var.sqrt().max(1e-6);
            vals.iter()
                .map(|v| ((v - mean) / sd).clamp(-3., 3.))
                .collect()
        };
        match self.config {
            SchedulerConfig::Uniform | SchedulerConfig::Fixed { .. } => {}
            SchedulerConfig::Tscl {
                temp,
                floor,
                forgetting_weight,
                use_abs_lp,
                ..
            } => {
                let raw: Vec<f64> = self
                    .slots
                    .iter()
                    .map(|s| {
                        let lp = if use_abs_lp {
                            s.ema_lp.abs()
                        } else {
                            s.ema_lp.max(0.)
                        };
                        let forget = (s.peak_score - s.ema_score.unwrap_or(0.)).max(0.);
                        lp * 10. + forgetting_weight * forget
                    })
                    .collect();
                let mut p = softmax_temp(&raw, temp);
                apply_floor(&mut p, floor);
                self.weights = p;
            }
            SchedulerConfig::Plr {
                score_temp,
                staleness_coef,
                floor,
                metric,
                ..
            } => {
                let raw: Vec<f64> = self
                    .slots
                    .iter()
                    .map(|s| match metric {
                        PlrMetric::PositiveValueLoss => s.ema_pvl,
                        PlrMetric::AbsGae => s.ema_abs_gae,
                        PlrMetric::SuccessGap => s.ema_gap,
                    })
                    .collect();
                // Rank-based or standardized prioritization for scale invariance across tasks.
                let ps = softmax_temp(&norm_01(&raw), score_temp);
                let pc = staleness_probs();
                let mut p: Vec<f64> = ps
                    .into_iter()
                    .zip(pc)
                    .map(|(a, b)| (1. - staleness_coef) * a + staleness_coef * b)
                    .collect();
                apply_floor(&mut p, floor);
                self.weights = p;
            }
            SchedulerConfig::Exp3S {
                gamma,
                alpha,
                eta,
                floor,
                ..
            } => {
                let max_lw = self
                    .slots
                    .iter()
                    .map(|s| s.exp3_log_w)
                    .fold(f64::NEG_INFINITY, f64::max);
                let sum_w: f64 = self
                    .slots
                    .iter()
                    .map(|s| (s.exp3_log_w - max_lw).exp())
                    .sum();
                let mut next_lw = Vec::with_capacity(k);
                for (i, (slot, o)) in self.slots.iter().zip(obs).enumerate() {
                    let wi = (slot.exp3_log_w - max_lw).exp();
                    let r_hat = if o.episodes > 0 {
                        (slot.ema_lp.abs() * 10.).min(1.) / prev_weights[i].max(1e-3)
                    } else {
                        0.
                    };
                    let nw = (wi * (eta * r_hat).exp() + (alpha / k as f64) * sum_w).max(1e-30);
                    next_lw.push(nw.ln());
                }
                let m = next_lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for (slot, lw) in self.slots.iter_mut().zip(next_lw) {
                    slot.exp3_log_w = lw - m;
                }
                let mut p = softmax_temp(
                    &self.slots.iter().map(|s| s.exp3_log_w).collect::<Vec<_>>(),
                    1.,
                );
                for pi in &mut p {
                    *pi = (1. - gamma) * (*pi) + gamma / k as f64;
                }
                apply_floor(&mut p, floor);
                self.weights = p;
            }
            SchedulerConfig::Hybrid {
                lp_weight,
                pvl_weight,
                forget_weight,
                staleness_coef,
                temp,
                floor,
                ..
            } => {
                let lps: Vec<f64> = self.slots.iter().map(|s| s.ema_lp.max(0.) * 10.).collect();
                let pvls: Vec<f64> = self.slots.iter().map(|s| s.ema_pvl).collect();
                let forgets: Vec<f64> = self
                    .slots
                    .iter()
                    .map(|s| (s.peak_score - s.ema_score.unwrap_or(0.)).max(0.))
                    .collect();
                let nl = norm_01(&lps);
                let np = norm_01(&pvls);
                let nf = norm_01(&forgets);
                let scores: Vec<f64> = (0..k)
                    .map(|i| lp_weight * nl[i] + pvl_weight * np[i] + forget_weight * nf[i])
                    .collect();
                let ps = softmax_temp(&scores, temp);
                let pc = staleness_probs();
                let mut p: Vec<f64> = ps
                    .into_iter()
                    .zip(pc)
                    .map(|(a, b)| (1. - staleness_coef) * a + staleness_coef * b)
                    .collect();
                apply_floor(&mut p, floor);
                self.weights = p;
            }
        }
        Ok(())
    }
}
