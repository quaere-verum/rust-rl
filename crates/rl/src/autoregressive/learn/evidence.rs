//! Frozen episodic objectives and opt-in policy controls.
use super::*;
use std::ops::Range;

/// The targets borrow no current network predictions. A minibatch selects
/// entire episodes from the original rollout without renormalisation.
pub struct Frozen<'a> {
    episodes: &'a [Vec<Transition>],
    pub raw: Vec<Vec<Target>>,
    pub targets: Vec<Vec<Target>>,
    pub mean: f64,
    pub std: f64,
    pub normalize: bool,
}
impl<'a> Frozen<'a> {
    pub fn new(
        episodes: &'a [Vec<Transition>],
        gamma: f64,
        lambda: f64,
        normalize: bool,
    ) -> Result<Self> {
        Self::new_grouped(episodes, None, gamma, lambda, normalize)
    }
    /// Like `new`, optionally normalizing advantages independently within each
    /// caller-supplied episode group (for groups with at least two episodes;
    /// singleton groups fall back to global statistics).
    pub fn new_grouped(
        episodes: &'a [Vec<Transition>],
        groups: Option<&[usize]>,
        gamma: f64,
        lambda: f64,
        normalize: bool,
    ) -> Result<Self> {
        ensure(!episodes.is_empty(), "no samples")?;
        if let Some(g) = groups {
            ensure(g.len() == episodes.len(), "group slice length mismatch")?;
        }
        let mut raw = Vec::with_capacity(episodes.len());
        for episode in episodes {
            ensure(
                !episode.is_empty()
                    && episode
                        .iter()
                        .rev()
                        .skip(1)
                        .all(|s| !s.terminated && !s.truncated),
                "split each lane at reset before PPO",
            )?;
            for s in episode {
                s.trace.check()?;
            }
            raw.push(targets(episode, gamma, lambda)?);
        }
        let count = raw.iter().map(Vec::len).sum::<usize>() as f64;
        let mean = raw.iter().flatten().map(|t| t.advantage).sum::<f64>() / count;
        let variance = raw
            .iter()
            .flatten()
            .map(|t| (t.advantage - mean).powi(2))
            .sum::<f64>()
            / count;
        let mut targets = raw.clone();
        if normalize {
            if let Some(g) = groups {
                let mut ep_counts = std::collections::BTreeMap::<usize, usize>::new();
                for &gid in g {
                    *ep_counts.entry(gid).or_insert(0) += 1;
                }
                let mut stats = std::collections::BTreeMap::<usize, (f64, f64)>::new();
                for (&gid, &n_ep) in &ep_counts {
                    if n_ep < 2 {
                        continue;
                    }
                    let mut n = 0usize;
                    let mut sum = 0.;
                    for (ep, &eg) in raw.iter().zip(g) {
                        if eg == gid {
                            n += ep.len();
                            sum += ep.iter().map(|t| t.advantage).sum::<f64>();
                        }
                    }
                    let gm = sum / n as f64;
                    let mut gv = 0.;
                    for (ep, &eg) in raw.iter().zip(g) {
                        if eg == gid {
                            gv += ep.iter().map(|t| (t.advantage - gm).powi(2)).sum::<f64>();
                        }
                    }
                    gv /= n as f64;
                    stats.insert(gid, (gm, gv));
                }
                for (ep, &eg) in targets.iter_mut().zip(g) {
                    let (gm, gv) = stats.get(&eg).copied().unwrap_or((mean, variance));
                    let denom = (gv + 1e-8).sqrt();
                    for t in ep {
                        t.advantage = (t.advantage - gm) / denom;
                    }
                }
            } else {
                for t in targets.iter_mut().flatten() {
                    t.advantage = (t.advantage - mean) / (variance + 1e-8).sqrt();
                }
            }
        }
        Ok(Self {
            episodes,
            raw,
            targets,
            mean,
            std: variance.sqrt(),
            normalize,
        })
    }
}
/// Descent coordinates. Critic includes its coefficient and the shared
/// encoder VJP. Actor is the residual of the actual combined backward pass.
pub struct Gradients {
    pub actor: Vec<f64>,
    pub critic: Vec<f64>,
    pub total: Vec<f64>,
    pub stats: Stats,
    shared: usize,
}
impl Gradients {
    pub(super) fn new(
        stats: Stats,
        total: Vec<f64>,
        through: Vec<f64>,
        counts: Counts,
        denominator: usize,
    ) -> Self {
        let mut critic = vec![0.; total.len()];
        for (x, y) in critic.iter_mut().zip(through) {
            *x = y / denominator as f64;
        }
        let head = counts.shared..counts.shared + counts.critic;
        critic[head.clone()].copy_from_slice(&total[head]);
        let actor = total.iter().zip(&critic).map(|(x, y)| x - y).collect();
        Self {
            actor,
            critic,
            total,
            stats,
            shared: counts.shared,
        }
    }
    /// Stop just the critic gradient into actor features.
    pub fn combined(&self, groups: Groups) -> Vec<f64> {
        let mut g = self.total.clone();
        if groups.stop_critic {
            g[..self.shared].copy_from_slice(&self.actor[..self.shared]);
        }
        g
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Groups {
    pub stop_critic: bool,
    /// Learning rate for critic-owned parameters only.
    pub critic_lr: Option<f64>,
    /// If supplied, clip critic-owned parameters independently. Otherwise
    /// apply a single global norm limit to the combined gradient.
    pub critic_max_grad: Option<f64>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StepInfo {
    pub before: f64,
    pub after: f64,
    pub displacement: f64,
    pub scale: f64,
    pub critic_scale: f64,
    pub correction1: f64,
    pub correction2: f64,
}
impl Model {
    pub(super) fn unexpanded(&self) -> bool {
        self.updates == 0 && self.direct.is_none() && self.context.is_none() && !self.separate
    }
    pub(super) fn extended_layout(&self) -> Result<Layout> {
        let mut l = Layout::new(&self.schema, self.network, self.priors.as_ref())?;
        let mut end = l.counts.total;
        for (opt, mat, dim) in [
            (&self.direct, &mut l.direct, self.schema.candidate),
            (
                &self.context,
                &mut l.context,
                self.schema.candidate + self.network.width + self.schema.heads,
            ),
        ] {
            if let Some(p) = opt {
                ensure(
                    p.gain.is_finite()
                        && p.gain > 0.
                        && !p.heads.is_empty()
                        && p.heads.windows(2).all(|h| h[0] < h[1])
                        && p.heads.iter().all(|&h| usize::from(h) < self.schema.heads),
                    "invalid score control",
                )?;
                *mat = Mat {
                    start: end,
                    rows: dim,
                    cols: self.network.head + 1,
                };
                end += mat.rows * mat.cols;
            }
        }
        l.duplicate = end;
        if self.separate {
            end += l.encoder_end;
            l.counts.critic += l.counts.shared;
            l.counts.shared = 0;
        }
        ensure(end <= 16_000_000, "parameter count exceeds limit")?;
        l.counts.total = end;
        l.counts.actor = end - l.counts.critic - l.counts.shared;
        Ok(l)
    }
    fn add_surface(mut self, heads: &[u16], gain: f32, direct: bool) -> Result<Self> {
        self.validate()?;
        ensure(
            !self.separate
                && self.updates == 0
                && if direct {
                    self.direct.is_none() && self.context.is_none()
                } else {
                    self.context.is_none()
                },
            "configure direct, context, separate in order before training",
        )?;
        let mut heads = heads.to_vec();
        heads.sort_unstable();
        let spec = Some(PriorHeads { heads, gain });
        if direct {
            self.direct = spec
        } else {
            self.context = spec
        };
        let end = self.layout()?.counts.total;
        self.params.resize(end, 0.);
        self.m.resize(end, 0.);
        self.v.resize(end, 0.);
        Ok(self)
    }
    /// Replace the nonlinear candidate score on selected heads with
    /// feature × affine(prefix) logits. Disjoint one-hot feature columns
    /// give independent categorical readouts; identical columns tie scores.
    pub fn with_direct_heads(self, heads: &[u16], gain: f32) -> Result<Self> {
        self.add_surface(heads, gain, true)
    }
    /// Add a zero-initialised, prefix-conditioned linear readout over
    /// candidate features and the selected entity embedding, shared by heads.
    pub fn with_context_heads(self, heads: &[u16], gain: f32) -> Result<Self> {
        self.add_surface(heads, gain, false)
    }
    /// Duplicate the encoder with exactly matching initial predictions.
    pub fn with_separate_critic(mut self) -> Result<Self> {
        self.validate()?;
        ensure(
            !self.separate && self.updates == 0,
            "separate encoders require initial model",
        )?;
        self.separate = true;
        let l = self.layout()?;
        self.params.extend_from_within(..l.encoder_end);
        self.m.resize(l.counts.total, 0.);
        self.v.resize(l.counts.total, 0.);
        Ok(self)
    }
    /// Disjoint flat ranges. In a split model the actor encoder follows
    /// the readout parameters and the original encoder belongs to the critic.
    pub fn blocks(&self) -> Vec<(&'static str, Range<usize>)> {
        let l = self.layout().expect("validated model");
        let mut out = vec![
            (
                if self.separate {
                    "critic_encoder"
                } else {
                    "shared"
                },
                0..l.encoder_end,
            ),
            ("value", l.encoder_end..l.keys.start),
            ("keys", l.keys.start..l.query.start),
            ("query", l.query.start..l.recurrence.start),
            ("recurrence", l.recurrence.start..l.residual_heads.start),
        ];
        for (name, m) in [
            ("prior_gain", l.residual_heads),
            ("offsets", l.offsets),
            ("direct", l.direct),
            ("context", l.context),
        ] {
            if m.rows > 0 {
                out.push((name, m.start..m.start + m.rows * m.cols));
            }
        }
        if self.separate {
            out.push(("actor_encoder", l.duplicate..self.params.len()));
        }
        out
    }
    pub fn moments(&self) -> (&[f64], &[f64]) {
        (&self.m, &self.v)
    }
    /// Perturb a diagnostic copy, retaining the optimizer state.
    pub fn with_parameters(&self, params: &[f32]) -> Result<Self> {
        let mut next = self.clone();
        next.params = params.to_vec();
        next.validate()?;
        Ok(next)
    }
    pub fn representation(&self, state: &State) -> Result<Vec<f32>> {
        let l = self.layout()?;
        self.validate()?;
        to_vec(
            self.encode(&[state], &l, &vec_on(&self.params, &infer_device()), false)?
                .global
                .reshape([self.network.head]),
        )
    }
    /// Exact pre-softmax scores, including fixed candidate biases.
    pub fn logits(&self, t: &Trace) -> Result<Vec<Vec<f64>>> {
        Ok(self
            .replay_with_scores(
                &[t],
                &vec_on(&self.params, &infer_device()),
                true,
                false,
                false,
            )?
            .logits
            .remove(0))
    }
    /// Gradient of the sum of weighted joint log probabilities. Weights
    /// are held constant and no division by the row count is performed.
    pub fn score_gradient(&self, traces: &[Trace], scales: &[f64]) -> Result<Vec<f64>> {
        ensure(
            traces.len() == scales.len() && scales.iter().all(|x| x.is_finite()),
            "invalid logp weights",
        )?;
        let rows = traces
            .iter()
            .zip(scales)
            .map(|(t, &s)| Row {
                behavior: t,
                target: None,
                score: Some((s, None)),
            })
            .collect::<Vec<_>>();
        Ok(self.differentiate(&rows, 1, Optim::default())?.1)
    }
    /// Gradient of log probability of one selected token, including all
    /// parameters used to compute that prefix and its conditional law.
    pub fn head_gradient(&self, t: &Trace, depth: usize) -> Result<Vec<f64>> {
        ensure(depth < t.choices.len(), "missing conditional choice")?;
        Ok(self
            .differentiate(
                &[Row {
                    behavior: t,
                    target: None,
                    score: Some((1., Some(depth))),
                }],
                1,
                Optim::default(),
            )?
            .1)
    }
    fn frozen_gradient_inner(
        &self,
        batch: &Frozen<'_>,
        indices: &[usize],
        optim: Optim,
        split_shared: bool,
    ) -> Result<Gradients> {
        ensure(
            optim.normalize == batch.normalize,
            "freeze normalization before minibatching",
        )?;
        let mut rows = vec![];
        for &i in indices {
            let lane = batch
                .episodes
                .get(i)
                .ok_or_else(|| Error::Config("missing episode".into()))?;
            ensure(
                batch.targets.get(i).is_some_and(|t| t.len() == lane.len()),
                "missing targets",
            )?;
            for (s, y) in lane.iter().zip(&batch.targets[i]) {
                rows.push(Row {
                    behavior: &s.trace,
                    target: Some(y.clone()),
                    score: None,
                });
            }
        }
        let mut g =
            self.differentiate_parts_with(&rows, indices.len(), optim, true, split_shared)?;
        g.stats.advantage_mean = batch.mean;
        g.stats.advantage_std = batch.std;
        Ok(g)
    }
    pub fn frozen_gradient(
        &self,
        batch: &Frozen<'_>,
        indices: &[usize],
        optim: Optim,
    ) -> Result<Gradients> {
        self.frozen_gradient_inner(batch, indices, optim, true)
    }
    /// Apply one Adam step over a frozen episode subset, skipping the separate
    /// shared-encoder value VJP unless `groups.stop_critic` requires it.
    /// Produces identical weights and Adam moments to `frozen_gradient` + `apply_gradient`.
    pub fn frozen_update(
        &mut self,
        batch: &Frozen<'_>,
        indices: &[usize],
        optim: Optim,
        groups: Groups,
    ) -> Result<Stats> {
        let split = groups.stop_critic && !self.separate;
        let g = self.frozen_gradient_inner(batch, indices, optim, split)?;
        self.apply_gradient(&g.combined(groups), optim, groups)?;
        Ok(g.stats)
    }
    /// One Adam step on an already combined descent gradient. Group-specific
    /// clipping is applied *before* momentum updates. Call Gradients::combined
    /// before this routine to stop critic interference in shared parameters.
    pub fn apply_gradient(&mut self, g: &[f64], opt: Optim, groups: Groups) -> Result<StepInfo> {
        self.validate()?;
        opt.validate()?;
        ensure(
            g.len() == self.params.len()
                && norm(g).is_finite()
                && [groups.critic_lr, groups.critic_max_grad]
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && *v > 0.),
            "invalid gradient or parameter groups",
        )?;
        let counts = self.counts();
        let critic = counts.shared..counts.shared + counts.critic;
        let before = norm(g);
        let (scale, critic_scale) = if let Some(limit) = groups.critic_max_grad {
            let other = g
                .iter()
                .enumerate()
                .filter(|(i, _)| !critic.contains(i))
                .map(|(_, x)| x * x)
                .sum::<f64>()
                .sqrt();
            (
                opt.max_grad / opt.max_grad.max(other),
                limit / limit.max(norm(&g[critic.clone()])),
            )
        } else {
            let scale = opt.max_grad / opt.max_grad.max(before);
            (scale, scale)
        };
        let mut next = self.clone();
        next.updates = next
            .updates
            .checked_add(1)
            .ok_or_else(|| Error::State("update overflow".into()))?;
        let d1 = 1. - 0.9f64.powf(next.updates as f64);
        let d2 = 1. - 0.999f64.powf(next.updates as f64);
        let mut after = 0.;
        let mut displacement = 0.;
        for (i, &x) in g.iter().enumerate() {
            let (factor, lr) = if critic.contains(&i) {
                (critic_scale, groups.critic_lr.unwrap_or(opt.lr))
            } else {
                (scale, opt.lr)
            };
            let x = x * factor;
            after += x * x;
            next.m[i] = 0.9 * self.m[i] + 0.1 * x;
            next.v[i] = 0.999 * self.v[i] + 0.001 * x * x;
            next.params[i] -= (lr * (next.m[i] / d1) / ((next.v[i] / d2).sqrt() + 1e-8)) as f32;
            displacement += (f64::from(next.params[i]) - f64::from(self.params[i])).powi(2);
        }
        next.validate()?;
        *self = next;
        Ok(StepInfo {
            before,
            after: after.sqrt(),
            displacement: displacement.sqrt(),
            scale,
            critic_scale,
            correction1: d1,
            correction2: d2,
        })
    }
}
