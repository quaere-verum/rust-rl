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
        let n_tasks = self.popart.as_ref().map_or(1, |p| p.num_tasks);
        let mut l = Layout::new(&self.schema, self.network, self.priors.as_ref(), n_tasks)?;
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
        if let Some(p0) = &mut self.init_params {
            p0.resize(end, 0.);
        }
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
        if let Some(p0) = &mut self.init_params {
            p0.extend_from_within(..l.encoder_end);
        }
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
    /// Fine-grained named parameter ranges for per-layer diagnostics.
    pub fn named_blocks(&self) -> Vec<(String, Range<usize>)> {
        let l = self.layout().expect("validated model");
        let rng = |m: Mat| m.start..m.start + m.rows * m.cols;
        let prefix = if self.separate { "critic_enc." } else { "" };
        let mut out = Vec::new();
        let push_enc = |out: &mut Vec<(String, Range<usize>)>, pfx: &str, off: usize| {
            let sr = |m: Mat| (m.start + off)..(m.start + off + m.rows * m.cols);
            out.push((format!("{pfx}inputs"), sr(l.inputs)));
            out.push((format!("{pfx}global"), sr(l.global)));
            if let Some(rel) = &l.relational {
                out.push((format!("{pfx}ln_e"), sr(rel.ln_e)));
                out.push((format!("{pfx}ln_g"), sr(rel.ln_g)));
                out.push((format!("{pfx}film"), sr(rel.film)));
                for (i, blk) in rel.blocks.iter().enumerate() {
                    let end = blk
                        .spatial_bias
                        .map_or(blk.ff2.start + blk.ff2.rows * blk.ff2.cols, |sb| {
                            sb.start + sb.rows * sb.cols
                        });
                    out.push((
                        format!("{pfx}block_{i}"),
                        (blk.ln1.start + off)..(end + off),
                    ));
                }
                for (i, blk) in rel.latent_blocks.iter().enumerate() {
                    out.push((
                        format!("{pfx}latent_{i}"),
                        (blk.ln_e.start + off)..(blk.ff2.start + blk.ff2.rows * blk.ff2.cols + off),
                    ));
                }
                out.push((format!("{pfx}ln_out"), sr(rel.ln_out)));
                out.push((format!("{pfx}fusion"), sr(l.fusion)));
                out.push((format!("{pfx}ln_ctx"), sr(rel.ln_ctx)));
            } else {
                out.push((format!("{pfx}fusion"), sr(l.fusion)));
            }
        };
        push_enc(&mut out, prefix, 0);
        if let Some(rel) = &l.relational {
            out.push(("critic_hidden".into(), rng(rel.critic_hidden)));
            for (i, &(ln, lin)) in rel.critic_extra.iter().enumerate() {
                out.push((
                    format!("critic_extra_{i}"),
                    ln.start..lin.start + lin.rows * lin.cols,
                ));
            }
        }
        out.push(("critic_out".into(), rng(l.critic)));
        out.push(("keys".into(), rng(l.keys)));
        out.push(("query".into(), rng(l.query)));
        out.push(("recurrence".into(), rng(l.recurrence)));
        if let Some(rel) = &l.relational
            && let Some(sp) = rel.spatial_pair
        {
            out.push(("spatial_pair".into(), rng(sp)));
        }
        for (name, m) in [
            ("prior_gain", l.residual_heads),
            ("offsets", l.offsets),
            ("direct", l.direct),
            ("context", l.context),
        ] {
            if m.rows > 0 {
                out.push((name.into(), rng(m)));
            }
        }
        if self.separate {
            push_enc(&mut out, "actor_enc.", l.duplicate);
        }
        out
    }
    /// Boolean mask identifying weight-matrix entries eligible for decoupled
    /// weight decay / `L2-init` (excludes biases and LayerNorm scale/shift rows).
    pub fn decay_mask(&self) -> Vec<bool> {
        let l = self.layout().expect("validated model");
        let mut mask = vec![false; self.params.len()];
        let mark_linear = |mask: &mut [bool], m: Mat, off: usize| {
            if m.rows > 1 {
                let s = m.start + off;
                let n = (m.rows - 1) * m.cols;
                mask[s..s + n].fill(true);
            }
        };
        let mark_full = |mask: &mut [bool], m: Mat, off: usize| {
            let s = m.start + off;
            mask[s..s + m.rows * m.cols].fill(true);
        };
        let mark_enc = |mask: &mut [bool], off: usize| {
            if let Some(rel) = &l.relational {
                mark_linear(mask, l.inputs, off);
                mark_linear(mask, l.global, off);
                mark_linear(mask, rel.film, off);
                for blk in &rel.blocks {
                    for m in [blk.wq, blk.wk, blk.wv] {
                        mark_full(mask, m, off);
                    }
                    for m in [blk.wo, blk.ff1, blk.ff2] {
                        mark_linear(mask, m, off);
                    }
                    if let Some(sb) = blk.spatial_bias {
                        mark_full(mask, sb, off);
                    }
                }
                for blk in &rel.latent_blocks {
                    for m in [blk.wk, blk.wv, blk.wrq, blk.wrk] {
                        mark_full(mask, m, off);
                    }
                    for m in [blk.wq, blk.wg_out, blk.we_out, blk.film, blk.ff1, blk.ff2] {
                        mark_linear(mask, m, off);
                    }
                }
                mark_linear(mask, l.fusion, off);
            } else {
                mark_full(mask, l.inputs, off);
                mark_linear(mask, l.global, off);
                for &m in &l.residual {
                    mark_full(mask, m, off);
                }
                if let Some(attn) = l.attention {
                    for m in attn {
                        mark_full(mask, m, off);
                    }
                }
                mark_full(mask, l.fusion, off);
            }
        };
        mark_enc(&mut mask, 0);
        if let Some(rel) = &l.relational {
            mark_linear(&mut mask, rel.critic_hidden, 0);
            for &(_, lin) in &rel.critic_extra {
                mark_linear(&mut mask, lin, 0);
            }
            mark_linear(&mut mask, l.critic, 0);
            mark_linear(&mut mask, l.keys, 0);
            mark_full(&mut mask, l.query, 0);
            mark_linear(&mut mask, l.recurrence, 0);
            if let Some(sp) = rel.spatial_pair {
                mark_full(&mut mask, sp, 0);
            }
        } else {
            mark_linear(&mut mask, l.critic, 0);
            mark_full(&mut mask, l.keys, 0);
            mark_full(&mut mask, l.query, 0);
            mark_full(&mut mask, l.recurrence, 0);
        }
        for m in [l.residual_heads, l.offsets, l.direct, l.context] {
            if m.rows > 0 {
                mark_full(&mut mask, m, 0);
            }
        }
        if self.separate {
            mark_enc(&mut mask, l.duplicate);
        }
        mask
    }
    /// Soft shrink-and-perturb (Ash & Adams, 2020): `p <- shrink * p + perturb * p_fresh`,
    /// where `p_fresh` is drawn from the model's canonical initialization distribution.
    /// Returns the L2 parameter displacement induced by the perturbation.
    pub fn shrink_and_perturb(
        &mut self,
        shrink: f32,
        perturb: f32,
        seed: u64,
        reset_moments: bool,
        include_norm_bias: bool,
    ) -> Result<f64> {
        self.validate()?;
        ensure(
            shrink.is_finite()
                && (0.0..=1.0).contains(&shrink)
                && perturb.is_finite()
                && perturb >= 0.,
            "invalid shrink-and-perturb coefficients",
        )?;
        let l = self.layout()?;
        let base_fresh = Layout::new(
            &self.schema,
            self.network,
            self.priors.as_ref(),
            self.popart.as_ref().map_or(1, |p| p.num_tasks),
        )?
        .initialize(seed);
        let mut fresh = vec![0.0_f32; self.params.len()];
        fresh[..base_fresh.len()].copy_from_slice(&base_fresh);
        if self.separate {
            let mut actor_fresh = Layout::new(
                &self.schema,
                self.network,
                self.priors.as_ref(),
                self.popart.as_ref().map_or(1, |p| p.num_tasks),
            )?
            .initialize(seed ^ 0xa076_1d64_78bd_642f);
            actor_fresh.truncate(l.encoder_end);
            fresh[l.duplicate..l.duplicate + l.encoder_end].copy_from_slice(&actor_fresh);
        }
        let mask = self.decay_mask();
        let mut sq = 0.;
        for i in 0..self.params.len() {
            if !include_norm_bias && !mask[i] {
                continue;
            }
            let old = self.params[i];
            let new = shrink * old + perturb * fresh[i];
            self.params[i] = new;
            sq += (f64::from(new) - f64::from(old)).powi(2);
            if reset_moments {
                self.m[i] = 0.;
                self.v[i] = 0.;
            }
        }
        self.validate()?;
        Ok(sq.sqrt())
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
        ensure(t.schema == self.schema, "lane count or schema mismatch")?;
        let (_, mut logits) = self.infer_with_tasks(
            &[&t.state],
            &[],
            None,
            Selection::Recorded(&[t], true),
            false,
            false,
        )?;
        Ok(logits.remove(0))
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
                weight: 1.,
                task: 0,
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
                    weight: 1.,
                    task: 0,
                }],
                1,
                Optim::default(),
            )?
            .1)
    }
    #[allow(clippy::too_many_arguments)]
    fn frozen_gradient_inner(
        &self,
        batch: &Frozen<'_>,
        indices: &[usize],
        tasks: Option<&[usize]>,
        optim: Optim,
        head_entropy: Option<&HeadEntropy>,
        grad_mask: GradMask,
        split_shared: bool,
    ) -> Result<Gradients> {
        ensure(
            optim.normalize == batch.normalize,
            "freeze normalization before minibatching",
        )?;
        if let Some(ts) = tasks {
            ensure(
                ts.len() == batch.episodes.len(),
                "task id slice length mismatch",
            )?;
        }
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
            let task = tasks.map_or(0, |ts| ts[i]);
            let weight = match optim.reduction {
                Reduction::MeanEpisodeDecision => 1. / lane.len() as f64,
                Reduction::Episode | Reduction::Decision => 1.,
            };
            for (s, y) in lane.iter().zip(&batch.targets[i]) {
                rows.push(Row {
                    behavior: &s.trace,
                    target: Some(y.clone()),
                    score: None,
                    weight,
                    task,
                });
            }
        }
        let denominator = match optim.reduction {
            Reduction::Decision => rows.len(),
            Reduction::Episode | Reduction::MeanEpisodeDecision => indices.len(),
        };
        let mut g = self.differentiate_parts_ext(
            &rows,
            denominator,
            optim,
            head_entropy,
            grad_mask,
            true,
            split_shared,
        )?;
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
        self.frozen_gradient_inner(batch, indices, None, optim, None, GradMask::ALL, true)
    }
    pub fn frozen_gradient_with(
        &self,
        batch: &Frozen<'_>,
        indices: &[usize],
        tasks: Option<&[usize]>,
        optim: Optim,
        head_entropy: Option<&HeadEntropy>,
        split_shared: bool,
    ) -> Result<Gradients> {
        self.frozen_gradient_inner(
            batch,
            indices,
            tasks,
            optim,
            head_entropy,
            GradMask::ALL,
            split_shared,
        )
    }
    /// Decompose a frozen minibatch gradient into separate PPO policy, entropy,
    /// and critic components using identical targets and reduction conventions.
    pub fn frozen_gradient_parts(
        &self,
        batch: &Frozen<'_>,
        indices: &[usize],
        tasks: Option<&[usize]>,
        optim: Optim,
        head_entropy: Option<&HeadEntropy>,
    ) -> Result<GradientParts> {
        let g_ppo = self.frozen_gradient_inner(
            batch,
            indices,
            tasks,
            optim,
            head_entropy,
            GradMask {
                actor_ppo: true,
                entropy: false,
                critic: false,
            },
            false,
        )?;
        let g_ent = if optim.entropy > 0.
            || head_entropy.is_some_and(|h| !h.is_empty())
            || optim.logit_l2 > 0.
        {
            self.frozen_gradient_inner(
                batch,
                indices,
                tasks,
                optim,
                head_entropy,
                GradMask {
                    actor_ppo: false,
                    entropy: true,
                    critic: false,
                },
                false,
            )?
            .total
        } else {
            vec![0.; self.params.len()]
        };
        let g_crt = if optim.critic > 0. {
            self.frozen_gradient_inner(
                batch,
                indices,
                tasks,
                optim,
                head_entropy,
                GradMask {
                    actor_ppo: false,
                    entropy: false,
                    critic: true,
                },
                false,
            )?
            .total
        } else {
            vec![0.; self.params.len()]
        };
        let total: Vec<f64> = g_ppo
            .total
            .iter()
            .zip(&g_ent)
            .zip(&g_crt)
            .map(|((&a, &e), &c)| a + e + c)
            .collect();
        Ok(GradientParts {
            ppo_actor: g_ppo.total,
            entropy: g_ent,
            critic: g_crt,
            total,
            stats: g_ppo.stats,
        })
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
        self.frozen_update_with(batch, indices, None, optim, groups, None)
    }
    pub fn frozen_update_with(
        &mut self,
        batch: &Frozen<'_>,
        indices: &[usize],
        tasks: Option<&[usize]>,
        optim: Optim,
        groups: Groups,
        head_entropy: Option<&HeadEntropy>,
    ) -> Result<Stats> {
        let split = groups.stop_critic && !self.separate;
        let g = self.frozen_gradient_inner(
            batch,
            indices,
            tasks,
            optim,
            head_entropy,
            GradMask::ALL,
            split,
        )?;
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
        let use_reg = opt.weight_decay > 0. || opt.l2_init > 0.;
        if opt.l2_init > 0. {
            ensure(
                self.init_params.is_some(),
                "l2_init regularization requires Model::capture_init() before updating",
            )?;
        }
        let decay_mask = if use_reg && !opt.decay_norm_bias {
            Some(self.decay_mask())
        } else {
            None
        };
        let init_ref = self.init_params.as_deref();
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
            let mut step = lr * (next.m[i] / d1) / ((next.v[i] / d2).sqrt() + 1e-8);
            if use_reg && decay_mask.as_ref().is_none_or(|m| m[i]) {
                let p = f64::from(self.params[i]);
                if opt.weight_decay > 0. {
                    step += lr * opt.weight_decay * p;
                }
                if opt.l2_init > 0.
                    && let Some(p0) = init_ref
                {
                    step += lr * opt.l2_init * (p - f64::from(p0[i]));
                }
            }
            next.params[i] -= step as f32;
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
