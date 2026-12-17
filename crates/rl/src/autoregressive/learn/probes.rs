//! Reusable network-property, churn, and fixed-dataset trainability probes.
//!
//! All trainability probes operate on disposable clones of `Model` with fresh
//! optimizer state and never mutate or feed back into the caller's policy.
use super::*;
use nalgebra::DMatrix;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockNorm {
    pub name: String,
    pub len: usize,
    pub l2: f64,
    pub rms: f64,
    pub max_abs: f64,
    pub dist_from_init: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActivationStats {
    pub name: String,
    pub samples: usize,
    pub dim: usize,
    pub mean: f64,
    pub std: f64,
    pub near_zero_frac: f64,
    pub low_var_neuron_frac: f64,
    pub erank_raw: f64,
    pub erank_centered: f64,
    pub top1_energy: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HeadLogitStats {
    pub head: u16,
    pub n: usize,
    pub mean_max_logit: f64,
    pub mean_logit_std: f64,
    pub mean_entropy: f64,
    pub mean_rel_entropy: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NetworkStats {
    pub total_params: usize,
    pub total_l2: f64,
    pub total_dist_from_init: Option<f64>,
    pub blocks: Vec<BlockNorm>,
    pub activations: Vec<ActivationStats>,
    pub head_logits: Vec<HeadLogitStats>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActorProbeItem {
    /// A valid trace whose prefix up to `depth` gives the observation and legal support.
    pub trace: Trace,
    /// Depth inside `trace.choices` where the target distribution `target` applies.
    pub depth: usize,
    /// Target categorical distribution over `trace.choices[depth].candidates`.
    pub target: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProbeSubset {
    All,
    ActorOnly,
    SharedOnly,
    CriticOnly,
    KeysOnly,
    QueryOnly,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeResult {
    pub steps: usize,
    pub items: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub normalized_reduction: f64,
    pub steps_to_50pct: Option<usize>,
    pub steps_to_90pct: Option<usize>,
    pub displacement: f64,
    pub mean_kl_from_start: Option<f64>,
    pub loss_curve: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ChurnStats {
    pub decisions: usize,
    pub mean_kl: f64,
    pub mean_tv: f64,
    pub max_logit_shift: f64,
    pub mean_logit_rms: f64,
    pub value_rms: f64,
}

fn svd_erank(data: &[f64], rows: usize, cols: usize, center: bool) -> (f64, f64) {
    if rows == 0 || cols == 0 {
        return (0., 0.);
    }
    let mut buf = data.to_vec();
    if center && rows > 1 {
        for c in 0..cols {
            let mut m = 0.;
            for r in 0..rows {
                m += buf[r * cols + c];
            }
            m /= rows as f64;
            for r in 0..rows {
                buf[r * cols + c] -= m;
            }
        }
    }
    let mat = DMatrix::from_row_slice(rows, cols, &buf);
    let svd = mat.svd(false, false);
    let s = svd.singular_values;
    let sum: f64 = s.iter().filter(|&&x| x > 1e-12).sum();
    if sum <= 0. || !sum.is_finite() {
        return (0., 0.);
    }
    let mut h = 0.;
    let mut sq_sum = 0.;
    let mut top = 0.0_f64;
    for &x in s.iter() {
        if x > 1e-12 {
            let p = x / sum;
            h -= p * p.ln();
            sq_sum += x * x;
            top = top.max(x * x);
        }
    }
    (h.exp(), if sq_sum > 0. { top / sq_sum } else { 0. })
}

fn summarize_matrix(name: &str, data: &[f64], rows: usize, cols: usize) -> ActivationStats {
    if rows == 0 || cols == 0 {
        return ActivationStats {
            name: name.into(),
            ..Default::default()
        };
    }
    let n = (rows * cols) as f64;
    let mean = data.iter().sum::<f64>() / n;
    let var = data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    let near_zero = data.iter().filter(|&&x| x.abs() < 1e-2).count() as f64 / n;
    let mut low_var = 0usize;
    for c in 0..cols {
        let mut cm = 0.;
        for r in 0..rows {
            cm += data[r * cols + c];
        }
        cm /= rows as f64;
        let mut cv = 0.;
        for r in 0..rows {
            let d = data[r * cols + c] - cm;
            cv += d * d;
        }
        if (cv / rows as f64).sqrt() < 1e-2 {
            low_var += 1;
        }
    }
    let (erank_raw, top1_energy) = svd_erank(data, rows, cols, false);
    let (erank_centered, _) = svd_erank(data, rows, cols, true);
    ActivationStats {
        name: name.into(),
        samples: rows,
        dim: cols,
        mean,
        std: var.sqrt(),
        near_zero_frac: near_zero,
        low_var_neuron_frac: low_var as f64 / cols as f64,
        erank_raw,
        erank_centered,
        top1_energy,
    }
}

fn mask_gradient(model: &Model, subset: ProbeSubset, g: &mut [f64]) {
    let c = model.counts();
    let (r1, r2): (std::ops::Range<usize>, Option<std::ops::Range<usize>>) = match subset {
        ProbeSubset::All => return,
        ProbeSubset::SharedOnly => (0..c.shared, None),
        ProbeSubset::CriticOnly => (c.shared..c.shared + c.critic, None),
        ProbeSubset::ActorOnly => {
            let l = model.layout().expect("validated model");
            (
                l.keys.start..l.duplicate,
                model.separate.then_some(l.duplicate..g.len()),
            )
        }
        ProbeSubset::KeysOnly => {
            let l = model.layout().expect("validated model");
            (l.keys.start..l.query.start, None)
        }
        ProbeSubset::QueryOnly => {
            let l = model.layout().expect("validated model");
            (l.query.start..l.recurrence.start, None)
        }
    };
    for (i, x) in g.iter_mut().enumerate() {
        if !r1.contains(&i) && !r2.as_ref().is_some_and(|r| r.contains(&i)) {
            *x = 0.;
        }
    }
}

fn kl_div(q: &[f64], p: &[f64]) -> f64 {
    q.iter()
        .zip(p)
        .filter(|(qi, _)| **qi > 1e-15)
        .map(|(&qi, &pi)| qi * (qi / pi.max(1e-15)).ln())
        .sum()
}

fn threshold_step(curve: &[f64], frac: f64) -> Option<usize> {
    let l0 = *curve.first()?;
    if l0 <= 1e-12 {
        return Some(0);
    }
    let goal = l0 * (1. - frac);
    curve.iter().position(|&v| v <= goal)
}

impl Model {
    /// Inspect parameter norms, distance from `init_params`, hidden representation
    /// effective rank / saturation, and per-head logit distributions on `states` / `traces`.
    pub fn inspect_network(&self, states: &[State], traces: &[Trace]) -> Result<NetworkStats> {
        self.validate()?;
        let init = self.init_params.as_deref();
        let mut blocks = Vec::new();
        for (name, range) in self.named_blocks() {
            if range.is_empty() {
                continue;
            }
            let slice = &self.params[range.clone()];
            let sq: f64 = slice.iter().map(|&x| f64::from(x).powi(2)).sum();
            let l2 = sq.sqrt();
            let rms = (sq / slice.len() as f64).sqrt();
            let max_abs = slice.iter().map(|&x| f64::from(x).abs()).fold(0., f64::max);
            let dist = init.map(|p0| {
                slice
                    .iter()
                    .zip(&p0[range])
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum::<f64>()
                    .sqrt()
            });
            blocks.push(BlockNorm {
                name,
                len: slice.len(),
                l2,
                rms,
                max_abs,
                dist_from_init: dist,
            });
        }
        let total_l2 = self
            .params
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let total_dist = init.map(|p0| {
            self.params
                .iter()
                .zip(p0)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                .sqrt()
        });

        let mut activations = Vec::new();
        if !states.is_empty() {
            let l = self.layout()?;
            let w = vec_on(&self.params, &infer_device());
            let refs: Vec<&State> = states.iter().collect();
            let b = refs.len();
            let mut ctx_data = Vec::with_capacity(b * self.network.head);
            let mut ent_data = Vec::new();
            let mut ent_rows = 0usize;
            for chunk in refs.chunks(64) {
                let enc = self.encode(chunk, &l, &w, false)?;
                let g = to_vec(enc.global.reshape([chunk.len() * self.network.head]))?;
                ctx_data.extend(g.into_iter().map(f64::from));
                // Sample non-padding entity representations (capped at 512 rows for fast SVD).
                if ent_rows < 512 {
                    let e_all = to_vec(enc.entities.clone())?;
                    let width = self.network.width;
                    for lane_slots in &enc.slots {
                        for &(_, row) in lane_slots {
                            if ent_rows >= 512 {
                                break;
                            }
                            let r = row as usize;
                            ent_data.extend(
                                e_all[r * width..(r + 1) * width]
                                    .iter()
                                    .map(|&x| f64::from(x)),
                            );
                            ent_rows += 1;
                        }
                    }
                }
            }
            activations.push(summarize_matrix("context", &ctx_data, b, self.network.head));
            if ent_rows > 0 {
                activations.push(summarize_matrix(
                    "entities",
                    &ent_data,
                    ent_rows,
                    self.network.width,
                ));
            }
            if let Some(rel) = &l.relational {
                let ch = self.network.critic_width.unwrap_or(self.network.head);
                let mut vh_data = Vec::with_capacity(b * ch);
                for chunk in refs.chunks(64) {
                    let enc = self.encode_once(chunk, &l, &w, false)?;
                    let vh = self.critic_hidden_from_ctx(&enc.global, rel, &w);
                    vh_data.extend(
                        to_vec(vh.reshape([chunk.len() * ch]))?
                            .into_iter()
                            .map(f64::from),
                    );
                }
                activations.push(summarize_matrix("critic_hidden", &vh_data, b, ch));
            }
        }

        let mut head_acc: BTreeMap<u16, HeadLogitStats> = BTreeMap::new();
        for chunk in traces.chunks(64) {
            let refs: Vec<&Trace> = chunk.iter().collect();
            let fwd = self.replay_with_scores(
                &refs,
                &vec_on(&self.params, &infer_device()),
                true,
                false,
                false,
            )?;
            for (i, orig) in chunk.iter().enumerate() {
                for (d, (choice, lg)) in orig.choices.iter().zip(&fwd.logits[i]).enumerate() {
                    if choice.candidates.len() <= 1 {
                        continue;
                    }
                    let head = choice.candidates[0].token.head;
                    let n = lg.len() as f64;
                    let mean = lg.iter().sum::<f64>() / n;
                    let std = (lg.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
                    let max_l = lg.iter().copied().fold(f64::NEG_INFINITY, f64::max) - mean;
                    let p = &fwd.traces[i].choices[d].probabilities;
                    let h = -p.iter().map(|&x| x * x.ln()).sum::<f64>();
                    let e = head_acc.entry(head).or_insert_with(|| HeadLogitStats {
                        head,
                        ..Default::default()
                    });
                    e.n += 1;
                    e.mean_max_logit += max_l;
                    e.mean_logit_std += std;
                    e.mean_entropy += h;
                    e.mean_rel_entropy += h / n.ln();
                }
            }
        }
        let head_logits = head_acc
            .into_values()
            .map(|mut h| {
                let n = h.n as f64;
                h.mean_max_logit /= n;
                h.mean_logit_std /= n;
                h.mean_entropy /= n;
                h.mean_rel_entropy /= n;
                h
            })
            .collect();

        Ok(NetworkStats {
            total_params: self.params.len(),
            total_l2,
            total_dist_from_init: total_dist,
            blocks,
            activations,
            head_logits,
        })
    }

    /// Measure out-of-batch prediction churn (Tang et al., 2025) between `self`
    /// and `other` on a fixed slice of recorded traces.
    pub fn measure_churn(&self, traces: &[Trace], other: &Model) -> Result<ChurnStats> {
        self.validate()?;
        other.validate()?;
        if traces.is_empty() {
            return Ok(ChurnStats::default());
        }
        let w0 = vec_on(&self.params, &infer_device());
        let w1 = vec_on(&other.params, &infer_device());
        let mut kl = 0.;
        let mut tv = 0.;
        let mut max_ls = 0.0_f64;
        let mut ls_sq = 0.;
        let mut ls_n = 0usize;
        let mut v_sq = 0.;
        let mut head_n = 0usize;
        for chunk in traces.chunks(64) {
            let refs: Vec<&Trace> = chunk.iter().collect();
            let f0 = self.replay_with_scores(&refs, &w0, true, false, false)?;
            let f1 = other.replay_with_scores(&refs, &w1, true, false, false)?;
            for i in 0..chunk.len() {
                v_sq += (f1.traces[i].value - f0.traces[i].value).powi(2);
                for (d, (c0, c1)) in f0.traces[i]
                    .choices
                    .iter()
                    .zip(&f1.traces[i].choices)
                    .enumerate()
                {
                    if c0.probabilities.len() <= 1 {
                        continue;
                    }
                    head_n += 1;
                    kl += kl_div(&c0.probabilities, &c1.probabilities);
                    tv += c0
                        .probabilities
                        .iter()
                        .zip(&c1.probabilities)
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>()
                        * 0.5;
                    let l0 = &f0.logits[i][d];
                    let l1 = &f1.logits[i][d];
                    let m0 = l0.iter().sum::<f64>() / l0.len() as f64;
                    let m1 = l1.iter().sum::<f64>() / l1.len() as f64;
                    for (&a, &b) in l0.iter().zip(l1) {
                        let diff = (b - m1) - (a - m0);
                        max_ls = max_ls.max(diff.abs());
                        ls_sq += diff * diff;
                        ls_n += 1;
                    }
                }
            }
        }
        let n = traces.len() as f64;
        Ok(ChurnStats {
            decisions: traces.len(),
            mean_kl: if head_n > 0 { kl / head_n as f64 } else { 0. },
            mean_tv: if head_n > 0 { tv / head_n as f64 } else { 0. },
            max_logit_shift: max_ls,
            mean_logit_rms: if ls_n > 0 {
                (ls_sq / ls_n as f64).sqrt()
            } else {
                0.
            },
            value_rms: (v_sq / n).sqrt(),
        })
    }

    /// Fixed-dataset actor trainability probe on a **disposable clone** with
    /// fresh Adam state: minimizes `E[KL(q || pi_theta)]` at each item's `depth`.
    pub fn run_actor_probe(
        &self,
        items: &[ActorProbeItem],
        lr: f64,
        max_grad: f64,
        steps: usize,
        subset: ProbeSubset,
    ) -> Result<ProbeResult> {
        self.validate()?;
        ensure(!items.is_empty(), "actor probe requires at least one item")?;
        for it in items {
            ensure(
                it.depth < it.trace.choices.len()
                    && it.target.len() == it.trace.choices[it.depth].candidates.len()
                    && it.target.iter().all(|&x| x.is_finite() && x >= 0.)
                    && (it.target.iter().sum::<f64>() - 1.).abs() < 1e-6,
                "invalid actor probe item",
            )?;
        }
        let mut clone = self.clone();
        clone.reset_optimizer();
        let opt = Optim {
            lr,
            max_grad,
            entropy: 0.,
            critic: 0.,
            clip: None,
            normalize: false,
            ..Default::default()
        };
        let trace_refs: Vec<&Trace> = items.iter().map(|it| &it.trace).collect();
        let start_probs: Vec<Vec<f64>> = {
            let fwd = clone.replay(
                &trace_refs,
                &vec_on(&clone.params, &infer_device()),
                false,
                false,
            )?;
            items
                .iter()
                .enumerate()
                .map(|(i, it)| fwd.traces[i].choices[it.depth].probabilities.clone())
                .collect()
        };
        let mut curve = Vec::with_capacity(steps + 1);
        let (priors, gain) = clone.prior_heads();
        let priors = priors.to_vec();
        let layout = clone.layout()?;
        for step in 0..=steps {
            let w = vector(&clone.params).require_grad();
            let fwd = clone.replay(&trace_refs, &w, true, false)?;
            let mut loss = 0.;
            let mut stage_grads: Vec<Vec<f32>> = fwd
                .stages
                .iter()
                .map(|st| vec![0.0_f32; st.dims()[0]])
                .collect();
            // Compute per-stage row offsets per item.
            let mut extra_grads = vec![0.0_f64; clone.params.len()];
            let mut offsets = vec![0usize; fwd.stages.len()];
            let inv_n = 1. / items.len() as f64;
            for (i, it) in items.iter().enumerate() {
                for (d, ch) in it.trace.choices.iter().enumerate() {
                    let m = ch.candidates.len();
                    let off = offsets[d];
                    offsets[d] += m;
                    if d == it.depth {
                        let p = &fwd.traces[i].choices[d].probabilities;
                        loss += kl_div(&it.target, p) * inv_n;
                        let head = ch.candidates[0].token.head;
                        let off_start = priors
                            .binary_search(&head)
                            .ok()
                            .map(|r| layout.offsets.start + r * layout.offsets.cols);
                        for j in 0..m {
                            let ds = (p[j] - it.target[j]) * inv_n;
                            stage_grads[d][off + j] = ds as f32;
                            if let Some(st) = off_start {
                                for (dst, &x) in
                                    extra_grads[st..].iter_mut().zip(&ch.candidates[j].features)
                                {
                                    *dst += ds * f64::from(gain) * f64::from(x);
                                }
                            }
                        }
                    }
                }
            }
            curve.push(loss);
            if step == steps {
                break;
            }
            let mut vjp = fwd.values.sum() * 0.0_f32;
            for (st, g) in fwd.stages.into_iter().zip(stage_grads) {
                vjp = vjp + (st * vector(&g)).sum();
            }
            let bw = vjp.backward();
            let dw = w
                .grad(&bw)
                .ok_or_else(|| Error::Numerical("missing probe gradient".into()))?;
            let mut g: Vec<f64> = to_vec(dw)?
                .into_iter()
                .zip(extra_grads)
                .map(|(a, b)| f64::from(a) + b)
                .collect();
            mask_gradient(&clone, subset, &mut g);
            clone.apply_gradient(&g, opt, Groups::default())?;
        }
        let end_fwd = clone.replay(
            &trace_refs,
            &vec_on(&clone.params, &infer_device()),
            true,
            false,
        )?;
        let mean_kl = items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                kl_div(
                    &start_probs[i],
                    &end_fwd.traces[i].choices[it.depth].probabilities,
                )
            })
            .sum::<f64>()
            / items.len() as f64;
        let disp = clone
            .params
            .iter()
            .zip(&self.params)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
        let l0 = curve[0];
        let lf = *curve.last().unwrap();
        Ok(ProbeResult {
            steps,
            items: items.len(),
            initial_loss: l0,
            final_loss: lf,
            normalized_reduction: if l0 > 1e-12 { (l0 - lf) / l0 } else { 0. },
            steps_to_50pct: threshold_step(&curve, 0.5),
            steps_to_90pct: threshold_step(&curve, 0.9),
            displacement: disp,
            mean_kl_from_start: Some(mean_kl),
            loss_curve: curve,
        })
    }

    /// Fixed-dataset critic trainability probe on a **disposable clone** with
    /// fresh Adam state: minimizes `0.5 * mean((V(s) - y)^2)` (head 0).
    pub fn run_critic_probe(
        &self,
        items: &[(State, f64)],
        lr: f64,
        max_grad: f64,
        steps: usize,
        subset: ProbeSubset,
    ) -> Result<ProbeResult> {
        self.validate()?;
        ensure(!items.is_empty(), "critic probe requires at least one item")?;
        let mut clone = self.clone();
        clone.reset_optimizer();
        let opt = Optim {
            lr,
            max_grad,
            entropy: 0.,
            critic: 1.,
            clip: None,
            normalize: false,
            ..Default::default()
        };
        let layout = clone.layout()?;
        let refs: Vec<&State> = items.iter().map(|(s, _)| s).collect();
        let inv_n = 1. / items.len() as f64;
        let mut curve = Vec::with_capacity(steps + 1);
        for step in 0..=steps {
            let w = vector(&clone.params).require_grad();
            let vals_t = clone.encode_once(&refs, &layout, &w, step > 0)?.value;
            let vals = to_vec(vals_t.clone())?;
            let mut mse = 0.;
            let mut dv = Vec::with_capacity(items.len());
            let sigma = clone.popart.as_ref().map_or(1., |p| p.sigma[0]);
            for (&vh, &(_, y)) in vals.iter().zip(items) {
                let pred = clone.unnorm_value(0, f64::from(vh));
                let err = pred - y;
                mse += 0.5 * err * err * inv_n;
                dv.push((err * sigma * inv_n) as f32);
            }
            curve.push(mse);
            if step == steps {
                break;
            }
            let bw = (vals_t * vector(&dv)).sum().backward();
            let dw = w
                .grad(&bw)
                .ok_or_else(|| Error::Numerical("missing critic probe gradient".into()))?;
            let mut g: Vec<f64> = to_vec(dw)?.into_iter().map(f64::from).collect();
            mask_gradient(&clone, subset, &mut g);
            clone.apply_gradient(&g, opt, Groups::default())?;
        }
        let disp = clone
            .params
            .iter()
            .zip(&self.params)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
        let l0 = curve[0];
        let lf = *curve.last().unwrap();
        Ok(ProbeResult {
            steps,
            items: items.len(),
            initial_loss: l0,
            final_loss: lf,
            normalized_reduction: if l0 > 1e-12 { (l0 - lf) / l0 } else { 0. },
            steps_to_50pct: threshold_step(&curve, 0.5),
            steps_to_90pct: threshold_step(&curve, 0.9),
            displacement: disp,
            mean_kl_from_start: None,
            loss_curve: curve,
        })
    }
}
