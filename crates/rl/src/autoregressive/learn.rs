use super::*;
mod beam;
mod evidence;
mod fast_rel;
mod multitask;
mod popart;
mod probes;
mod relational;
pub use evidence::*;
pub use multitask::*;
pub use popart::*;
pub use probes::*;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Encoder {
    #[default]
    Pooled,
    Attention,
    Relational,
    Latent,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Pooling {
    #[default]
    Mean,
    SqrtCount,
}
fn default_attn_heads() -> usize {
    4
}
fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}
fn is_zero_f64(v: &f64) -> bool {
    *v == 0.
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reduction {
    /// Sum over all decisions, divide by episode count (Frontier 0.16/0.17 default).
    #[default]
    Episode,
    /// Sum over all decisions, divide by total decision count.
    Decision,
    /// Average decisions within each episode first, then average across episodes.
    MeanEpisodeDecision,
}
fn is_default_reduction(r: &Reduction) -> bool {
    *r == Reduction::Episode
}
/// Optional per-head entropy-coefficient overrides (replaces `Optim::entropy`
/// for any head key present).
pub type HeadEntropy = std::collections::BTreeMap<u16, f64>;
/// Optional per-head behavior-policy exploration controls (epsilon-uniform
/// mixture over legal choices and/or temperature scaling). Recorded traces store
/// the exact behavior probabilities and joint log-likelihoods.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExploreMix {
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub epsilon: std::collections::BTreeMap<u16, f64>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub temperature: std::collections::BTreeMap<u16, f64>,
}
impl ExploreMix {
    pub fn is_identity(&self) -> bool {
        self.epsilon.values().all(|&e| e == 0.) && self.temperature.values().all(|&t| t == 1.)
    }
    pub fn validate(&self) -> Result<()> {
        ensure(
            self.epsilon
                .values()
                .all(|&e| e.is_finite() && (0.0..=1.0).contains(&e))
                && self.temperature.values().all(|&t| t.is_finite() && t > 0.),
            "invalid exploration mixture parameters",
        )
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct GradMask {
    pub actor_ppo: bool,
    pub entropy: bool,
    pub critic: bool,
}
impl GradMask {
    pub const ALL: Self = Self {
        actor_ppo: true,
        entropy: true,
        critic: true,
    };
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Network {
    pub encoder: Encoder,
    pub width: usize,
    pub depth: usize,
    pub pooling: Pooling,
    pub attention: usize,
    #[serde(default = "default_attn_heads")]
    pub attn_heads: usize,
    pub head: usize,
    /// Optional independent critic hidden width in `Encoder::Relational` / `Latent`
    /// (defaults to `head` when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critic_width: Option<usize>,
    /// Optional critic MLP depth in `Encoder::Relational` / `Latent` (1 = single
    /// hidden layer; >= 2 appends Pre-LN SiLU residual layers). Defaults to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critic_depth: Option<usize>,
    /// Use masked per-kind mean pooling in `Encoder::Relational` / `Latent`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pool_by_kind: bool,
    /// Optional `[x, y]` entity feature columns for pairwise spatial attention
    /// bias and previously-selected-entity candidate scoring bias.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_cols: Option<[usize; 2]>,
    /// Optional bitmask of passive entity kind indices (`(mask >> kind) & 1 == 1`).
    /// In `Encoder::Relational`, active entities self-attend while passive entities
    /// only cross-attend to active entities, preventing slot/plot dilution.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub passive_kind_mask: u64,
}
impl Default for Network {
    fn default() -> Self {
        Self {
            encoder: Encoder::Pooled,
            width: 12,
            depth: 1,
            pooling: Pooling::Mean,
            attention: 8,
            attn_heads: 4,
            head: 12,
            critic_width: None,
            critic_depth: None,
            pool_by_kind: false,
            spatial_cols: None,
            passive_kind_mask: 0,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Optim {
    pub lr: f64,
    pub clip: Option<f64>,
    pub entropy: f64,
    pub critic: f64,
    pub max_grad: f64,
    pub normalize: bool,
    /// AdamW-style decoupled weight decay (`p -= lr * weight_decay * p`).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub weight_decay: f64,
    /// Regenerative decoupled regularization toward `init_params`
    /// (`p -= lr * l2_init * (p - p0)`).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub l2_init: f64,
    /// Also apply `weight_decay` / `l2_init` to biases and LayerNorm parameters.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub decay_norm_bias: bool,
    /// Centered quadratic penalty on non-singleton pre-softmax logits (`0.5 * c * sum((s - mean)^2)`).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub logit_l2: f64,
    /// Reduction convention across decisions and episodes in frozen updates.
    #[serde(default, skip_serializing_if = "is_default_reduction")]
    pub reduction: Reduction,
}
impl Default for Optim {
    fn default() -> Self {
        Self {
            lr: 0.003,
            clip: Some(0.2),
            entropy: 0.,
            critic: 0.5,
            max_grad: 1.,
            normalize: false,
            weight_decay: 0.,
            l2_init: 0.,
            decay_norm_bias: false,
            logit_l2: 0.,
            reduction: Reduction::Episode,
        }
    }
}

/// Optional per-update annealing schedules for `Optim` hyperparameters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OptimSchedule {
    pub lr: Option<crate::train::schedule::ScalarSchedule>,
    pub entropy: Option<crate::train::schedule::ScalarSchedule>,
    pub clip: Option<crate::train::schedule::ScalarSchedule>,
}
impl OptimSchedule {
    pub fn validate(&self, base: Optim) -> Result<()> {
        base.validate()?;
        for s in [&self.lr, &self.entropy, &self.clip].into_iter().flatten() {
            s.validate()?;
        }
        let mut check = vec![0u64];
        for s in [&self.lr, &self.entropy, &self.clip].into_iter().flatten() {
            match *s {
                crate::train::schedule::ScalarSchedule::Constant(_) => {}
                crate::train::schedule::ScalarSchedule::Linear { steps, .. } => check.push(steps),
                crate::train::schedule::ScalarSchedule::Cosine { warmup, steps, .. } => {
                    if warmup > 0 {
                        check.push(warmup - 1);
                        check.push(warmup);
                    }
                    check.push(steps);
                }
                crate::train::schedule::ScalarSchedule::Step { every, .. } => check.push(every),
            }
        }
        for step in check {
            self.at(base, step)?;
        }
        Ok(())
    }
    pub fn at(&self, mut base: Optim, step: u64) -> Result<Optim> {
        if let Some(s) = &self.lr {
            base.lr = s.value_at(step)?;
        }
        if let Some(s) = &self.entropy {
            base.entropy = s.value_at(step)?;
        }
        if let Some(s) = &self.clip {
            base.clip = Some(s.value_at(step)?);
        }
        base.validate()?;
        Ok(base)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Counts {
    pub actor: usize,
    pub critic: usize,
    pub shared: usize,
    pub total: usize,
}
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct HeadStats {
    pub head: u16,
    pub n: usize,
    pub correct: usize,
    pub nll: f64,
    pub entropy: f64,
    pub relative_entropy: f64,
    pub kl: f64,
    /// Mean probability of the executed token on non-singleton visits.
    pub selected_prob: f64,
    /// Norm of the loss gradient on all real score rows for this head.
    pub score_grad: f64,
    /// Norm of the gradient on this head's optional residual parameters.
    pub prior_grad: f64,
}
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    pub loss: f64,
    pub nll: f64,
    pub value_error: f64,
    pub approx_kl: f64,
    pub ratio_min: f64,
    pub ratio_max: f64,
    pub clipped: f64,
    /// Fraction for which PPO suppresses the likelihood derivative.
    pub suppressed: f64,
    pub grad_norm: f64,
    pub actor_grad: f64,
    pub critic_grad: f64,
    pub shared_grad: f64,
    pub shared_actor_grad: f64,
    pub shared_critic_grad: f64,
    pub advantage_mean: f64,
    pub advantage_std: f64,
    pub explained_variance: Option<f64>,
    pub heads: Vec<HeadStats>,
}

use crate::{
    core::checkpoint::{Checkpoint, LearnerRecord},
    nn::{matrix_on_device, to_vec, vector},
};
use burn::tensor::{Device, Int, Tensor, TensorData, activation::softmax};
use std::{
    borrow::Cow,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};
const ALGORITHM: &str = "autoregressive-actor-critic/v1";
const BLOCK: usize = 32;

/// Number of worker threads for internal parallel gradient chunking.
/// Honors `RUST_RL_THREADS` (clamped to `1..=available_parallelism()`) when set.
pub fn worker_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
        std::env::var("RUST_RL_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map_or(avail, |n| n.min(avail))
    })
}

/// The RNG word is caller owned. One stream per lane makes batching independent
/// of the other lanes' branch lengths. Singleton arguments consume no draw.
fn random(word: &mut u64) -> f64 {
    *word = word.wrapping_add(0x9e3779b97f4a7c15);
    let mut v = *word;
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((v ^ (v >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    version: u32,
    pub schema: Schema,
    pub network: Network,
    params: Vec<f32>,
    m: Vec<f64>,
    v: Vec<f64>,
    updates: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    priors: Option<PriorHeads>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    direct: Option<PriorHeads>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    context: Option<PriorHeads>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    separate: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    init_params: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    popart: Option<PopArt>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PriorHeads {
    heads: Vec<u16>,
    gain: f32,
}

#[derive(Clone, Copy)]
struct Mat {
    start: usize,
    rows: usize,
    cols: usize,
}
impl Mat {
    fn get(self, w: &Tensor<1>) -> Tensor<2> {
        w.clone()
            .narrow(0, self.start, self.rows * self.cols)
            .reshape([self.rows, self.cols])
    }
}
struct Layout {
    inputs: Mat,
    global: Mat,
    residual: Vec<Mat>,
    attention: Option<[Mat; 3]>,
    relational: Option<relational::RelationalLayout>,
    fusion: Mat,
    encoder_end: usize,
    critic: Mat,
    keys: Mat,
    query: Mat,
    recurrence: Mat,
    residual_heads: Mat,
    offsets: Mat,
    counts: Counts,
    direct: Mat,
    context: Mat,
    duplicate: usize,
}
impl Layout {
    fn new(
        s: &Schema,
        n: Network,
        priors: Option<&PriorHeads>,
        popart_tasks: usize,
    ) -> Result<Self> {
        s.validate()?;
        ensure(
            (1..=256).contains(&popart_tasks),
            "invalid PopArt task count",
        )?;
        let prior_rows = if let Some(p) = priors {
            ensure(
                !p.heads.is_empty()
                    && p.heads.len() <= s.heads
                    && p.heads.windows(2).all(|pair| pair[0] < pair[1])
                    && p.heads.iter().all(|&x| usize::from(x) < s.heads)
                    && p.gain.is_finite()
                    && p.gain > 0.,
                "expected distinct prior heads and a positive finite gain",
            )?;
            p.heads.len()
        } else {
            0
        };
        let cw = n.critic_width.unwrap_or(n.head);
        let cd = n.critic_depth.unwrap_or(1);
        ensure(
            [n.width, n.head, n.attention, cw]
                .iter()
                .all(|d| (1..=1024).contains(d))
                && n.depth <= 64
                && (1..=8).contains(&cd),
            "invalid network dimensions",
        )?;
        let mut end = 0;
        let mut add = |rows, cols| {
            let start = end;
            end += rows * cols;
            Mat { start, rows, cols }
        };
        let w = n.width;
        let h = n.head;
        let (
            inputs,
            global,
            residual,
            attention,
            relational,
            fusion,
            encoder_end,
            critic,
            keys,
            query,
            recurrence,
        ) = if matches!(n.encoder, Encoder::Relational | Encoder::Latent) {
            if n.encoder == Encoder::Relational {
                ensure(
                    (1..=64).contains(&n.attn_heads) && n.attention.is_multiple_of(n.attn_heads),
                    "relational encoder requires attention dimension divisible by attn_heads",
                )?;
            } else {
                ensure(
                    (1..=64).contains(&n.attn_heads),
                    "latent encoder requires 1..=64 latent slots (attn_heads)",
                )?;
            }
            if let Some([cx, cy]) = n.spatial_cols {
                ensure(
                    cx < s.entity && cy < s.entity && cx != cy,
                    "spatial_cols must be distinct valid entity columns",
                )?;
            }
            let inputs = add(s.entity + s.kinds + 1, w);
            let global = add(s.global + 1, w);
            let ln_e = add(2, w);
            let ln_g = add(2, w);
            let film = add(w + 1, 2 * w);
            let (blocks, latent_blocks) = if n.encoder == Encoder::Relational {
                let blocks = (0..n.depth)
                    .map(|_| relational::Block {
                        ln1: add(2, w),
                        wq: add(w, n.attention),
                        wk: add(w, n.attention),
                        wv: add(w, n.attention),
                        wo: add(n.attention + 1, w),
                        ln2: add(2, w),
                        ff1: add(w + 1, 2 * w),
                        ff2: add(2 * w + 1, w),
                        spatial_bias: n.spatial_cols.map(|_| add(4, n.attn_heads)),
                    })
                    .collect();
                (blocks, vec![])
            } else {
                let k_slots = n.attn_heads;
                let d_slot = n.attention;
                let latent_blocks = (0..n.depth)
                    .map(|_| relational::LatentBlock {
                        ln_e: add(2, w),
                        ln_g: add(2, w),
                        wq: add(w + 1, k_slots * d_slot),
                        wk: add(w, d_slot),
                        wv: add(w, d_slot),
                        wg_out: add(k_slots * d_slot + 1, w),
                        wrq: add(w, d_slot),
                        wrk: add(d_slot, d_slot),
                        we_out: add(d_slot + 1, w),
                        film: add(w + 1, 2 * w),
                        ln_ff: add(2, w),
                        ff1: add(w + 1, 2 * w),
                        ff2: add(2 * w + 1, w),
                    })
                    .collect();
                (vec![], latent_blocks)
            };
            let ln_out = add(2, w);
            let fusion_in = if n.pool_by_kind {
                2 * w + s.kinds * w + s.kinds + 1
            } else {
                3 * w + s.kinds + 1
            };
            let fusion = add(fusion_in, h);
            let ln_ctx = add(2, h);
            let critic_hidden = add(h + 1, cw);
            let critic_extra: Vec<(Mat, Mat)> =
                (1..cd).map(|_| (add(2, cw), add(cw + 1, cw))).collect();
            let encoder_end = critic_hidden.start;
            let critic = add(cw + 1, popart_tasks);
            let keys = add(s.candidate + w + s.heads + 1, h);
            let ln_k = add(2, h);
            let query = add(s.heads, h);
            let ln_q = add(2, h);
            let recurrence = add(2 * h + 1, h);
            let ln_rec = add(2, h);
            let spatial_pair = n.spatial_cols.map(|_| add(4, s.heads));
            let rel = relational::RelationalLayout {
                ln_e,
                ln_g,
                film,
                blocks,
                latent_blocks,
                ln_out,
                ln_ctx,
                critic_hidden,
                critic_extra,
                ln_k,
                ln_q,
                ln_rec,
                spatial_pair,
            };
            (
                inputs,
                global,
                vec![],
                None,
                Some(rel),
                fusion,
                encoder_end,
                critic,
                keys,
                query,
                recurrence,
            )
        } else {
            let inputs = add(s.entity + s.kinds, w);
            let global = add(s.global + 1, w);
            let residual = (0..n.depth).map(|_| add(w, w)).collect();
            let attention = (n.encoder == Encoder::Attention)
                .then(|| [add(w, n.attention), add(w, n.attention), add(w, w)]);
            let fusion = add((s.kinds + 1) * (w + 1), h);
            let critic = add(h + 1, popart_tasks);
            let encoder_end = critic.start;
            let keys = add(s.candidate + w + s.heads, h);
            let query = add(s.heads, h);
            let recurrence = add(h, h);
            (
                inputs,
                global,
                residual,
                attention,
                None,
                fusion,
                encoder_end,
                critic,
                keys,
                query,
                recurrence,
            )
        };
        // Suffix only. Opting in cannot consume the common initialization stream.
        let residual_heads = add(prior_rows, h);
        let offsets = add(prior_rows, s.candidate);
        ensure(end <= 16_000_000, "parameter count exceeds limit")?;
        let counts = Counts {
            shared: encoder_end,
            critic: keys.start - encoder_end,
            actor: end - keys.start,
            total: end,
        };
        Ok(Self {
            inputs,
            global,
            residual,
            attention,
            relational,
            fusion,
            encoder_end,
            critic,
            keys,
            query,
            recurrence,
            residual_heads,
            offsets,
            counts,
            direct: Mat {
                start: end,
                rows: 0,
                cols: h,
            },
            context: Mat {
                start: end,
                rows: 0,
                cols: h,
            },
            duplicate: end,
        })
    }
    fn initialize(&self, mut seed: u64) -> Vec<f32> {
        let mut params = vec![0.; self.counts.total];
        if let Some(rel) = &self.relational {
            let depth = rel.blocks.len().max(rel.latent_blocks.len()).max(1);
            let res_scale = 1. / (2. * depth as f64).sqrt();
            relational::init_linear(&mut params, self.inputs, &mut seed, 1.);
            relational::init_linear(&mut params, self.global, &mut seed, 1.);
            relational::init_ln(&mut params, rel.ln_e);
            relational::init_ln(&mut params, rel.ln_g);
            relational::init_linear(&mut params, rel.film, &mut seed, 1.);
            let init_mat = |params: &mut [f32], m: Mat, seed: &mut u64| {
                let bound = (6. / (m.rows + m.cols) as f64).sqrt();
                for x in &mut params[m.start..m.start + m.rows * m.cols] {
                    *x = ((random(seed) * 2. - 1.) * bound) as f32;
                }
            };
            for blk in &rel.blocks {
                relational::init_ln(&mut params, blk.ln1);
                for m in [blk.wq, blk.wk, blk.wv] {
                    init_mat(&mut params, m, &mut seed);
                }
                relational::init_linear(&mut params, blk.wo, &mut seed, res_scale);
                relational::init_ln(&mut params, blk.ln2);
                relational::init_linear(&mut params, blk.ff1, &mut seed, 1.);
                relational::init_linear(&mut params, blk.ff2, &mut seed, res_scale);
            }
            for blk in &rel.latent_blocks {
                relational::init_ln(&mut params, blk.ln_e);
                relational::init_ln(&mut params, blk.ln_g);
                relational::init_linear(&mut params, blk.wq, &mut seed, 1.);
                for m in [blk.wk, blk.wv, blk.wrq, blk.wrk] {
                    init_mat(&mut params, m, &mut seed);
                }
                relational::init_linear(&mut params, blk.wg_out, &mut seed, res_scale);
                relational::init_linear(&mut params, blk.we_out, &mut seed, res_scale);
                relational::init_linear(&mut params, blk.film, &mut seed, res_scale);
                relational::init_ln(&mut params, blk.ln_ff);
                relational::init_linear(&mut params, blk.ff1, &mut seed, 1.);
                relational::init_linear(&mut params, blk.ff2, &mut seed, res_scale);
            }
            relational::init_ln(&mut params, rel.ln_out);
            relational::init_linear(&mut params, self.fusion, &mut seed, 1.);
            relational::init_ln(&mut params, rel.ln_ctx);
            relational::init_linear(&mut params, rel.critic_hidden, &mut seed, 1.);
            if !rel.critic_extra.is_empty() {
                let c_scale = 1. / (2. * rel.critic_extra.len() as f64).sqrt();
                for &(ln, lin) in &rel.critic_extra {
                    relational::init_ln(&mut params, ln);
                    relational::init_linear(&mut params, lin, &mut seed, c_scale);
                }
            }
            relational::init_linear(&mut params, self.critic, &mut seed, 0.25);
            relational::init_linear(&mut params, self.keys, &mut seed, 1.);
            relational::init_ln_scale(&mut params, rel.ln_k, 0.5);
            let q_bound = (6. / (self.query.rows + self.query.cols) as f64).sqrt();
            for x in
                &mut params[self.query.start..self.query.start + self.query.rows * self.query.cols]
            {
                *x = ((random(&mut seed) * 2. - 1.) * q_bound) as f32;
            }
            relational::init_ln_scale(&mut params, rel.ln_q, 0.5);
            relational::init_linear(&mut params, self.recurrence, &mut seed, 1.);
            relational::init_ln(&mut params, rel.ln_rec);
            return params;
        }
        let mut init = |m: Mat| {
            let bound = (6. / (m.rows + m.cols) as f64).sqrt();
            for x in &mut params[m.start..m.start + m.rows * m.cols] {
                *x = ((random(&mut seed) * 2. - 1.) * bound) as f32;
            }
        };
        for m in [
            self.inputs,
            self.global,
            self.fusion,
            self.critic,
            self.keys,
            self.query,
            self.recurrence,
        ] {
            init(m)
        }
        for &m in &self.residual {
            init(m)
        }
        if let Some(attention) = self.attention {
            for m in attention {
                init(m)
            }
        }
        params
    }
}

struct Forward {
    values: Tensor<1>,
    /// Rows are concatenated in depth-major, then lane-major order.
    stages: Vec<Tensor<1>>,
    logits: Vec<Vec<Vec<f64>>>,
    traces: Vec<Trace>,
}
struct Encoded {
    global: Tensor<2>,
    entities: Tensor<2>,
    value: Tensor<1>,
    /// Present when PopArt uses `num_tasks > 1` (`[b, num_tasks]`).
    value_cols: Option<Tensor<2>>,
    slots: Vec<Vec<(u64, i32)>>,
    /// Parallel to `entities` rows when `Network::spatial_cols` is set; empty otherwise.
    positions: Vec<Option<[f32; 2]>>,
}
fn infer_device() -> Device {
    Device::flex()
}
fn vec_on(values: &[f32], dev: &Device) -> Tensor<1> {
    Tensor::from_data(values, dev)
}
fn indices_on(v: Vec<i32>, dev: &Device) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [n]), dev)
}
fn filled_on(rows: usize, cols: usize, v: f32, dev: &Device) -> Tensor<2> {
    matrix_on_device(vec![v; rows * cols], rows, cols, dev)
}
impl Model {
    pub fn new(schema: Schema, network: Network, seed: u64) -> Result<Self> {
        let layout = Layout::new(&schema, network, None, 1)?;
        let params = layout.initialize(seed);
        Ok(Self {
            version: VERSION,
            schema,
            network,
            m: vec![0.; params.len()],
            v: vec![0.; params.len()],
            params,
            updates: 0,
            priors: None,
            direct: None,
            context: None,
            separate: false,
            init_params: None,
            popart: None,
        })
    }
    /// Enable PopArt adaptive value normalization (Hessel et al., 2019).
    /// Must be called on a fresh model before adding prior/separate suffixes.
    pub fn with_popart(
        mut self,
        num_tasks: usize,
        beta: f64,
        sigma_min: f64,
        seed: u64,
    ) -> Result<Self> {
        self.validate()?;
        ensure(
            self.unexpanded() && self.priors.is_none() && self.popart.is_none(),
            "configure PopArt once on a fresh model",
        )?;
        self.popart = Some(PopArt::new(num_tasks, beta, sigma_min)?);
        let layout = Layout::new(&self.schema, self.network, None, num_tasks)?;
        self.params = layout.initialize(seed);
        self.m = vec![0.; self.params.len()];
        self.v = vec![0.; self.params.len()];
        self.init_params = None;
        Ok(self)
    }
    /// Snapshot the current parameters as the regenerative-regularization anchor `theta_0`.
    pub fn capture_init(&mut self) {
        self.init_params = Some(self.params.clone());
    }
    pub fn init_params(&self) -> Option<&[f32]> {
        self.init_params.as_deref()
    }
    pub fn set_init_params(&mut self, params: Vec<f32>) -> Result<()> {
        ensure(
            params.len() == self.params.len() && params.iter().all(|x| x.is_finite()),
            "invalid init_params snapshot",
        )?;
        self.init_params = Some(params);
        Ok(())
    }
    pub fn popart(&self) -> Option<&PopArt> {
        self.popart.as_ref()
    }
    pub fn unnorm_value(&self, task: usize, raw: f64) -> f64 {
        self.popart
            .as_ref()
            .map_or(raw, |pa| pa.unnormalize(task, raw))
    }
    /// Update PopArt moments for `task` and rescale the corresponding critic
    /// output column so unnormalized predictions are preserved.
    pub fn update_popart(&mut self, task: usize, targets: &[f64]) -> Result<()> {
        let l = self.layout()?;
        let Some(pa) = &mut self.popart else {
            return Ok(());
        };
        let in_dim = l.critic.rows - 1;
        let slice =
            &mut self.params[l.critic.start..l.critic.start + l.critic.rows * l.critic.cols];
        pa.update_and_preserve(task, targets, slice, in_dim)?;
        self.validate()
    }
    /// Start selected heads at their exact candidate-bias distribution.
    /// Added zero-initialized weights learn both a prefix-conditioned residual
    /// and an unbounded linear offset over candidate features.
    pub fn with_prior_heads(mut self, heads: &[u16], gain: f32) -> Result<Self> {
        self.validate()?;
        ensure(
            self.unexpanded() && self.priors.is_none(),
            "configure priors once before training",
        )?;
        let mut heads = heads.to_vec();
        heads.sort_unstable();
        self.priors = Some(PriorHeads { heads, gain });
        let total = self.layout()?.counts.total;
        self.params.resize(total, 0.);
        self.m.resize(total, 0.);
        self.v.resize(total, 0.);
        if let Some(p0) = &mut self.init_params {
            p0.resize(total, 0.);
        }
        Ok(self)
    }
    /// Configured heads in ascending order, with gain (empty, 1 for legacy).
    pub fn prior_heads(&self) -> (&[u16], f32) {
        self.priors
            .as_ref()
            .map_or((&[], 1.), |p| (&p.heads, p.gain))
    }
    fn layout(&self) -> Result<Layout> {
        self.extended_layout()
    }
    pub fn counts(&self) -> Counts {
        self.layout().expect("validated model").counts
    }
    pub fn updates(&self) -> u64 {
        self.updates
    }
    pub fn parameters(&self) -> &[f32] {
        &self.params
    }
    pub fn reset_optimizer(&mut self) {
        self.updates = 0;
        self.m.fill(0.);
        self.v.fill(0.);
    }
    pub fn validate(&self) -> Result<()> {
        let total = self.layout()?.counts.total;
        if let Some(pa) = &self.popart {
            pa.validate()?;
        }
        ensure(
            self.version == VERSION
                && [self.params.len(), self.m.len(), self.v.len()] == [total; 3]
                && self.params.iter().all(|x| x.is_finite())
                && self.m.iter().all(|x| x.is_finite())
                && self.v.iter().all(|x| x.is_finite() && *x >= 0.)
                && self
                    .init_params
                    .as_ref()
                    .is_none_or(|p| p.len() == total && p.iter().all(|x| x.is_finite())),
            "malformed network or optimizer checkpoint",
        )
    }
    fn encode(
        &self,
        states: &[&State],
        l: &Layout,
        w: &Tensor<1>,
        trusted: bool,
    ) -> Result<Encoded> {
        let mut encoded = self.encode_once(states, l, w, trusted)?;
        if self.separate {
            let actor = Tensor::cat(
                vec![
                    w.clone().narrow(0, l.duplicate, l.encoder_end),
                    w.clone()
                        .narrow(0, l.encoder_end, l.duplicate - l.encoder_end),
                ],
                0,
            );
            let original = encoded.value;
            let original_cols = encoded.value_cols;
            encoded = self.encode_once(states, l, &actor, trusted)?;
            encoded.value = original;
            encoded.value_cols = original_cols;
        }
        Ok(encoded)
    }
    fn encode_once(
        &self,
        states: &[&State],
        l: &Layout,
        w: &Tensor<1>,
        trusted: bool,
    ) -> Result<Encoded> {
        if let Some(rel) = &l.relational {
            return self.encode_relational(states, l, rel, w, trusted);
        }
        let dev = w.device();
        let b = states.len();
        let n = self.network;
        let s = &self.schema;
        let width = n.width;
        let kinds = s.kinds;
        let rows = 1 + states.iter().map(|x| x.entities.len()).max().unwrap_or(0);
        let slots_per_lane = (rows - 1).max(1);
        let stride = l.inputs.rows;
        ensure(
            b > 0
                && b.saturating_mul(rows)
                    .saturating_mul(stride.max(rows).max(width))
                    <= 64_000_000,
            "invalid entity batch size",
        )?;
        let mut global = Vec::with_capacity(b * l.global.rows);
        let mut data = vec![0.; b * slots_per_lane * stride];
        let mut pooling = vec![0.; b * kinds * rows];
        let mut counts = vec![1.; b * (kinds + 1)];
        let mut mask = vec![-1e9; b * rows];
        let mut slots = Vec::with_capacity(b);
        let mut entities = Vec::with_capacity(rows);
        let mut sizes = vec![0usize; kinds];
        for (lane, state) in states.iter().enumerate() {
            if !trusted {
                state.validate(s)?;
            }
            entities.clear();
            entities.extend(state.entities.iter());
            entities.sort_unstable_by_key(|e| e.key);
            let mut index = Vec::with_capacity(entities.len());
            sizes.fill(0);
            global.extend_from_slice(&state.global);
            global.push(1.);
            mask[lane * rows] = 0.;
            for (j, e) in entities.iter().enumerate() {
                index.push((e.key, (lane * rows + 1 + j) as i32));
                let at = (lane * slots_per_lane + j) * stride;
                data[at..at + s.entity].copy_from_slice(&e.features);
                data[at + s.entity + e.kind] = 1.;
                sizes[e.kind] += 1;
                mask[lane * rows + 1 + j] = 0.;
            }
            for (j, e) in entities.iter().enumerate() {
                let count = sizes[e.kind] as f32;
                counts[lane * (kinds + 1) + e.kind] = count.ln_1p();
                pooling[(lane * kinds + e.kind) * rows + 1 + j] = match n.pooling {
                    Pooling::Mean => 1. / count,
                    Pooling::SqrtCount => 1. / count.sqrt(),
                };
            }
            for (k, &size) in sizes.iter().enumerate() {
                if size == 0 {
                    counts[lane * (kinds + 1) + k] = 0.;
                }
            }
            slots.push(index);
        }
        let x = matrix_on_device(global, b, l.global.rows, &dev)
            .matmul(l.global.get(w))
            .reshape([b, 1, width]);
        let mut all = if rows == 1 {
            x
        } else {
            let inputs = matrix_on_device(data, b * slots_per_lane, stride, &dev)
                .matmul(l.inputs.get(w))
                .reshape([b, slots_per_lane, width]);
            Tensor::cat(vec![x, inputs], 1)
        }
        .reshape([b * rows, width])
        .tanh();
        for &m in &l.residual {
            all = all.clone() + all.matmul(m.get(w)).tanh() * 0.5;
        }
        if let Some([q, k, v]) = l.attention {
            let project = |m: Mat| all.clone().matmul(m.get(w)).reshape([b, rows, m.cols]);
            let logits =
                project(q).matmul(project(k).swap_dims(1, 2)) / (n.attention as f32).sqrt();
            let probs = softmax(
                logits + matrix_on_device(mask, b, rows, &dev).reshape([b, 1, rows]),
                2,
            );
            let update = probs.matmul(project(v)).reshape([b * rows, width]);
            all = (all + update).tanh();
        }
        let entities = all.clone().reshape([b, rows, width]);
        let pool = matrix_on_device(pooling, b * kinds, rows, &dev)
            .reshape([b, kinds, rows])
            .matmul(entities.clone())
            .reshape([b, kinds * width]);
        let context = Tensor::cat(
            vec![
                entities.narrow(1, 0, 1).reshape([b, width]),
                pool,
                matrix_on_device(counts, b, kinds + 1, &dev),
            ],
            1,
        )
        .matmul(l.fusion.get(w))
        .tanh();
        let value_raw = Tensor::cat(vec![context.clone(), filled_on(b, 1, 1., &dev)], 1)
            .matmul(l.critic.get(w));
        let (value, value_cols) = if l.critic.cols > 1 {
            (
                value_raw.clone().narrow(1, 0, 1).reshape([b]),
                Some(value_raw),
            )
        } else {
            (value_raw.reshape([b]), None)
        };
        Ok(Encoded {
            global: context,
            entities: Tensor::cat(vec![all, filled_on(1, width, 0., &dev)], 0),
            value,
            value_cols,
            slots,
            positions: vec![],
        })
    }
    pub fn value(&self, state: &State) -> Result<f64> {
        self.value_task(state, 0)
    }
    pub fn value_task(&self, state: &State, task: usize) -> Result<f64> {
        let layout = self.layout()?;
        ensure(
            layout.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        if let Some(rel) = &layout.relational
            && self.uses_fast_rel(&layout)
        {
            return fast_rel::value_infer(self, &layout, rel, state, task);
        }
        let enc = self.encode(
            &[state],
            &layout,
            &vec_on(&self.params, &infer_device()),
            false,
        )?;
        let raw = if let Some(cols) = enc.value_cols {
            let k = self.popart.as_ref().map_or(0, |p| p.task_index(task));
            cols.narrow(1, k, 1).into_scalar::<f32>() as f64
        } else {
            enc.value.into_scalar::<f32>() as f64
        };
        Ok(self.unnorm_value(task, raw))
    }

    /// Evaluate the PopArt-denormalized scalar critic value for a batch of states
    /// under `task` in a single layout pass (reusing `fast_rel` scratch when active).
    pub fn value_task_batch(&self, states: &[&State], task: usize) -> Result<Vec<f64>> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let layout = self.layout()?;
        ensure(
            layout.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        if let Some(rel) = &layout.relational
            && self.uses_fast_rel(&layout)
        {
            return fast_rel::value_infer_batch(self, &layout, rel, states, task);
        }
        let enc = self.encode(
            states,
            &layout,
            &vec_on(&self.params, &infer_device()),
            false,
        )?;
        let raw_vals: Vec<f32> = if let Some(cols) = enc.value_cols {
            let k = self.popart.as_ref().map_or(0, |p| p.task_index(task));
            to_vec(cols.narrow(1, k, 1).reshape([states.len()]))?
        } else {
            to_vec(enc.value)?
        };
        Ok(raw_vals
            .into_iter()
            .map(|r| self.unnorm_value(task, f64::from(r)))
            .collect())
    }

    /// Lightweight single-state autoregressive token decoding for planning rollouts.
    /// Avoids cloning `State`, `Schema`, or per-step candidate lists while preserving
    /// exact token and RNG parity with `sample` / `sample_batch_with_temperature`.
    pub fn decode_tokens(
        &self,
        state: &State,
        provider: &dyn Provider,
        rng: &mut u64,
        temperature: f64,
        greedy: bool,
    ) -> Result<Vec<Token>> {
        ensure(
            greedy || (temperature.is_finite() && temperature > 0.),
            "non-positive decode temperature",
        )?;
        let layout = self.layout()?;
        ensure(
            layout.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        if let Some(rel) = &layout.relational
            && self.uses_fast_rel(&layout)
        {
            return fast_rel::decode_single_infer(
                self,
                &layout,
                rel,
                state,
                provider,
                rng,
                temperature,
                greedy,
            );
        }
        let mut pending = [*rng];
        let selection = if greedy {
            Selection::Greedy
        } else if temperature == 1.0 {
            Selection::Draw(&mut pending)
        } else {
            Selection::DrawTemp(&mut pending, temperature)
        };
        let (traces, _) =
            self.infer_with_tasks(&[state], &[provider], None, selection, false, true)?;
        *rng = pending[0];
        Ok(traces[0].tokens())
    }
}
impl Checkpoint for Model {
    fn checkpoint(&self) -> Result<LearnerRecord> {
        self.validate()?;
        LearnerRecord::new(ALGORITHM, self)
    }
    fn restore(&mut self, record: &LearnerRecord) -> Result<()> {
        record.check(ALGORITHM)?;
        let next: Self = serde_json::from_value(record.metadata.clone())?;
        next.validate()?;
        ensure(
            next.network == self.network
                && next.schema == self.schema
                && next.priors == self.priors
                && next.context == self.context
                && next.direct == self.direct
                && next.separate == self.separate
                && next.popart.as_ref().map(|p| p.num_tasks)
                    == self.popart.as_ref().map(|p| p.num_tasks),
            "incompatible checkpoint binding",
        )?;
        *self = next;
        Ok(())
    }
}

enum Selection<'a> {
    Greedy,
    Draw(&'a mut [u64]),
    DrawTemp(&'a mut [u64], f64),
    DrawExplore(&'a mut [u64], &'a ExploreMix),
    Force(&'a [Vec<Token>], bool),
    /// Borrow recorded traces directly without cloning states or candidate vectors.
    Recorded(&'a [&'a Trace], bool),
}
impl Model {
    /// One decision per independent lane. At each depth only active candidates
    /// are packed. Finished samples contribute no rows or gradient at later depths.
    #[allow(dead_code)]
    fn forward(
        &self,
        states: &[&State],
        providers: &[&dyn Provider],
        selection: Selection<'_>,
        w: &Tensor<1>,
        trusted: bool,
        store_trace: bool,
    ) -> Result<Forward> {
        self.forward_with_tasks(states, providers, None, selection, w, trusted, store_trace)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_tasks(
        &self,
        states: &[&State],
        providers: &[&dyn Provider],
        task_ids: Option<&[usize]>,
        mut selection: Selection<'_>,
        w: &Tensor<1>,
        trusted: bool,
        store_trace: bool,
    ) -> Result<Forward> {
        let dev = w.device();
        let b = states.len();
        if let Some(ts) = task_ids {
            ensure(ts.len() == b, "task id count mismatch")?;
        }
        if !matches!(selection, Selection::Recorded(..)) {
            ensure(
                b == providers.len() && providers.iter().all(|p| p.schema() == self.schema),
                "lane count or schema mismatch",
            )?;
        }
        let l = self.layout()?;
        ensure(
            l.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        let encoded = self.encode(states, &l, w, trusted)?;
        let selected_values = if let Some(cols) = encoded.value_cols {
            let n_tasks = cols.dims()[1];
            let flat = cols.reshape([b * n_tasks]);
            let pick: Vec<i32> = (0..b)
                .map(|i| {
                    let k = task_ids.map_or(0, |ts| ts[i]).min(n_tasks - 1);
                    (i * n_tasks + k) as i32
                })
                .collect();
            flat.select(0, indices_on(pick, &dev))
        } else {
            encoded.value
        };
        let values = to_vec(selected_values.clone())?;
        let mut traces = (0..b)
            .map(|i| {
                let revision = match &selection {
                    Selection::Recorded(recs, _) => recs[i].revision,
                    _ => providers[i].revision(),
                };
                let task = task_ids.map_or(0, |ts| ts[i]);
                Trace {
                    schema: self.schema.clone(),
                    revision,
                    state: if store_trace {
                        states[i].clone()
                    } else {
                        State {
                            global: vec![],
                            entities: vec![],
                        }
                    },
                    choices: vec![],
                    log_prob: 0.,
                    value: self.unnorm_value(task, values[i] as f64),
                }
            })
            .collect::<Vec<_>>();
        let mut stages = vec![];
        let mut logits = vec![vec![]; b];
        let mut paths = vec![vec![]; b];
        let mut alive = vec![true; b];
        let mut hidden = encoded.global.clone();
        let mut prev_pos: Vec<Option<[f32; 2]>> = vec![None; b];
        let stride = self.schema.candidate + self.schema.heads;
        let null_entity = (encoded.entities.dims()[0] - 1) as i32;
        for depth in 0..=self.schema.max_len {
            let mut supports: Vec<Cow<'_, [Candidate]>> = vec![Cow::Borrowed(&[]); b];
            let mut owners = vec![];
            let mut pointers = vec![];
            let mut heads = vec![0; b];
            let mut features = vec![];
            if let Selection::Recorded(recs, _) = &selection {
                for (i, rec) in recs.iter().enumerate() {
                    if !alive[i] {
                        continue;
                    }
                    let Some(choice) = rec.choices.get(depth) else {
                        alive[i] = false;
                        continue;
                    };
                    let candidates = choice.candidates.as_slice();
                    heads[i] = i32::from(candidates[0].token.head);
                    for c in candidates {
                        owners.push(i as i32);
                        pointers.push(match c.token.value {
                            Value::Entity(k) => {
                                let idx = encoded.slots[i]
                                    .binary_search_by_key(&k, |&(id, _)| id)
                                    .map_err(|_| Error::Action("missing entity".into()))?;
                                encoded.slots[i][idx].1
                            }
                            _ => null_entity,
                        });
                        features.extend_from_slice(&c.features);
                        let start = features.len();
                        features.resize(start + self.schema.heads, 0.);
                        features[start + c.token.head as usize] = 1.;
                    }
                    supports[i] = Cow::Borrowed(candidates);
                }
            } else {
                for (i, p) in providers.iter().enumerate() {
                    if !alive[i] {
                        continue;
                    }
                    match p.next(&paths[i])? {
                        Support::Complete => {
                            ensure(depth > 0, "empty completed action")?;
                            if let Selection::Force(given, _) = &selection {
                                ensure(
                                    given[i].len() == depth,
                                    "unexpected suffix on complete path",
                                )?
                            }
                            alive[i] = false;
                        }
                        Support::Terminal => {
                            return Err(Error::Action(format!("terminal lane {i}")));
                        }
                        Support::More(mut candidates) => {
                            ensure(depth < self.schema.max_len, "action exceeded schema bound")?;
                            check_support(&self.schema, states[i], &candidates)?;
                            candidates.sort_unstable_by_key(|c| c.token);
                            heads[i] = i32::from(candidates[0].token.head);
                            for c in &candidates {
                                owners.push(i as i32);
                                pointers.push(match c.token.value {
                                    Value::Entity(k) => {
                                        let idx = encoded.slots[i]
                                            .binary_search_by_key(&k, |&(id, _)| id)
                                            .map_err(|_| Error::Action("missing entity".into()))?;
                                        encoded.slots[i][idx].1
                                    }
                                    _ => null_entity,
                                });
                                features.extend_from_slice(&c.features);
                                let start = features.len();
                                features.resize(start + self.schema.heads, 0.);
                                features[start + c.token.head as usize] = 1.;
                            }
                            supports[i] = Cow::Owned(candidates);
                        }
                    }
                }
            }
            let total = owners.len();
            if total == 0 {
                break;
            }
            let pointers_copy = if !encoded.positions.is_empty() {
                pointers.clone()
            } else {
                vec![]
            };
            let inputs = Tensor::cat(
                vec![
                    matrix_on_device(features, total, stride, &dev),
                    encoded
                        .entities
                        .clone()
                        .select(0, indices_on(pointers, &dev)),
                ],
                1,
            );
            let pair_bias = if !encoded.positions.is_empty()
                && let Some(rel) = &l.relational
                && let Some(sp_mat) = rel.spatial_pair
            {
                let mut pf = vec![0.0_f32; total * 4];
                for (row_idx, (&owner, &ptr)) in owners.iter().zip(&pointers_copy).enumerate() {
                    if let (Some(pp), Some(cp)) =
                        (prev_pos[owner as usize], encoded.positions[ptr as usize])
                    {
                        let dx = cp[0] - pp[0];
                        let dy = cp[1] - pp[1];
                        let d = dx.abs() + dy.abs();
                        pf[row_idx * 4] = dx;
                        pf[row_idx * 4 + 1] = dy;
                        pf[row_idx * 4 + 2] = d;
                        pf[row_idx * 4 + 3] = (-6.0 * d).exp();
                    }
                }
                let head_oh = inputs
                    .clone()
                    .narrow(1, self.schema.candidate, self.schema.heads);
                Some(
                    (matrix_on_device(pf, total, 4, &dev).matmul(sp_mat.get(w)) * head_oh)
                        .sum_dim(1)
                        .reshape([total]),
                )
            } else {
                None
            };
            let keys = if let Some(rel) = &l.relational {
                relational::layer_norm(relational::linear(inputs.clone(), l.keys, w), rel.ln_k, w)
            } else {
                inputs.clone().matmul(l.keys.get(w)).tanh()
            };
            let (priors, gain) = self.prior_heads();
            let residual_rows: Vec<_> = if priors.is_empty() {
                vec![]
            } else {
                heads
                    .iter()
                    .map(|&head| {
                        priors.binary_search(&(head as u16)).unwrap_or(priors.len()) as i32
                    })
                    .collect()
            };
            let mut query = {
                let raw_q = hidden.clone() + l.query.get(w).select(0, indices_on(heads, &dev));
                if let Some(rel) = &l.relational {
                    relational::layer_norm(raw_q, rel.ln_q, w)
                } else {
                    raw_q.tanh()
                }
            };
            if residual_rows.iter().any(|&r| (r as usize) < priors.len()) {
                let scales = Tensor::cat(
                    vec![
                        l.residual_heads.get(w) * gain,
                        filled_on(1, self.network.head, 1., &dev),
                    ],
                    0,
                );
                query = query * scales.select(0, indices_on(residual_rows.clone(), &dev));
            }
            let instances = indices_on(owners, &dev);
            let query = query.select(0, instances.clone());
            let scores = (query * keys.clone()).sum_dim(1).reshape([total])
                / (self.network.head as f32).sqrt();
            let scores = if let Some(pb) = pair_bias {
                scores + pb
            } else {
                scores
            };
            let scores = if self.context.is_some() || self.direct.is_some() {
                let prefix = Tensor::cat(vec![hidden.clone(), filled_on(b, 1, 1., &dev)], 1)
                    .select(0, instances);
                let mut out = scores;
                for (cfg, mat, replace) in [
                    (&self.direct, l.direct, true),
                    (&self.context, l.context, false),
                ] {
                    if let Some(p) = cfg {
                        let mask = supports
                            .iter()
                            .flat_map(|s| s.iter())
                            .map(|c| {
                                if p.heads.contains(&c.token.head) {
                                    1.
                                } else {
                                    0.
                                }
                            })
                            .collect::<Vec<f32>>();
                        if mask.contains(&1.) {
                            let basis = if replace {
                                inputs.clone().narrow(1, 0, self.schema.candidate)
                            } else {
                                inputs.clone()
                            };
                            let y = (basis.matmul(mat.get(w)) * prefix.clone())
                                .sum_dim(1)
                                .reshape([total])
                                * p.gain;
                            let m = vec_on(&mask, &dev);
                            if replace {
                                out = out * (m.clone() * (-1.) + 1.);
                            }
                            out = out + y * m;
                        }
                    }
                }
                out
            } else {
                scores
            };
            let raw = to_vec(scores.clone())?;
            stages.push(scores);
            let mut offset = 0;
            let mut selected = vec![0; b];
            for (i, candidates) in supports.into_iter().enumerate() {
                let n = candidates.len();
                if n == 0 {
                    continue;
                }
                let offsets = residual_rows.get(i).and_then(|&r| {
                    if r as usize == priors.len() {
                        return None;
                    }
                    let start = l.offsets.start + r as usize * l.offsets.cols;
                    Some(&self.params[start..start + l.offsets.cols])
                });
                let mut probabilities = raw[offset..offset + n]
                    .iter()
                    .zip(candidates.iter())
                    .map(|(&x, c)| {
                        // This last, linear term runs on the host alongside the f64
                        // softmax. Its exact derivative is in Objective::accumulate.
                        let adjustment = offsets.map_or(0., |weights| {
                            f64::from(gain)
                                * weights
                                    .iter()
                                    .zip(&c.features)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum::<f64>()
                        });
                        x as f64 + c.bias + adjustment
                    })
                    .collect::<Vec<_>>();
                if matches!(
                    selection,
                    Selection::Force(_, true) | Selection::Recorded(_, true)
                ) {
                    logits[i].push(probabilities.clone());
                }
                let head_id = candidates[0].token.head;
                if let Selection::DrawTemp(_, temp) = selection
                    && temp != 1.
                {
                    for x in &mut probabilities {
                        *x /= temp;
                    }
                } else if let Selection::DrawExplore(_, mix) = selection
                    && n > 1
                    && let Some(&temp) = mix.temperature.get(&head_id)
                    && temp != 1.
                {
                    for x in &mut probabilities {
                        *x /= temp;
                    }
                }
                let mut best = 0;
                for j in 1..n {
                    if probabilities[j] > probabilities[best] {
                        best = j
                    }
                }
                let max = probabilities[best];
                let mut sum = 0.;
                for x in &mut probabilities {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                ensure(sum.is_finite() && sum > 0., "nonfinite logits")?;
                for x in &mut probabilities {
                    *x /= sum;
                }
                if let Selection::DrawExplore(_, mix) = selection
                    && n > 1
                    && let Some(&eps) = mix.epsilon.get(&head_id)
                    && eps > 0.
                {
                    let u = eps / n as f64;
                    let keep = 1. - eps;
                    for x in &mut probabilities {
                        *x = keep * (*x) + u;
                    }
                }
                for x in &probabilities {
                    ensure(*x > 0., "categorical probability underflow")?;
                }
                let chosen = match &mut selection {
                    Selection::Greedy => best,
                    Selection::Draw(rng)
                    | Selection::DrawTemp(rng, _)
                    | Selection::DrawExplore(rng, _) => {
                        if n == 1 {
                            0
                        } else {
                            let mut r = random(&mut rng[i]);
                            probabilities
                                .iter()
                                .position(|p| {
                                    r -= p;
                                    r < 0.
                                })
                                .unwrap_or(n - 1)
                        }
                    }
                    Selection::Force(given, _) => {
                        let token = given[i].get(depth).ok_or_else(|| {
                            Error::Action(format!("incomplete path at prefix {depth}"))
                        })?;
                        candidates
                            .iter()
                            .position(|c| c.token == *token)
                            .ok_or_else(|| {
                                Error::Action(format!("illegal {token:?} at prefix {depth}"))
                            })?
                    }
                    Selection::Recorded(recs, _) => recs[i].choices[depth].chosen,
                };
                if !matches!(selection, Selection::Recorded(..)) {
                    paths[i].push(candidates[chosen].token);
                }
                selected[i] = (offset + chosen) as i32;
                if !pointers_copy.is_empty() {
                    let ptr = pointers_copy[offset + chosen] as usize;
                    if let Some(cp) = encoded.positions[ptr] {
                        prev_pos[i] = Some(cp);
                    }
                }
                offset += n;
                traces[i].log_prob += probabilities[chosen].ln();
                traces[i].choices.push(Choice {
                    candidates: if store_trace {
                        candidates.into_owned()
                    } else {
                        vec![]
                    },
                    chosen,
                    probabilities,
                });
            }
            let chosen_keys = keys.select(0, indices_on(selected, &dev));
            hidden = if let Some(rel) = &l.relational {
                let rec_in = Tensor::cat(vec![hidden.clone(), chosen_keys], 1);
                relational::layer_norm(
                    hidden
                        + burn::tensor::activation::silu(relational::linear(
                            rec_in,
                            l.recurrence,
                            w,
                        )),
                    rel.ln_rec,
                    w,
                )
            } else {
                (hidden.matmul(l.recurrence.get(w)) * 0.5 + encoded.global.clone() + chosen_keys)
                    .tanh()
            };
        }
        if matches!(selection, Selection::Recorded(..)) {
            for t in &traces {
                ensure(t.value.is_finite(), "nonfinite value")?;
            }
        } else {
            for (p, t) in providers.iter().zip(&traces) {
                ensure(
                    t.revision == p.revision() && t.value.is_finite(),
                    "observation changed or nonfinite value",
                )?;
            }
        }
        Ok(Forward {
            values: selected_values,
            stages,
            logits,
            traces,
        })
    }
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn infer_with_tasks(
        &self,
        states: &[&State],
        providers: &[&dyn Provider],
        task_ids: Option<&[usize]>,
        selection: Selection<'_>,
        trusted: bool,
        store_trace: bool,
    ) -> Result<(Vec<Trace>, Vec<Vec<Vec<f64>>>)> {
        let l = self.layout()?;
        ensure(
            l.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        if let Some(rel) = &l.relational
            && self.uses_fast_rel(&l)
        {
            return fast_rel::forward_infer(
                self,
                &l,
                rel,
                states,
                providers,
                task_ids,
                selection,
                trusted,
                store_trace,
            );
        }
        let out = self.forward_with_tasks(
            states,
            providers,
            task_ids,
            selection,
            &vec_on(&self.params, &infer_device()),
            trusted,
            store_trace,
        )?;
        Ok((out.traces, out.logits))
    }
    pub fn sample_batch<P: Provider>(
        &self,
        states: &[State],
        providers: &[P],
        rngs: &mut [u64],
        greedy: bool,
    ) -> Result<Vec<Trace>> {
        ensure(states.len() == rngs.len(), "wrong random stream count")?;
        let mut pending = rngs.to_vec();
        let selection = if greedy {
            Selection::Greedy
        } else {
            Selection::Draw(&mut pending)
        };
        let (traces, _) = self.infer_with_tasks(
            &states.iter().collect::<Vec<_>>(),
            &providers
                .iter()
                .map(|p| p as &dyn Provider)
                .collect::<Vec<_>>(),
            None,
            selection,
            false,
            true,
        )?;
        rngs.copy_from_slice(&pending);
        Ok(traces)
    }
    /// Sample a batch with softmax temperature scaling (evaluation/decoding helper).
    /// `temperature == 1.0` matches `sample_batch` identically.
    pub fn sample_batch_with_temperature<P: Provider>(
        &self,
        states: &[State],
        providers: &[P],
        rngs: &mut [u64],
        temperature: f64,
    ) -> Result<Vec<Trace>> {
        ensure(
            states.len() == rngs.len() && temperature.is_finite() && temperature > 0.,
            "wrong random stream count or non-positive temperature",
        )?;
        let mut pending = rngs.to_vec();
        let selection = if temperature == 1. {
            Selection::Draw(&mut pending)
        } else {
            Selection::DrawTemp(&mut pending, temperature)
        };
        let (traces, _) = self.infer_with_tasks(
            &states.iter().collect::<Vec<_>>(),
            &providers
                .iter()
                .map(|p| p as &dyn Provider)
                .collect::<Vec<_>>(),
            None,
            selection,
            false,
            true,
        )?;
        rngs.copy_from_slice(&pending);
        Ok(traces)
    }
    /// Sample a batch with optional per-head exploration mixture / temperature
    /// and optional per-lane PopArt task IDs. Recorded `probabilities` and
    /// `log_prob` store the exact behavior distribution.
    pub fn sample_batch_with_options<P: Provider>(
        &self,
        states: &[State],
        providers: &[P],
        rngs: &mut [u64],
        greedy: bool,
        explore: Option<&ExploreMix>,
        task_ids: Option<&[usize]>,
    ) -> Result<Vec<Trace>> {
        ensure(states.len() == rngs.len(), "wrong random stream count")?;
        if let Some(m) = explore {
            m.validate()?;
        }
        let mut pending = rngs.to_vec();
        let selection = if greedy {
            Selection::Greedy
        } else if let Some(m) = explore.filter(|m| !m.is_identity()) {
            Selection::DrawExplore(&mut pending, m)
        } else {
            Selection::Draw(&mut pending)
        };
        let (traces, _) = self.infer_with_tasks(
            &states.iter().collect::<Vec<_>>(),
            &providers
                .iter()
                .map(|p| p as &dyn Provider)
                .collect::<Vec<_>>(),
            task_ids,
            selection,
            false,
            true,
        )?;
        rngs.copy_from_slice(&pending);
        Ok(traces)
    }
    /// Force recorded action paths through a single batched forward pass,
    /// preserving the exact per-lane floating-point rounding of `sample_batch`.
    pub fn force_batch<P: Provider>(
        &self,
        states: &[State],
        providers: &[P],
        paths: &[Vec<Token>],
    ) -> Result<Vec<Trace>> {
        ensure(states.len() == paths.len(), "wrong forced path count")?;
        let (traces, _) = self.infer_with_tasks(
            &states.iter().collect::<Vec<_>>(),
            &providers
                .iter()
                .map(|p| p as &dyn Provider)
                .collect::<Vec<_>>(),
            None,
            Selection::Force(paths, false),
            false,
            true,
        )?;
        Ok(traces)
    }
    pub fn sample(
        &self,
        state: &State,
        provider: &impl Provider,
        rng: &mut u64,
        greedy: bool,
    ) -> Result<Trace> {
        Ok(self
            .sample_batch(
                std::slice::from_ref(state),
                std::slice::from_ref(provider),
                std::slice::from_mut(rng),
                greedy,
            )?
            .remove(0))
    }
    pub fn force(&self, state: &State, provider: &impl Provider, path: &[Token]) -> Result<Trace> {
        let (mut traces, _) = self.infer_with_tasks(
            &[state],
            &[provider],
            None,
            Selection::Force(&[path.to_vec()], false),
            false,
            true,
        )?;
        Ok(traces.remove(0))
    }
    fn replay(
        &self,
        traces: &[&Trace],
        w: &Tensor<1>,
        trusted: bool,
        store_trace: bool,
    ) -> Result<Forward> {
        self.replay_with_scores(traces, w, false, trusted, store_trace)
    }
    fn replay_with_scores(
        &self,
        traces: &[&Trace],
        w: &Tensor<1>,
        capture: bool,
        trusted: bool,
        store_trace: bool,
    ) -> Result<Forward> {
        self.replay_with_tasks(traces, None, w, capture, trusted, store_trace)
    }
    fn replay_with_tasks(
        &self,
        traces: &[&Trace],
        task_ids: Option<&[usize]>,
        w: &Tensor<1>,
        capture: bool,
        trusted: bool,
        store_trace: bool,
    ) -> Result<Forward> {
        if !trusted {
            for t in traces {
                t.check()?;
            }
        }
        ensure(
            traces.iter().all(|t| t.schema == self.schema),
            "lane count or schema mismatch",
        )?;
        self.forward_with_tasks(
            &traces.iter().map(|t| &t.state).collect::<Vec<_>>(),
            &[],
            task_ids,
            Selection::Recorded(traces, capture),
            w,
            trusted,
            store_trace,
        )
    }
    pub fn evaluate(&self, trace: &Trace) -> Result<Trace> {
        ensure(trace.schema == self.schema, "lane count or schema mismatch")?;
        // Validate recorded choices before either inference backend indexes the support.
        trace.check()?;
        let (mut traces, _) = self.infer_with_tasks(
            &[&trace.state],
            &[],
            None,
            Selection::Recorded(&[trace], false),
            true,
            true,
        )?;
        Ok(traces.remove(0))
    }
    pub fn evaluate_batch(&self, traces: &[Trace]) -> Result<Vec<Trace>> {
        Ok(self
            .replay(
                &traces.iter().collect::<Vec<_>>(),
                &vec_on(&self.params, &infer_device()),
                false,
                true,
            )?
            .traces)
    }
}

impl Optim {
    pub fn validate(self) -> Result<()> {
        ensure(
            self.lr.is_finite()
                && self.lr > 0.
                && self.max_grad.is_finite()
                && self.max_grad > 0.
                && self.entropy.is_finite()
                && self.entropy >= 0.
                && self.critic.is_finite()
                && self.critic >= 0.
                && self.weight_decay.is_finite()
                && self.weight_decay >= 0.
                && self.l2_init.is_finite()
                && self.l2_init >= 0.
                && self.logit_l2.is_finite()
                && self.logit_l2 >= 0.
                && self.clip.is_none_or(|x| x > 0. && x < 1.),
            "invalid optimizer configuration",
        )
    }
}
struct Row<'a> {
    behavior: &'a Trace,
    target: Option<Target>,
    score: Option<(f64, Option<usize>)>,
    weight: f64,
    task: usize,
}
struct Objective {
    stats: Stats,
    grads: Vec<f64>,
    shared_critic: Vec<f64>,
    value_samples: Vec<(f64, f64)>,
    by_head: std::collections::BTreeMap<u16, HeadStats>,
}
#[derive(Default)]
struct Moments {
    n: usize,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn add(&mut self, value: f64) {
        let d = value - self.mean;
        self.n += 1;
        self.mean += d / self.n as f64;
        self.m2 += d * (value - self.mean);
    }
}
fn norm(g: &[f64]) -> f64 {
    g.iter().map(|x| x * x).sum::<f64>().sqrt()
}
/// Loss and derivative wrt one *joint* log likelihood.
pub fn clip_terms(ratio: f64, adv: f64, clip: Option<f64>) -> (f64, f64, bool) {
    let bound = if let Some(c) = clip {
        ratio.clamp(1. - c, 1. + c)
    } else {
        ratio
    };
    let clipped = bound * adv < ratio * adv;
    (
        -(ratio * adv).min(bound * adv),
        if clipped { 0. } else { -ratio * adv },
        ratio != bound,
    )
}
impl Objective {
    fn empty(param_len: usize, shared_len: usize) -> Self {
        Self {
            stats: Stats {
                ratio_min: f64::INFINITY,
                ..Stats::default()
            },
            grads: vec![0.; param_len],
            shared_critic: vec![0.; shared_len],
            value_samples: vec![],
            by_head: Default::default(),
        }
    }
    fn merge(&mut self, other: Self) {
        self.stats.loss += other.stats.loss;
        self.stats.nll += other.stats.nll;
        self.stats.value_error += other.stats.value_error;
        self.stats.approx_kl += other.stats.approx_kl;
        self.stats.ratio_min = self.stats.ratio_min.min(other.stats.ratio_min);
        self.stats.ratio_max = self.stats.ratio_max.max(other.stats.ratio_max);
        self.stats.clipped += other.stats.clipped;
        self.stats.suppressed += other.stats.suppressed;
        for (dst, x) in self.grads.iter_mut().zip(other.grads) {
            *dst += x;
        }
        for (dst, x) in self.shared_critic.iter_mut().zip(other.shared_critic) {
            *dst += x;
        }
        self.value_samples.extend(other.value_samples);
        for (head, h) in other.by_head {
            let entry = self.by_head.entry(head).or_insert_with(|| HeadStats {
                head,
                ..HeadStats::default()
            });
            entry.n += h.n;
            entry.correct += h.correct;
            entry.nll += h.nll;
            entry.entropy += h.entropy;
            entry.relative_entropy += h.relative_entropy;
            entry.kl += h.kl;
            entry.selected_prob += h.selected_prob;
            entry.score_grad += h.score_grad;
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn accumulate(
        &mut self,
        model: &Model,
        rows: &[Row<'_>],
        opt: Optim,
        head_entropy: Option<&HeadEntropy>,
        grad_mask: GradMask,
        trusted: bool,
    ) -> Result<()> {
        let layout = model.layout()?;
        if let Some(rel) = &layout.relational
            && model.uses_fast_rel(&layout)
        {
            return fast_rel::accumulate(
                self,
                model,
                &layout,
                rel,
                rows,
                opt,
                head_entropy,
                grad_mask,
                trusted,
            );
        }
        self.accumulate_burn(model, &layout, rows, opt, head_entropy, grad_mask, trusted)
    }
    #[allow(clippy::too_many_arguments)]
    fn accumulate_burn(
        &mut self,
        model: &Model,
        layout: &Layout,
        rows: &[Row<'_>],
        opt: Optim,
        head_entropy: Option<&HeadEntropy>,
        grad_mask: GradMask,
        trusted: bool,
    ) -> Result<()> {
        let (priors, gain) = model.prior_heads();
        let w = vector(&model.params).require_grad();
        let task_ids: Option<Vec<usize>> = model
            .popart
            .is_some()
            .then(|| rows.iter().map(|r| r.task).collect());
        let capture_logits = opt.logit_l2 > 0. && grad_mask.entropy;
        let evaluated = model.replay_with_tasks(
            &rows.iter().map(|r| r.behavior).collect::<Vec<_>>(),
            task_ids.as_deref(),
            &w,
            capture_logits,
            trusted,
            false,
        )?;
        let raw_vals = if model.popart.is_some() {
            Some(to_vec(evaluated.values.clone())?)
        } else {
            None
        };
        let mut dvalues = Vec::with_capacity(rows.len());
        let mut stages = vec![vec![]; evaluated.stages.len()];
        let stats = &mut self.stats;
        for (row_idx, (r, new)) in rows.iter().zip(&evaluated.traces).enumerate() {
            let old = r.behavior;
            let log_ratio = new.log_prob - old.log_prob;
            let ratio = log_ratio.exp();
            ensure(ratio.is_finite(), "nonfinite probability ratio")?;
            stats.ratio_min = stats.ratio_min.min(ratio);
            stats.ratio_max = stats.ratio_max.max(ratio);
            stats.nll -= new.log_prob;
            stats.approx_kl += ratio - 1. - log_ratio;
            let rw = r.weight;
            let (dlog, dvalue) = if let Some((weight, _)) = r.score {
                (weight * rw, 0.)
            } else if let Some(target) = &r.target {
                let (actor, dlog_raw, outside) = clip_terms(ratio, target.advantage, opt.clip);
                let unnorm_err = new.value - target.target;
                self.value_samples.push((target.target, unnorm_err));
                stats.clipped += f64::from(outside);
                stats.suppressed += f64::from(outside && dlog_raw == 0. && target.advantage != 0.);
                stats.value_error += unnorm_err * unnorm_err;
                let norm_err = if let (Some(pa), Some(rv)) = (&model.popart, &raw_vals) {
                    f64::from(rv[row_idx]) - pa.normalize(r.task, target.target)
                } else {
                    unnorm_err
                };
                stats.loss += rw * (actor + 0.5 * opt.critic * norm_err * norm_err);
                (
                    if grad_mask.actor_ppo {
                        dlog_raw * rw
                    } else {
                        0.
                    },
                    if grad_mask.critic {
                        opt.critic * norm_err * rw
                    } else {
                        0.
                    },
                )
            } else {
                stats.loss -= rw * new.log_prob;
                (if grad_mask.actor_ppo { -rw } else { 0. }, 0.)
            };
            dvalues.push(dvalue as f32);
            for (k, c) in new.choices.iter().enumerate() {
                let orig = &old.choices[k];
                let grad = &mut stages[k];
                if orig.candidates.len() == 1
                    || r.score.and_then(|x| x.1).is_some_and(|depth| depth != k)
                {
                    grad.resize(grad.len() + orig.candidates.len(), 0.);
                    continue;
                }
                let head = orig.candidates[0].token.head;
                let h = self.by_head.entry(head).or_insert_with(|| HeadStats {
                    head,
                    ..HeadStats::default()
                });
                h.n += 1;
                let p = &c.probabilities;
                let best = p
                    .iter()
                    .enumerate()
                    .fold(0, |m, (i, &v)| if v > p[m] { i } else { m });
                h.correct += usize::from(best == c.chosen);
                h.nll -= p[c.chosen].ln();
                h.selected_prob += p[c.chosen];
                let entropy = -p.iter().map(|x| x * x.ln()).sum::<f64>();
                h.entropy += entropy;
                h.relative_entropy += entropy / (p.len() as f64).ln();
                h.kl += orig
                    .probabilities
                    .iter()
                    .zip(p)
                    .map(|(x, y)| x * (x / y).ln())
                    .sum::<f64>();
                let ent_coef = if grad_mask.entropy {
                    head_entropy
                        .and_then(|m| m.get(&head).copied())
                        .unwrap_or(opt.entropy)
                } else {
                    0.
                };
                stats.loss -= rw * ent_coef * entropy;
                let logit_row = capture_logits.then(|| &evaluated.logits[row_idx][k]);
                let logit_mean =
                    logit_row.map_or(0., |lg| lg.iter().sum::<f64>() / lg.len() as f64);
                let offset_start = priors
                    .binary_search(&head)
                    .ok()
                    .map(|r| layout.offsets.start + r * layout.offsets.cols);
                for (j, &prob) in p.iter().enumerate() {
                    let score = dlog * (f64::from(j == c.chosen) - prob);
                    let regularizer = rw * ent_coef * prob * (prob.ln() + entropy);
                    let z_pen = if let Some(lg) = logit_row {
                        rw * opt.logit_l2 * (lg[j] - logit_mean)
                    } else {
                        0.
                    };
                    let ds = score + regularizer + z_pen;
                    h.score_grad += ds * ds;
                    if let Some(start) = offset_start {
                        for (dst, &x) in self.grads[start..]
                            .iter_mut()
                            .zip(&orig.candidates[j].features)
                        {
                            *dst += ds * f64::from(gain) * f64::from(x)
                        }
                    }
                    grad.push(ds as f32);
                }
            }
        }
        let mut vjp = (evaluated.values * vector(&dvalues)).sum();
        for (stage, grad) in evaluated.stages.into_iter().zip(stages) {
            ensure(stage.dims()[0] == grad.len(), "wrong active score count")?;
            vjp = vjp + (stage * vector(&grad)).sum();
        }
        let backward = vjp.backward();
        let dw = w
            .grad(&backward)
            .ok_or_else(|| Error::Numerical("missing parameter gradient".into()))?;
        for (g, x) in self.grads.iter_mut().zip(to_vec(dw)?) {
            *g += x as f64;
        }
        if !self.shared_critic.is_empty() && dvalues.iter().any(|&v| v != 0.) {
            let weights = vector(&model.params).require_grad();
            let states = rows.iter().map(|r| &r.behavior.state).collect::<Vec<_>>();
            let enc = model.encode(&states, layout, &weights, true)?;
            let values = if let Some(cols) = enc.value_cols {
                let n_tasks = cols.dims()[1];
                let dev = weights.device();
                let pick: Vec<i32> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i * n_tasks + r.task.min(n_tasks - 1)) as i32)
                    .collect();
                cols.reshape([rows.len() * n_tasks])
                    .select(0, indices_on(pick, &dev))
            } else {
                enc.value
            };
            let gv = (values * vector(&dvalues)).sum().backward();
            let dw = weights
                .grad(&gv)
                .ok_or_else(|| Error::Numerical("missing value gradient".into()))?;
            for (g, x) in self.shared_critic.iter_mut().zip(to_vec(dw)?) {
                *g += x as f64;
            }
        }
        Ok(())
    }
}
impl Model {
    fn differentiate(
        &self,
        rows: &[Row<'_>],
        denominator: usize,
        opt: Optim,
    ) -> Result<(Stats, Vec<f64>)> {
        let g =
            self.differentiate_parts_ext(rows, denominator, opt, None, GradMask::ALL, false, true)?;
        Ok((g.stats, g.total))
    }
    #[allow(clippy::too_many_arguments)]
    fn differentiate_parts_ext(
        &self,
        rows: &[Row<'_>],
        denominator: usize,
        opt: Optim,
        head_entropy: Option<&HeadEntropy>,
        grad_mask: GradMask,
        trusted: bool,
        split_shared: bool,
    ) -> Result<Gradients> {
        self.validate()?;
        opt.validate()?;
        if let Some(he) = head_entropy {
            ensure(
                he.values().all(|&v| v.is_finite() && v >= 0.),
                "invalid head entropy override",
            )?;
        }
        ensure(
            !rows.is_empty() && denominator > 0,
            "empty optimization batch",
        )?;
        let layout = self.layout()?;
        let counts = layout.counts;
        let shared_len = if split_shared { counts.shared } else { 0 };
        let block_size = if self.priors.is_some() {
            BLOCK * 4
        } else {
            BLOCK
        };
        let chunks: Vec<&[Row<'_>]> = rows.chunks(block_size).collect();
        let workers = worker_threads().min(chunks.len());
        let mut objective = Objective::empty(self.params.len(), shared_len);
        if workers > 1 && chunks.len() > 1 {
            let next = AtomicUsize::new(0);
            let slots: Vec<Mutex<Option<Result<Objective>>>> =
                (0..chunks.len()).map(|_| Mutex::new(None)).collect();
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= chunks.len() {
                                break;
                            }
                            let mut part = Objective::empty(self.params.len(), shared_len);
                            let res = part
                                .accumulate(
                                    self,
                                    chunks[idx],
                                    opt,
                                    head_entropy,
                                    grad_mask,
                                    trusted,
                                )
                                .map(|()| part);
                            *slots[idx].lock().expect("chunk lock poisoned") = Some(res);
                        }
                    });
                }
            });
            for slot in slots {
                let part = slot.into_inner().expect("chunk lock poisoned").unwrap()?;
                objective.merge(part);
            }
        } else {
            for block in chunks {
                objective.accumulate(self, block, opt, head_entropy, grad_mask, trusted)?;
            }
        }
        let Objective {
            mut stats,
            mut grads,
            shared_critic,
            value_samples,
            by_head,
        } = objective;
        let mut target_variation = Moments::default();
        let mut residual_variation = Moments::default();
        for (target, error) in value_samples {
            target_variation.add(target);
            residual_variation.add(error);
        }
        for g in &mut grads {
            *g /= denominator as f64
        }
        stats.loss /= denominator as f64;
        let decisions = rows.len() as f64;
        stats.nll /= decisions;
        stats.approx_kl /= decisions;
        stats.value_error /= decisions;
        stats.clipped /= decisions;
        stats.suppressed /= decisions;
        stats.grad_norm = norm(&grads);
        stats.actor_grad = norm(&grads[counts.total - counts.actor..]);
        stats.critic_grad = norm(&grads[counts.shared..counts.shared + counts.critic]);
        stats.shared_grad = norm(&grads[..counts.shared]);
        if !shared_critic.is_empty() {
            stats.shared_critic_grad = norm(&shared_critic) / denominator as f64;
            stats.shared_actor_grad = grads
                .iter()
                .zip(&shared_critic)
                .map(|(total, critic)| (total - critic / denominator as f64).powi(2))
                .sum::<f64>()
                .sqrt();
        }
        if target_variation.m2 > 0. {
            stats.explained_variance = Some(1. - residual_variation.m2 / target_variation.m2);
        }
        for mut h in by_head.into_values() {
            h.nll /= h.n as f64;
            h.entropy /= h.n as f64;
            h.relative_entropy /= h.n as f64;
            h.kl /= h.n as f64;
            h.selected_prob /= h.n as f64;
            h.score_grad = h.score_grad.sqrt() / denominator as f64;
            if let Ok(index) = self.prior_heads().0.binary_search(&h.head) {
                for m in [layout.residual_heads, layout.offsets] {
                    let start = m.start + index * m.cols;
                    h.prior_grad = h.prior_grad.hypot(norm(&grads[start..start + m.cols]));
                }
            }
            stats.heads.push(h);
        }
        ensure(
            stats.loss.is_finite() && stats.grad_norm.is_finite() && stats.approx_kl.is_finite(),
            "nonfinite loss or gradient",
        )?;
        Ok(Gradients::new(
            stats,
            grads,
            shared_critic,
            counts,
            denominator,
        ))
    }
    fn update(&mut self, result: (Stats, Vec<f64>), opt: Optim) -> Result<Stats> {
        let (stats, g) = result;
        self.apply_gradient(&g, opt, Groups::default())?;
        Ok(stats)
    }
    /// Per-example joint NLL and its gradient in flat parameter order.
    pub fn nll_gradient(&self, examples: &[Trace]) -> Result<(Stats, Vec<f64>)> {
        let rows = examples
            .iter()
            .map(|t| Row {
                behavior: t,
                target: None,
                score: None,
                weight: 1.,
                task: 0,
            })
            .collect::<Vec<_>>();
        self.differentiate(&rows, rows.len(), Optim::default())
    }
    /// One supervised minibatch. Pass only fully observed paths.
    pub fn bc(&mut self, examples: &[Trace], optim: Optim) -> Result<Stats> {
        let rows = examples
            .iter()
            .map(|t| Row {
                behavior: t,
                target: None,
                score: None,
                weight: 1.,
                task: 0,
            })
            .collect::<Vec<_>>();
        self.update(self.differentiate(&rows, rows.len(), optim)?, optim)
    }
    /// Weighted supervised policy distillation (e.g. search visit-count or
    /// advantage-weighted targets). Weights are normalized to average `1.0`
    /// so `optim.lr` remains scale-consistent with [`Model::bc`].
    pub fn distill(&mut self, examples: &[Trace], weights: &[f64], optim: Optim) -> Result<Stats> {
        ensure(
            !examples.is_empty() && examples.len() == weights.len(),
            "distill requires equal non-empty examples and weights",
        )?;
        let sum: f64 = weights.iter().copied().sum();
        ensure(
            sum.is_finite() && sum > 0. && weights.iter().all(|&w| w.is_finite() && w >= 0.),
            "distill weights must be finite, non-negative, and sum > 0",
        )?;
        let scale = examples.len() as f64 / sum;
        let rows = examples
            .iter()
            .zip(weights)
            .filter(|(_, w)| **w > 0.)
            .map(|(t, &w)| Row {
                behavior: t,
                target: None,
                score: None,
                weight: w * scale,
                task: 0,
            })
            .collect::<Vec<_>>();
        self.update(self.differentiate(&rows, examples.len(), optim)?, optim)
    }
    /// Sum over decisions in each lane, average over the supplied fixed
    /// number of episodes or fragments. A fragment bootstraps at its last step.
    pub fn ppo_gradient(
        &self,
        episodes: &[Vec<Transition>],
        gamma: f64,
        lambda: f64,
        optim: Optim,
    ) -> Result<(Stats, Vec<f64>)> {
        let frozen = Frozen::new(episodes, gamma, lambda, optim.normalize)?;
        let all = (0..episodes.len()).collect::<Vec<_>>();
        let gradients = self.frozen_gradient(&frozen, &all, optim)?;
        Ok((gradients.stats, gradients.total))
    }
    /// One Adam step. Multiple epochs must reuse frozen transitions.
    pub fn ppo(
        &mut self,
        episodes: &[Vec<Transition>],
        gamma: f64,
        lambda: f64,
        optim: Optim,
    ) -> Result<Stats> {
        self.update(self.ppo_gradient(episodes, gamma, lambda, optim)?, optim)
    }
}

/// Step independent lanes once. No automatic reset: the caller records the
/// factual receipt and decides whether to restart. Errors leave lanes and RNGs
/// unchanged. Clones are temporary and do not enter the rollout.
pub fn collect<E: Environment + Clone>(
    model: &Model,
    lanes: &mut [E],
    rngs: &mut [u64],
    greedy: bool,
) -> Result<Vec<Transition>> {
    let mut streams = rngs.to_vec();
    let mut pending = lanes.to_vec();
    let states = lanes.iter().map(|lane| lane.observe()).collect::<Vec<_>>();
    let traces = model.sample_batch(&states, lanes, &mut streams, greedy)?;
    let mut steps = Vec::with_capacity(traces.len());
    for (lane, trace) in pending.iter_mut().zip(traces) {
        let Receipt {
            reward,
            terminated,
            truncated,
        } = trace.execute(lane)?;
        reward.validate()?;
        ensure(!(terminated && truncated), "ambiguous boundary")?;
        let next_value = if terminated {
            0.
        } else {
            model.value(&lane.observe())?
        };
        steps.push(Transition {
            trace,
            reward,
            terminated,
            truncated,
            training: None,
            next_value,
        });
    }
    rngs.copy_from_slice(&streams);
    lanes.swap_with_slice(&mut pending);
    Ok(steps)
}
