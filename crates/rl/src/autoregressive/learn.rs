use super::*;
mod evidence;
pub use evidence::*;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Encoder {
    #[default]
    Pooled,
    Attention,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Pooling {
    #[default]
    Mean,
    SqrtCount,
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Network {
    pub encoder: Encoder,
    pub width: usize,
    pub depth: usize,
    pub pooling: Pooling,
    pub attention: usize,
    pub head: usize,
}
impl Default for Network {
    fn default() -> Self {
        Self {
            encoder: Encoder::Pooled,
            width: 12,
            depth: 1,
            pooling: Pooling::Mean,
            attention: 8,
            head: 12,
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
        }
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
    nn::{matrix, to_vec, vector},
};
use burn::tensor::{Int, Tensor, TensorData, activation::softmax};
const ALGORITHM: &str = "autoregressive-actor-critic/v1";
const BLOCK: usize = 32;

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
    fusion: Mat,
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
    fn new(s: &Schema, n: Network, priors: Option<&PriorHeads>) -> Result<Self> {
        s.validate()?;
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
        ensure(
            [n.width, n.head, n.attention]
                .iter()
                .all(|d| (1..=1024).contains(d))
                && n.depth <= 64,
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
        let inputs = add(s.entity + s.kinds, w);
        let global = add(s.global + 1, w);
        let residual = (0..n.depth).map(|_| add(w, w)).collect();
        let attention = (n.encoder == Encoder::Attention)
            .then(|| [add(w, n.attention), add(w, n.attention), add(w, w)]);
        let fusion = add((s.kinds + 1) * (w + 1), h);
        let critic = add(h + 1, 1);
        let keys = add(s.candidate + w + s.heads, h);
        let query = add(s.heads, h);
        let recurrence = add(h, h);
        // Suffix only. Opting in cannot consume the common initialization stream.
        let residual_heads = add(prior_rows, h);
        let offsets = add(prior_rows, s.candidate);
        ensure(end <= 16_000_000, "parameter count exceeds limit")?;
        let counts = Counts {
            shared: critic.start,
            critic: h + 1,
            actor: end - keys.start,
            total: end,
        };
        Ok(Self {
            inputs,
            global,
            residual,
            attention,
            fusion,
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
    slots: Vec<std::collections::BTreeMap<u64, i32>>,
}
fn indices(v: Vec<i32>) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [n]), &crate::nn::device())
}
fn filled(rows: usize, cols: usize, v: f32) -> Tensor<2> {
    matrix(vec![v; rows * cols], rows, cols)
}
impl Model {
    pub fn new(schema: Schema, network: Network, seed: u64) -> Result<Self> {
        let layout = Layout::new(&schema, network, None)?;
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
        })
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
        ensure(
            self.version == VERSION
                && [self.params.len(), self.m.len(), self.v.len()] == [total; 3]
                && self.params.iter().all(|x| x.is_finite())
                && self.m.iter().all(|x| x.is_finite())
                && self.v.iter().all(|x| x.is_finite() && *x >= 0.),
            "malformed network or optimizer checkpoint",
        )
    }
    fn encode(&self, states: &[&State], l: &Layout, w: &Tensor<1>) -> Result<Encoded> {
        let mut encoded = self.encode_once(states, l, w)?;
        if self.separate {
            let actor = Tensor::cat(
                vec![
                    w.clone().narrow(0, l.duplicate, l.critic.start),
                    w.clone()
                        .narrow(0, l.critic.start, l.duplicate - l.critic.start),
                ],
                0,
            );
            let original = encoded.value;
            encoded = self.encode_once(states, l, &actor)?;
            encoded.value = original;
        }
        Ok(encoded)
    }
    fn encode_once(&self, states: &[&State], l: &Layout, w: &Tensor<1>) -> Result<Encoded> {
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
        let mut slots = vec![];
        for (lane, state) in states.iter().enumerate() {
            state.validate(s)?;
            let mut index = std::collections::BTreeMap::new();
            let mut entities = state.entities.iter().collect::<Vec<_>>();
            entities.sort_unstable_by_key(|e| e.key);
            let mut sizes = vec![0usize; kinds];
            global.extend_from_slice(&state.global);
            global.push(1.);
            mask[lane * rows] = 0.;
            for (j, e) in entities.iter().enumerate() {
                index.insert(e.key, (lane * rows + 1 + j) as i32);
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
        let x = matrix(global, b, l.global.rows)
            .matmul(l.global.get(w))
            .reshape([b, 1, width]);
        let mut all = if rows == 1 {
            x
        } else {
            let inputs = matrix(data, b * slots_per_lane, stride)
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
            let probs = softmax(logits + matrix(mask, b, rows).reshape([b, 1, rows]), 2);
            let update = probs.matmul(project(v)).reshape([b * rows, width]);
            all = (all + update).tanh();
        }
        let entities = all.clone().reshape([b, rows, width]);
        let pool = matrix(pooling, b * kinds, rows)
            .reshape([b, kinds, rows])
            .matmul(entities.clone())
            .reshape([b, kinds * width]);
        let context = Tensor::cat(
            vec![
                entities.narrow(1, 0, 1).reshape([b, width]),
                pool,
                matrix(counts, b, kinds + 1),
            ],
            1,
        )
        .matmul(l.fusion.get(w))
        .tanh();
        let value = Tensor::cat(vec![context.clone(), filled(b, 1, 1.)], 1)
            .matmul(l.critic.get(w))
            .reshape([b]);
        Ok(Encoded {
            global: context,
            entities: Tensor::cat(vec![all, filled(1, width, 0.)], 0),
            value,
            slots,
        })
    }
    pub fn value(&self, state: &State) -> Result<f64> {
        let layout = self.layout()?;
        ensure(
            layout.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        Ok(self
            .encode(&[state], &layout, &vector(&self.params))?
            .value
            .into_scalar::<f32>() as f64)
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
                && next.separate == self.separate,
            "incompatible checkpoint binding",
        )?;
        *self = next;
        Ok(())
    }
}

struct Recorded<'a>(&'a Trace);
impl Provider for Recorded<'_> {
    fn schema(&self) -> Schema {
        self.0.schema.clone()
    }
    fn revision(&self) -> u64 {
        self.0.revision
    }
    fn next(&self, prefix: &[Token]) -> Result<Support> {
        if prefix.len() > self.0.choices.len()
            || prefix
                .iter()
                .zip(&self.0.choices)
                .any(|(t, c)| c.candidates[c.chosen].token != *t)
        {
            return Err(Error::Action("prefix absent from recorded path".into()));
        }
        Ok(self
            .0
            .choices
            .get(prefix.len())
            .map_or(Support::Complete, |c| Support::More(c.candidates.clone())))
    }
}
enum Selection<'a> {
    Greedy,
    Draw(&'a mut [u64]),
    Force(&'a [Vec<Token>], bool),
}
impl Model {
    /// One decision per independent lane. At each depth only active candidates
    /// are packed. Finished samples contribute no rows or gradient at later depths.
    fn forward(
        &self,
        states: &[&State],
        providers: &[&dyn Provider],
        mut selection: Selection<'_>,
        w: &Tensor<1>,
    ) -> Result<Forward> {
        let b = states.len();
        ensure(
            b == providers.len() && providers.iter().all(|p| p.schema() == self.schema),
            "lane count or schema mismatch",
        )?;
        let l = self.layout()?;
        ensure(
            l.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        let encoded = self.encode(states, &l, w)?;
        let values = to_vec(encoded.value.clone())?;
        let mut traces = providers
            .iter()
            .enumerate()
            .map(|(i, p)| Trace {
                schema: self.schema.clone(),
                revision: p.revision(),
                state: states[i].clone(),
                choices: vec![],
                log_prob: 0.,
                value: values[i] as f64,
            })
            .collect::<Vec<_>>();
        let mut stages = vec![];
        let mut logits = vec![vec![]; b];
        let mut paths = vec![vec![]; b];
        let mut alive = vec![true; b];
        let mut hidden = encoded.global.clone();
        let stride = self.schema.candidate + self.schema.heads;
        for depth in 0..=self.schema.max_len {
            let mut supports = vec![vec![]; b];
            let mut owners = vec![];
            let mut pointers = vec![];
            let mut heads = vec![0; b];
            let mut features = vec![];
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
                    Support::Terminal => return Err(Error::Action(format!("terminal lane {i}"))),
                    Support::More(mut candidates) => {
                        ensure(depth < self.schema.max_len, "action exceeded schema bound")?;
                        check_support(&self.schema, states[i], &candidates)?;
                        candidates.sort_unstable_by_key(|c| c.token);
                        heads[i] = i32::from(candidates[0].token.head);
                        for c in &candidates {
                            owners.push(i as i32);
                            pointers.push(match c.token.value {
                                Value::Entity(k) => encoded.slots[i][&k],
                                _ => (encoded.entities.dims()[0] - 1) as i32,
                            });
                            features.extend_from_slice(&c.features);
                            let start = features.len();
                            features.resize(start + self.schema.heads, 0.);
                            features[start + c.token.head as usize] = 1.;
                        }
                        supports[i] = candidates;
                    }
                }
            }
            let total = owners.len();
            if total == 0 {
                break;
            }
            let inputs = Tensor::cat(
                vec![
                    matrix(features, total, stride),
                    encoded.entities.clone().select(0, indices(pointers)),
                ],
                1,
            );
            let keys = inputs.clone().matmul(l.keys.get(w)).tanh();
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
            let mut query = (hidden.clone() + l.query.get(w).select(0, indices(heads))).tanh();
            if residual_rows.iter().any(|&r| (r as usize) < priors.len()) {
                let scales = Tensor::cat(
                    vec![
                        l.residual_heads.get(w) * gain,
                        filled(1, self.network.head, 1.),
                    ],
                    0,
                );
                query = query * scales.select(0, indices(residual_rows.clone()));
            }
            let instances = indices(owners);
            let query = query.select(0, instances.clone());
            let scores = (query * keys.clone()).sum_dim(1).reshape([total])
                / (self.network.head as f32).sqrt();
            let scores = if self.context.is_some() || self.direct.is_some() {
                let prefix =
                    Tensor::cat(vec![hidden.clone(), filled(b, 1, 1.)], 1).select(0, instances);
                let mut out = scores;
                for (cfg, mat, replace) in [
                    (&self.direct, l.direct, true),
                    (&self.context, l.context, false),
                ] {
                    if let Some(p) = cfg {
                        let mask = supports
                            .iter()
                            .flatten()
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
                            let m = vector(&mask);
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
                    .zip(&candidates)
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
                if matches!(selection, Selection::Force(_, true)) {
                    logits[i].push(probabilities.clone());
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
                    ensure(*x > 0., "categorical probability underflow")?;
                }
                let chosen = match &mut selection {
                    Selection::Greedy => best,
                    Selection::Draw(rng) => {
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
                };
                paths[i].push(candidates[chosen].token);
                selected[i] = (offset + chosen) as i32;
                offset += n;
                traces[i].log_prob += probabilities[chosen].ln();
                traces[i].choices.push(Choice {
                    candidates,
                    chosen,
                    probabilities,
                });
            }
            hidden = (hidden.matmul(l.recurrence.get(w)) * 0.5
                + encoded.global.clone()
                + keys.select(0, indices(selected)))
            .tanh();
        }
        for (p, t) in providers.iter().zip(&traces) {
            ensure(
                t.revision == p.revision() && t.value.is_finite(),
                "observation changed or nonfinite value",
            )?;
        }
        Ok(Forward {
            values: encoded.value,
            stages,
            logits,
            traces,
        })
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
        let out = self.forward(
            &states.iter().collect::<Vec<_>>(),
            &providers
                .iter()
                .map(|p| p as &dyn Provider)
                .collect::<Vec<_>>(),
            selection,
            &vector(&self.params),
        )?;
        rngs.copy_from_slice(&pending);
        Ok(out.traces)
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
        Ok(self
            .forward(
                &[state],
                &[provider],
                Selection::Force(&[path.to_vec()], false),
                &vector(&self.params),
            )?
            .traces
            .remove(0))
    }
    fn replay(&self, traces: &[&Trace], w: &Tensor<1>) -> Result<Forward> {
        self.replay_with_scores(traces, w, false)
    }
    fn replay_with_scores(
        &self,
        traces: &[&Trace],
        w: &Tensor<1>,
        capture: bool,
    ) -> Result<Forward> {
        for t in traces {
            t.check()?;
        }
        let records = traces.iter().map(|&t| Recorded(t)).collect::<Vec<_>>();
        self.forward(
            &traces.iter().map(|t| &t.state).collect::<Vec<_>>(),
            &records
                .iter()
                .map(|r| r as &dyn Provider)
                .collect::<Vec<_>>(),
            Selection::Force(
                &traces.iter().map(|t| t.tokens()).collect::<Vec<_>>(),
                capture,
            ),
            w,
        )
    }
    pub fn evaluate(&self, trace: &Trace) -> Result<Trace> {
        Ok(self
            .replay(&[trace], &vector(&self.params))?
            .traces
            .remove(0))
    }
    pub fn evaluate_batch(&self, traces: &[Trace]) -> Result<Vec<Trace>> {
        Ok(self
            .replay(&traces.iter().collect::<Vec<_>>(), &vector(&self.params))?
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
                && self.clip.is_none_or(|x| x > 0. && x < 1.),
            "invalid optimizer configuration",
        )
    }
}
struct Row<'a> {
    behavior: &'a Trace,
    target: Option<Target>,
    score: Option<(f64, Option<usize>)>,
}
struct Objective {
    stats: Stats,
    grads: Vec<f64>,
    shared_critic: Vec<f64>,
    target_variation: Moments,
    residual_variation: Moments,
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
    fn accumulate(&mut self, model: &Model, rows: &[Row<'_>], opt: Optim) -> Result<()> {
        let layout = model.layout()?;
        let (priors, gain) = model.prior_heads();
        let w = vector(&model.params).require_grad();
        let evaluated = model.replay(&rows.iter().map(|r| r.behavior).collect::<Vec<_>>(), &w)?;
        let mut dvalues = vec![];
        let mut stages = vec![vec![]; evaluated.stages.len()];
        let stats = &mut self.stats;
        for (r, new) in rows.iter().zip(&evaluated.traces) {
            let old = r.behavior;
            let log_ratio = new.log_prob - old.log_prob;
            let ratio = log_ratio.exp();
            ensure(ratio.is_finite(), "nonfinite probability ratio")?;
            stats.ratio_min = stats.ratio_min.min(ratio);
            stats.ratio_max = stats.ratio_max.max(ratio);
            stats.nll -= new.log_prob;
            stats.approx_kl += ratio - 1. - log_ratio;
            let (dlog, dvalue) = if let Some((weight, _)) = r.score {
                (weight, 0.)
            } else if let Some(target) = &r.target {
                let (actor, dlog, outside) = clip_terms(ratio, target.advantage, opt.clip);
                let error = new.value - target.target;
                self.target_variation.add(target.target);
                self.residual_variation.add(error);
                stats.clipped += f64::from(outside);
                stats.suppressed += f64::from(outside && dlog == 0. && target.advantage != 0.);
                stats.value_error += error * error;
                stats.loss += actor + 0.5 * opt.critic * error * error;
                (dlog, opt.critic * error)
            } else {
                stats.loss -= new.log_prob;
                (-1., 0.)
            };
            dvalues.push(dvalue as f32);
            for (k, c) in new.choices.iter().enumerate() {
                let grad = &mut stages[k];
                if c.candidates.len() == 1
                    || r.score.and_then(|x| x.1).is_some_and(|depth| depth != k)
                {
                    grad.resize(grad.len() + c.candidates.len(), 0.);
                    continue;
                }
                let head = c.candidates[0].token.head;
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
                // At a recorded prefix this is exact conditional KL. Averaging over
                // recorded prefixes estimates a quantity under the behavior law.
                h.kl += old.choices[k]
                    .probabilities
                    .iter()
                    .zip(p)
                    .map(|(x, y)| x * (x / y).ln())
                    .sum::<f64>();
                stats.loss -= opt.entropy * entropy;
                let offset_start = priors
                    .binary_search(&head)
                    .ok()
                    .map(|r| layout.offsets.start + r * layout.offsets.cols);
                for (j, &prob) in p.iter().enumerate() {
                    let score = dlog * (f64::from(j == c.chosen) - prob);
                    let regularizer = opt.entropy * prob * (prob.ln() + entropy);
                    let ds = score + regularizer;
                    h.score_grad += ds * ds;
                    if let Some(start) = offset_start {
                        for (dst, &x) in self.grads[start..]
                            .iter_mut()
                            .zip(&c.candidates[j].features)
                        {
                            *dst += ds * f64::from(gain) * f64::from(x)
                        }
                    }
                    grad.push(ds as f32);
                }
            }
        }
        // Chain the explicit f64 cotangents through the entire Burn graph. No
        // surrogate based on individual token ratios ever enters this reduction.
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
        // A separate value-only VJP partitions the shared norm. It never
        // enters the optimizer or reevaluates any action support.
        if !self.shared_critic.is_empty() && dvalues.iter().any(|&v| v != 0.) {
            let weights = vector(&model.params).require_grad();
            let states = rows.iter().map(|r| &r.behavior.state).collect::<Vec<_>>();
            let values = model.encode(&states, &layout, &weights)?.value;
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
        let g = self.differentiate_parts(rows, denominator, opt)?;
        Ok((g.stats, g.total))
    }
    fn differentiate_parts(
        &self,
        rows: &[Row<'_>],
        denominator: usize,
        opt: Optim,
    ) -> Result<Gradients> {
        self.validate()?;
        opt.validate()?;
        ensure(
            !rows.is_empty() && denominator > 0,
            "empty optimization batch",
        )?;
        let layout = self.layout()?;
        let counts = layout.counts;
        let mut objective = Objective {
            stats: Stats {
                ratio_min: f64::INFINITY,
                ..Stats::default()
            },
            grads: vec![0.; self.params.len()],
            shared_critic: vec![0.; counts.shared],
            target_variation: Moments::default(),
            residual_variation: Moments::default(),
            by_head: Default::default(),
        };
        // Keep the historical partition for unmodified models. A larger
        // microbatch amortizes graph construction on short, ragged paths.
        let block_size = if self.priors.is_some() {
            BLOCK * 4
        } else {
            BLOCK
        };
        for block in rows.chunks(block_size) {
            objective.accumulate(self, block, opt)?;
        }
        let Objective {
            mut stats,
            mut grads,
            shared_critic,
            target_variation,
            residual_variation,
            by_head,
        } = objective;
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
        stats.shared_critic_grad = norm(&shared_critic) / denominator as f64;
        stats.shared_actor_grad = grads
            .iter()
            .zip(&shared_critic)
            .map(|(total, critic)| (total - critic / denominator as f64).powi(2))
            .sum::<f64>()
            .sqrt();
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
            })
            .collect::<Vec<_>>();
        self.update(self.differentiate(&rows, rows.len(), optim)?, optim)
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
