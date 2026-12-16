//! Permutation-equivariant relational encoder: global-to-entity FiLM conditioning,
//! Pre-LN multi-head self-attention + SiLU FFN Transformer blocks over
//! `[global_token, entities...]`, and LayerNorm + SiLU autoregressive scoring.
use super::*;
use burn::tensor::activation::silu;

#[derive(Clone, Copy)]
pub(super) struct Block {
    pub ln1: Mat,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub ln2: Mat,
    pub ff1: Mat,
    pub ff2: Mat,
}

#[derive(Clone, Copy)]
pub(super) struct LatentBlock {
    pub ln_e: Mat,
    pub ln_g: Mat,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wg_out: Mat,
    pub wrq: Mat,
    pub wrk: Mat,
    pub we_out: Mat,
    pub film: Mat,
    pub ln_ff: Mat,
    pub ff1: Mat,
    pub ff2: Mat,
}

#[derive(Clone)]
pub(super) struct RelationalLayout {
    pub ln_e: Mat,
    pub ln_g: Mat,
    pub film: Mat,
    pub blocks: Vec<Block>,
    pub latent_blocks: Vec<LatentBlock>,
    pub ln_out: Mat,
    pub ln_ctx: Mat,
    pub critic_hidden: Mat,
    pub ln_k: Mat,
    pub ln_q: Mat,
    pub ln_rec: Mat,
}

pub(super) fn layer_norm(x: Tensor<2>, gb: Mat, w: &Tensor<1>) -> Tensor<2> {
    let [_, d] = x.dims();
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powi_scalar(2).mean_dim(1);
    let normed = centered / (var + 1e-5_f32).sqrt();
    let params = gb.get(w);
    let gamma = params.clone().narrow(0, 0, 1).reshape([1, d]);
    let beta = params.narrow(0, 1, 1).reshape([1, d]);
    normed * gamma + beta
}

/// Affine transform where the last row of `m` holds the bias vector.
pub(super) fn linear(x: Tensor<2>, m: Mat, w: &Tensor<1>) -> Tensor<2> {
    let in_dim = m.rows - 1;
    let out_dim = m.cols;
    let mat = m.get(w);
    let weight = mat.clone().narrow(0, 0, in_dim);
    let bias = mat.narrow(0, in_dim, 1).reshape([1, out_dim]);
    x.matmul(weight) + bias
}

pub(super) fn init_ln_scale(params: &mut [f32], m: Mat, gamma: f32) {
    debug_assert_eq!(m.rows, 2);
    let d = m.cols;
    params[m.start..m.start + d].fill(gamma);
    params[m.start + d..m.start + 2 * d].fill(0.);
}

pub(super) fn init_ln(params: &mut [f32], m: Mat) {
    init_ln_scale(params, m, 1.);
}

pub(super) fn init_linear(params: &mut [f32], m: Mat, seed: &mut u64, scale: f64) {
    let in_dim = m.rows - 1;
    let out_dim = m.cols;
    let bound = scale * (6. / (in_dim + out_dim) as f64).sqrt();
    for x in &mut params[m.start..m.start + in_dim * out_dim] {
        *x = ((random(seed) * 2. - 1.) * bound) as f32;
    }
    params[m.start + in_dim * out_dim..m.start + m.rows * m.cols].fill(0.);
}

impl Model {
    pub(super) fn encode_relational(
        &self,
        states: &[&State],
        l: &Layout,
        rel: &RelationalLayout,
        w: &Tensor<1>,
        trusted: bool,
    ) -> Result<Encoded> {
        let dev = w.device();
        let b = states.len();
        let n = self.network;
        let s = &self.schema;
        let width = n.width;
        let kinds = s.kinds;
        let d_attn = n.attention;
        let n_heads = n.attn_heads;
        let rows = 1 + states.iter().map(|x| x.entities.len()).max().unwrap_or(0);
        let slots_per_lane = (rows - 1).max(1);
        let stride = s.entity + kinds;
        ensure(
            b > 0
                && b.saturating_mul(rows)
                    .saturating_mul(stride.max(rows).max(width).max(d_attn))
                    <= 64_000_000,
            "invalid entity batch size",
        )?;

        let mut global = Vec::with_capacity(b * s.global);
        let mut data = vec![0.; b * slots_per_lane * stride];
        let mut counts = vec![0.; b * kinds];
        let mut valid_entity = vec![0.; b * slots_per_lane];
        let mut entity_denom = vec![1.; b];
        let mut attn_mask = vec![-1e9; b * rows];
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
            attn_mask[lane * rows] = 0.;
            for (j, e) in entities.iter().enumerate() {
                index.push((e.key, (lane * rows + 1 + j) as i32));
                let at = (lane * slots_per_lane + j) * stride;
                data[at..at + s.entity].copy_from_slice(&e.features);
                data[at + s.entity + e.kind] = 1.;
                sizes[e.kind] += 1;
                valid_entity[lane * slots_per_lane + j] = 1.;
                attn_mask[lane * rows + 1 + j] = 0.;
            }
            entity_denom[lane] = (entities.len().max(1)) as f32;
            for (k, &size) in sizes.iter().enumerate() {
                if size > 0 {
                    counts[lane * kinds + k] = (size as f32).ln_1p();
                }
            }
            slots.push(index);
        }

        // Embed global state and entities with LayerNorm.
        let g_lin = if s.global == 0 {
            let bias = l.global.get(w).narrow(0, 0, 1).reshape([1, width]);
            filled_on(b, width, 0., &dev) + bias
        } else {
            linear(matrix_on_device(global, b, s.global, &dev), l.global, w)
        };
        let g0 = silu(layer_norm(g_lin, rel.ln_g, w));

        let mut h = if rows == 1 {
            g0.clone()
        } else {
            let e_raw = layer_norm(
                linear(
                    matrix_on_device(data, b * slots_per_lane, stride, &dev),
                    l.inputs,
                    w,
                ),
                rel.ln_e,
                w,
            )
            .reshape([b, slots_per_lane, width]);

            // Global-to-entity FiLM conditioning (bounded strictly positive scale).
            let film = linear(g0.clone(), rel.film, w);
            let gamma = film
                .clone()
                .narrow(1, 0, width)
                .tanh()
                .mul_scalar(0.5)
                .add_scalar(1.0)
                .reshape([b, 1, width]);
            let beta = film
                .narrow(1, width, width)
                .tanh()
                .mul_scalar(0.5)
                .reshape([b, 1, width]);
            let e_cond = e_raw * gamma + beta;
            Tensor::cat(vec![g0.clone().reshape([b, 1, width]), e_cond], 1)
                .reshape([b * rows, width])
        };

        // Pre-LN multi-head self-attention + SiLU FFN Transformer blocks (O(N^2)),
        // or O(N*K) global-conditioned induced-slot cross-attention blocks (Encoder::Latent).
        if !rel.latent_blocks.is_empty() && rows > 1 {
            let k_slots = n.attn_heads;
            let d_slot = n.attention;
            let inv_sqrt_d = 1.0 / (d_slot as f32).sqrt();
            let tokens = h.reshape([b, rows, width]);
            let mut g = tokens.clone().narrow(1, 0, 1).reshape([b, width]);
            let mut h_e = tokens
                .narrow(1, 1, slots_per_lane)
                .reshape([b * slots_per_lane, width]);
            let mut ent_mask = Vec::with_capacity(b * slots_per_lane);
            for lane in 0..b {
                ent_mask.extend_from_slice(&attn_mask[lane * rows + 1..(lane + 1) * rows]);
            }
            let mask_3d =
                matrix_on_device(ent_mask, b, slots_per_lane, &dev).reshape([b, 1, slots_per_lane]);
            let has_ent = matrix_on_device(
                states
                    .iter()
                    .map(|st| if st.entities.is_empty() { 0. } else { 1. })
                    .collect(),
                b,
                1,
                &dev,
            )
            .reshape([b, 1, 1]);
            for blk in &rel.latent_blocks {
                let u_e = layer_norm(h_e.clone(), blk.ln_e, w);
                let u_g = layer_norm(g.clone(), blk.ln_g, w);
                let q_slots = linear(u_g, blk.wq, w).reshape([b, k_slots, d_slot]);
                let k_e = u_e
                    .clone()
                    .matmul(blk.wk.get(w))
                    .reshape([b, slots_per_lane, d_slot]);
                let v_e = u_e
                    .clone()
                    .matmul(blk.wv.get(w))
                    .reshape([b, slots_per_lane, d_slot]);
                let attn_in = softmax(
                    q_slots.matmul(k_e.swap_dims(1, 2)).mul_scalar(inv_sqrt_d) + mask_3d.clone(),
                    2,
                );
                let z = attn_in.matmul(v_e) * has_ent.clone(); // [b, k_slots, d_slot]
                g = g + linear(z.clone().reshape([b, k_slots * d_slot]), blk.wg_out, w);

                let q_e = u_e
                    .matmul(blk.wrq.get(w))
                    .reshape([b, slots_per_lane, d_slot]);
                let k_z = z
                    .clone()
                    .reshape([b * k_slots, d_slot])
                    .matmul(blk.wrk.get(w))
                    .reshape([b, k_slots, d_slot]);
                let attn_out = softmax(q_e.matmul(k_z.swap_dims(1, 2)).mul_scalar(inv_sqrt_d), 2);
                let e_msg = linear(
                    attn_out.matmul(z).reshape([b * slots_per_lane, d_slot]),
                    blk.we_out,
                    w,
                )
                .reshape([b, slots_per_lane, width]);

                let film = linear(silu(g.clone()), blk.film, w);
                let gamma = film
                    .clone()
                    .narrow(1, 0, width)
                    .tanh()
                    .mul_scalar(0.5)
                    .add_scalar(1.0)
                    .reshape([b, 1, width]);
                let beta = film
                    .narrow(1, width, width)
                    .tanh()
                    .mul_scalar(0.5)
                    .reshape([b, 1, width]);
                h_e = h_e + (e_msg * gamma + beta).reshape([b * slots_per_lane, width]);

                let u_e2 = layer_norm(h_e.clone(), blk.ln_ff, w);
                h_e = h_e + linear(silu(linear(u_e2, blk.ff1, w)), blk.ff2, w);
            }
            h = Tensor::cat(
                vec![
                    g.reshape([b, 1, width]),
                    h_e.reshape([b, slots_per_lane, width]),
                ],
                1,
            )
            .reshape([b * rows, width]);
        } else if !rel.blocks.is_empty() {
            let d_k = d_attn / n_heads;
            let mask_4d = matrix_on_device(attn_mask, b, rows, &dev).reshape([b, 1, 1, rows]);
            let inv_sqrt_dk = 1.0 / (d_k as f32).sqrt();
            for blk in &rel.blocks {
                let u = layer_norm(h.clone(), blk.ln1, w);
                let q = u
                    .clone()
                    .matmul(blk.wq.get(w))
                    .reshape([b, rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let k = u
                    .clone()
                    .matmul(blk.wk.get(w))
                    .reshape([b, rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let v = u
                    .matmul(blk.wv.get(w))
                    .reshape([b, rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(inv_sqrt_dk) + mask_4d.clone();
                let attn = softmax(scores, 3)
                    .matmul(v)
                    .swap_dims(1, 2)
                    .reshape([b * rows, d_attn]);
                h = h + linear(attn, blk.wo, w);

                let u2 = layer_norm(h.clone(), blk.ln2, w);
                let ff = linear(silu(linear(u2, blk.ff1, w)), blk.ff2, w);
                h = h + ff;
            }
        }

        let all = layer_norm(h, rel.ln_out, w);
        let tokens = all.clone().reshape([b, rows, width]);
        let h_global = tokens.clone().narrow(1, 0, 1).reshape([b, width]);
        let mean_entities = if rows == 1 {
            filled_on(b, width, 0., &dev)
        } else {
            let e_tokens = tokens.narrow(1, 1, slots_per_lane);
            let vm = matrix_on_device(valid_entity, b * slots_per_lane, 1, &dev).reshape([
                b,
                slots_per_lane,
                1,
            ]);
            let denom = matrix_on_device(entity_denom, b, 1, &dev);
            (e_tokens * vm).sum_dim(1).reshape([b, width]) / denom
        };

        let context = silu(layer_norm(
            linear(
                Tensor::cat(
                    vec![
                        h_global,
                        g0,
                        mean_entities,
                        matrix_on_device(counts, b, kinds, &dev),
                    ],
                    1,
                ),
                l.fusion,
                w,
            ),
            rel.ln_ctx,
            w,
        ));

        let v_hidden = silu(linear(context.clone(), rel.critic_hidden, w));
        let value = linear(v_hidden, l.critic, w).reshape([b]);

        Ok(Encoded {
            global: context,
            entities: Tensor::cat(vec![all, filled_on(1, width, 0., &dev)], 0),
            value,
            slots,
        })
    }
}
