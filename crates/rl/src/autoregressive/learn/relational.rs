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
    pub spatial_bias: Option<Mat>,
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
    pub critic_extra: Vec<(Mat, Mat)>,
    pub ln_k: Mat,
    pub ln_q: Mat,
    pub ln_rec: Mat,
    pub spatial_pair: Option<Mat>,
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

fn is_passive(mask: u64, kind: usize) -> bool {
    kind < 64 && ((mask >> kind) & 1) == 1
}

/// Pairwise geometric features `[dx, dy, |dx|+|dy|, exp(-6 * (|dx|+|dy|))]`
/// laid out as `[b * qn * kn, 4]`. Pairs involving `None` positions are zero.
fn pairwise_spatial(
    q_pos: &[Option<[f32; 2]>],
    k_pos: &[Option<[f32; 2]>],
    b: usize,
    qn: usize,
    kn: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; b * qn * kn * 4];
    for lane in 0..b {
        for i in 0..qn {
            let Some(qp) = q_pos[lane * qn + i] else {
                continue;
            };
            let base_i = (lane * qn + i) * kn;
            for j in 0..kn {
                let Some(kp) = k_pos[lane * kn + j] else {
                    continue;
                };
                let dx = qp[0] - kp[0];
                let dy = qp[1] - kp[1];
                let d = dx.abs() + dy.abs();
                let at = (base_i + j) * 4;
                out[at] = dx;
                out[at + 1] = dy;
                out[at + 2] = d;
                out[at + 3] = (-6.0 * d).exp();
            }
        }
    }
    out
}

fn spatial_bias_tensor(
    feats: &Tensor<2>,
    mat: Mat,
    w: &Tensor<1>,
    b: usize,
    qn: usize,
    kn: usize,
    n_heads: usize,
) -> Tensor<4> {
    // [b * qn * kn, 4] @ [4, n_heads] -> [b, qn, kn, n_heads] -> [b, n_heads, qn, kn]
    feats
        .clone()
        .matmul(mat.get(w))
        .reshape([b, qn, kn, n_heads])
        .swap_dims(2, 3)
        .swap_dims(1, 2)
}

impl Model {
    pub(super) fn critic_hidden_from_ctx(
        &self,
        ctx: &Tensor<2>,
        rel: &RelationalLayout,
        w: &Tensor<1>,
    ) -> Tensor<2> {
        let mut vh = silu(linear(ctx.clone(), rel.critic_hidden, w));
        for &(ln, lin) in &rel.critic_extra {
            vh = vh.clone() + linear(silu(layer_norm(vh, ln, w)), lin, w);
        }
        vh
    }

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
        let split_passive = n.passive_kind_mask != 0 && !rel.blocks.is_empty();
        let (a_entities, p_entities, rows) = if split_passive {
            let max_a = states
                .iter()
                .map(|x| {
                    x.entities
                        .iter()
                        .filter(|e| !is_passive(n.passive_kind_mask, e.kind))
                        .count()
                })
                .max()
                .unwrap_or(0);
            let max_p = states
                .iter()
                .map(|x| {
                    x.entities
                        .iter()
                        .filter(|e| is_passive(n.passive_kind_mask, e.kind))
                        .count()
                })
                .max()
                .unwrap_or(0);
            (max_a, max_p, 1 + max_a + max_p)
        } else {
            let max_e = states.iter().map(|x| x.entities.len()).max().unwrap_or(0);
            (max_e, 0, 1 + max_e)
        };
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
        let mut kind_pool = if n.pool_by_kind {
            vec![0.; b * kinds * rows]
        } else {
            vec![]
        };
        let mut attn_mask = vec![-1e9; b * rows];
        let mut positions = if n.spatial_cols.is_some() {
            vec![None; b * rows + 1]
        } else {
            vec![]
        };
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
            for e in &entities {
                sizes[e.kind] += 1;
            }
            let mut a_cur = 0usize;
            let mut p_cur = 0usize;
            for (j, e) in entities.iter().enumerate() {
                let slot_j = if split_passive {
                    if is_passive(n.passive_kind_mask, e.kind) {
                        let pos = a_entities + p_cur;
                        p_cur += 1;
                        pos
                    } else {
                        let pos = a_cur;
                        a_cur += 1;
                        pos
                    }
                } else {
                    j
                };
                let row_in_lane = 1 + slot_j;
                let flat_row = lane * rows + row_in_lane;
                index.push((e.key, flat_row as i32));
                let at = (lane * slots_per_lane + slot_j) * stride;
                data[at..at + s.entity].copy_from_slice(&e.features);
                data[at + s.entity + e.kind] = 1.;
                valid_entity[lane * slots_per_lane + slot_j] = 1.;
                attn_mask[flat_row] = 0.;
                if let Some([cx, cy]) = n.spatial_cols {
                    positions[flat_row] = Some([e.features[cx], e.features[cy]]);
                }
                if n.pool_by_kind {
                    kind_pool[(lane * kinds + e.kind) * rows + row_in_lane] =
                        1. / sizes[e.kind] as f32;
                }
            }
            if split_passive {
                index.sort_unstable_by_key(|&(k, _)| k);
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
        } else if !rel.blocks.is_empty() && split_passive && p_entities > 0 {
            let a_rows = 1 + a_entities;
            let p_rows = p_entities;
            let d_k = d_attn / n_heads;
            let inv_sqrt_dk = 1.0 / (d_k as f32).sqrt();
            let tokens = h.reshape([b, rows, width]);
            let mut h_a = tokens
                .clone()
                .narrow(1, 0, a_rows)
                .reshape([b * a_rows, width]);
            let mut h_p = tokens
                .narrow(1, a_rows, p_rows)
                .reshape([b * p_rows, width]);
            let mut a_mask = Vec::with_capacity(b * a_rows);
            for lane in 0..b {
                a_mask.extend_from_slice(&attn_mask[lane * rows..lane * rows + a_rows]);
            }
            let mask_a = matrix_on_device(a_mask, b, a_rows, &dev).reshape([b, 1, 1, a_rows]);
            let (sp_aa, sp_pa) = if n.spatial_cols.is_some() {
                let mut a_pos = Vec::with_capacity(b * a_rows);
                let mut p_pos = Vec::with_capacity(b * p_rows);
                for lane in 0..b {
                    a_pos.extend_from_slice(&positions[lane * rows..lane * rows + a_rows]);
                    p_pos.extend_from_slice(
                        &positions[lane * rows + a_rows..lane * rows + a_rows + p_rows],
                    );
                }
                let aa = matrix_on_device(
                    pairwise_spatial(&a_pos, &a_pos, b, a_rows, a_rows),
                    b * a_rows * a_rows,
                    4,
                    &dev,
                );
                let pa = matrix_on_device(
                    pairwise_spatial(&p_pos, &a_pos, b, p_rows, a_rows),
                    b * p_rows * a_rows,
                    4,
                    &dev,
                );
                (Some(aa), Some(pa))
            } else {
                (None, None)
            };
            for blk in &rel.blocks {
                let u_a = layer_norm(h_a.clone(), blk.ln1, w);
                let k_a = u_a
                    .clone()
                    .matmul(blk.wk.get(w))
                    .reshape([b, a_rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let v_a = u_a
                    .clone()
                    .matmul(blk.wv.get(w))
                    .reshape([b, a_rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let q_a = u_a
                    .matmul(blk.wq.get(w))
                    .reshape([b, a_rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let mut s_aa = q_a
                    .matmul(k_a.clone().swap_dims(2, 3))
                    .mul_scalar(inv_sqrt_dk)
                    + mask_a.clone();
                if let (Some(sb), Some(sf)) = (blk.spatial_bias, &sp_aa) {
                    s_aa = s_aa + spatial_bias_tensor(sf, sb, w, b, a_rows, a_rows, n_heads);
                }
                let out_a = softmax(s_aa, 3)
                    .matmul(v_a.clone())
                    .swap_dims(1, 2)
                    .reshape([b * a_rows, d_attn]);
                h_a = h_a + linear(out_a, blk.wo, w);
                let u_a2 = layer_norm(h_a.clone(), blk.ln2, w);
                h_a = h_a + linear(silu(linear(u_a2, blk.ff1, w)), blk.ff2, w);

                // Passive entities cross-attend into `[global, active...]` without polluting them.
                let u_p = layer_norm(h_p.clone(), blk.ln1, w);
                let q_p = u_p
                    .matmul(blk.wq.get(w))
                    .reshape([b, p_rows, n_heads, d_k])
                    .swap_dims(1, 2);
                let mut s_pa =
                    q_p.matmul(k_a.swap_dims(2, 3)).mul_scalar(inv_sqrt_dk) + mask_a.clone();
                if let (Some(sb), Some(sf)) = (blk.spatial_bias, &sp_pa) {
                    s_pa = s_pa + spatial_bias_tensor(sf, sb, w, b, p_rows, a_rows, n_heads);
                }
                let out_p = softmax(s_pa, 3)
                    .matmul(v_a)
                    .swap_dims(1, 2)
                    .reshape([b * p_rows, d_attn]);
                h_p = h_p + linear(out_p, blk.wo, w);
                let u_p2 = layer_norm(h_p.clone(), blk.ln2, w);
                h_p = h_p + linear(silu(linear(u_p2, blk.ff1, w)), blk.ff2, w);
            }
            h = Tensor::cat(
                vec![
                    h_a.reshape([b, a_rows, width]),
                    h_p.reshape([b, p_rows, width]),
                ],
                1,
            )
            .reshape([b * rows, width]);
        } else if !rel.blocks.is_empty() {
            let d_k = d_attn / n_heads;
            let mask_4d = matrix_on_device(attn_mask, b, rows, &dev).reshape([b, 1, 1, rows]);
            let inv_sqrt_dk = 1.0 / (d_k as f32).sqrt();
            let sp_all = n.spatial_cols.map(|_| {
                matrix_on_device(
                    pairwise_spatial(
                        &positions[..b * rows],
                        &positions[..b * rows],
                        b,
                        rows,
                        rows,
                    ),
                    b * rows * rows,
                    4,
                    &dev,
                )
            });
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
                let mut scores =
                    q.matmul(k.swap_dims(2, 3)).mul_scalar(inv_sqrt_dk) + mask_4d.clone();
                if let (Some(sb), Some(sf)) = (blk.spatial_bias, &sp_all) {
                    scores = scores + spatial_bias_tensor(sf, sb, w, b, rows, rows, n_heads);
                }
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
        let pooled = if n.pool_by_kind {
            matrix_on_device(kind_pool, b * kinds, rows, &dev)
                .reshape([b, kinds, rows])
                .matmul(tokens)
                .reshape([b, kinds * width])
        } else if rows == 1 {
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
                        pooled,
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

        let v_hidden = self.critic_hidden_from_ctx(&context, rel, w);
        let value_raw = linear(v_hidden, l.critic, w);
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
            positions,
        })
    }
}
