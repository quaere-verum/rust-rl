//! Exact pure-Rust CPU forward and backward engine for `Encoder::Relational`
//! when `depth == 0` (no Transformer/Latent blocks), `separate == false`,
//! `spatial_cols == None`, and `direct == None` (supports `context_heads`).
//!
//! Eliminates Burn autodiff tape allocations, entity padding, and dead-lane
//! recurrence while matching the reference Burn `Flex` implementation to
//! floating-point rounding (`~1e-5` on `f32` parameters and gradients).
#![allow(clippy::needless_range_loop)]
use super::{relational::RelationalLayout, *};
use std::cell::RefCell;

const LN_EPS: f32 = 1e-5;

/// Reusable scratch buffers to keep per-chunk allocations at zero during PPO.
#[derive(Default)]
struct Scratch {
    g_xhat: Vec<f32>,
    g_inv: Vec<f32>,
    g_ln: Vec<f32>,
    g0: Vec<f32>,
    film_t0: Vec<f32>,
    film_t1: Vec<f32>,
    e_xhat: Vec<f32>,
    e_inv: Vec<f32>,
    e_out_xhat: Vec<f32>,
    e_out_inv: Vec<f32>,
    e_all: Vec<f32>,
    e_kind: Vec<usize>,
    e_orig: Vec<usize>,
    e_lane_off: Vec<usize>,
    slots: Vec<(u64, usize)>,
    hg_xhat: Vec<f32>,
    hg_inv: Vec<f32>,
    fusion_in: Vec<f32>,
    ctx_xhat: Vec<f32>,
    ctx_inv: Vec<f32>,
    ctx_ln: Vec<f32>,
    ctx: Vec<f32>,
    vh0_pre: Vec<f32>,
    vh0: Vec<f32>,
    // Optional critic_extra residual layers: (ln_xhat, ln_inv, silu_out, post)
    cx_xhat: Vec<f32>,
    cx_inv: Vec<f32>,
    cx_silu: Vec<f32>,
    cx_post: Vec<f32>,
    // Per-depth decode activations (only active lanes / candidates).
    depths: Vec<DepthCache>,
    // Backward workspace
    dw: Vec<f32>,
    dhidden: Vec<f32>,
    dhidden_next: Vec<f32>,
    dchosen_key: Vec<f32>,
    de_all: Vec<f32>,
    dctx: Vec<f32>,
    dfusion_in: Vec<f32>,
    dg0: Vec<f32>,
    dfilm: Vec<f32>,
    dvh: Vec<f32>,
    dtmp: Vec<f32>,
    dtmp2: Vec<f32>,
    kind_counts: Vec<usize>,
    // Infer-only scratch
    cur_hidden: Vec<f32>,
    next_hidden: Vec<f32>,
    key_buf: Vec<f32>,
    q_buf: Vec<f32>,
    // Lazy cached entity key projections (`e_all[ptr] @ keys_w[base_ent_row..]`)
    ent_key_proj: Vec<f32>,
    ent_key_ready: Vec<u32>,
    ent_key_stamp: u32,
    beam_probs: Vec<f64>,
    beam_cand_keys: Vec<f32>,
    beam_rec_in: Vec<f32>,
    beam_rec_out: Vec<f32>,
}

#[derive(Default)]
struct DepthCache {
    active_lanes: Vec<usize>,
    lane_heads: Vec<u16>,
    cand_off: Vec<usize>, // len = active_lanes.len() + 1
    cand_ent: Vec<usize>, // usize::MAX if non-entity
    cand_raw_idx: Vec<usize>,
    // Per active lane
    hidden_in: Vec<f32>,
    q_xhat: Vec<f32>,
    q_inv: Vec<f32>,
    q_ln: Vec<f32>,
    q_out: Vec<f32>,
    // Per candidate
    k_xhat: Vec<f32>,
    k_inv: Vec<f32>,
    k_out: Vec<f32>,
    scores: Vec<f32>,
    dscores: Vec<f32>,
    // Recurrence (only for active lanes that also exist at depth + 1)
    has_next: Vec<bool>,
    chosen_cand: Vec<usize>, // index into this depth's flat candidate arrays
    rec_pre: Vec<f32>,
    rec_silu: Vec<f32>,
    rec_xhat: Vec<f32>,
    rec_inv: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

impl Model {
    #[inline]
    pub(super) fn uses_fast_rel(&self, l: &Layout) -> bool {
        self.network.encoder == Encoder::Relational
            && !self.separate
            && self.network.spatial_cols.is_none()
            && self.direct.is_none()
            && l.relational
                .as_ref()
                .is_some_and(|r| r.blocks.is_empty() && r.latent_blocks.is_empty())
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn ln_fwd_inplace(buf: &mut [f32], gb: &[f32], xhat_out: &mut [f32], inv_out: &mut f32) {
    let d = buf.len();
    let inv_d = 1.0 / d as f32;
    let mut sum = 0.0_f32;
    for &v in buf.iter() {
        sum += v;
    }
    let mean = sum * inv_d;
    let mut var = 0.0_f32;
    for v in buf.iter_mut() {
        let c = *v - mean;
        *v = c;
        var += c * c;
    }
    let inv = 1.0 / (var * inv_d + LN_EPS).sqrt();
    *inv_out = inv;
    let gamma = &gb[..d];
    let beta = &gb[d..2 * d];
    for i in 0..d {
        let xh = buf[i] * inv;
        xhat_out[i] = xh;
        buf[i] = xh * gamma[i] + beta[i];
    }
}

#[inline]
fn ln_fwd_infer(buf: &mut [f32], gb: &[f32]) {
    let d = buf.len();
    let inv_d = 1.0 / d as f32;
    let mut sum = 0.0_f32;
    for &v in buf.iter() {
        sum += v;
    }
    let mean = sum * inv_d;
    let mut var = 0.0_f32;
    for v in buf.iter_mut() {
        let c = *v - mean;
        *v = c;
        var += c * c;
    }
    let inv = 1.0 / (var * inv_d + LN_EPS).sqrt();
    let gamma = &gb[..d];
    let beta = &gb[d..2 * d];
    for i in 0..d {
        buf[i] = buf[i] * inv * gamma[i] + beta[i];
    }
}

#[inline]
fn ln_bwd_inplace(dy: &mut [f32], xhat: &[f32], inv: f32, gb: &[f32], dgb: &mut [f32]) {
    let d = dy.len();
    let inv_d = 1.0 / d as f32;
    let gamma = &gb[..d];
    let (dgamma, dbeta) = dgb.split_at_mut(d);
    let mut sum_dxh = 0.0_f32;
    let mut sum_dxh_xh = 0.0_f32;
    for i in 0..d {
        let g = dy[i];
        let xh = xhat[i];
        dbeta[i] += g;
        dgamma[i] += g * xh;
        let dxh = g * gamma[i];
        dy[i] = dxh;
        sum_dxh += dxh;
        sum_dxh_xh += dxh * xh;
    }
    let m1 = sum_dxh * inv_d;
    let m2 = sum_dxh_xh * inv_d;
    for i in 0..d {
        dy[i] = inv * (dy[i] - m1 - xhat[i] * m2);
    }
}

#[inline]
fn linear_row_add_dense(x: &[f32], w: &[f32], n: usize, out: &mut [f32]) {
    let out = &mut out[..n];
    for (p, &av) in x.iter().enumerate() {
        let brow = &w[p * n..p * n + n];
        for (ov, &bv) in out.iter_mut().zip(brow) {
            *ov += av * bv;
        }
    }
}

#[inline]
fn linear_row(x: &[f32], mat: Mat, params: &[f32], out: &mut [f32], sparse: bool) {
    let k = mat.rows - 1;
    let n = mat.cols;
    let w = &params[mat.start..mat.start + mat.rows * n];
    out.copy_from_slice(&w[k * n..(k + 1) * n]);
    if sparse {
        for (p, &av) in x.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let brow = &w[p * n..(p + 1) * n];
            for (ov, &bv) in out.iter_mut().zip(brow) {
                *ov += av * bv;
            }
        }
    } else {
        linear_row_add_dense(x, w, n, out);
    }
}

#[inline]
fn linear_row_bwd_w(x: &[f32], dy: &[f32], mat: Mat, dw: &mut [f32], sparse: bool) {
    let k = mat.rows - 1;
    let n = mat.cols;
    let dmat = &mut dw[mat.start..mat.start + mat.rows * n];
    let db = &mut dmat[k * n..(k + 1) * n];
    for (bv, &yv) in db.iter_mut().zip(dy) {
        *bv += yv;
    }
    if sparse {
        for (p, &av) in x.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let drow = &mut dmat[p * n..(p + 1) * n];
            for (dv, &yv) in drow.iter_mut().zip(dy) {
                *dv += av * yv;
            }
        }
    } else {
        for (p, &av) in x.iter().enumerate() {
            let drow = &mut dmat[p * n..(p + 1) * n];
            for (dv, &yv) in drow.iter_mut().zip(dy) {
                *dv += av * yv;
            }
        }
    }
}

#[inline]
fn linear_row_bwd_x_add(dy: &[f32], mat: Mat, params: &[f32], dx: &mut [f32], rows: usize) {
    let n = mat.cols;
    let w = &params[mat.start..mat.start + mat.rows * n];
    for (p, dxv) in dx.iter_mut().enumerate().take(rows) {
        let wrow = &w[p * n..(p + 1) * n];
        let mut acc = 0.0_f32;
        for (&yv, &wv) in dy.iter().zip(wrow) {
            acc += yv * wv;
        }
        *dxv += acc;
    }
}

#[inline]
fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s * scale;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// Fast entity-key validation without `HashSet` allocations.
fn fill_sorted_slots(
    state: &State,
    base: usize,
    out_slots: &mut Vec<(u64, usize)>,
    out_orig: &mut Vec<usize>,
) {
    let start = out_slots.len();
    let ents = &state.entities;
    let sorted = ents.windows(2).all(|p| p[0].key < p[1].key);
    if sorted {
        for (j, e) in ents.iter().enumerate() {
            out_slots.push((e.key, base + j));
            out_orig.push(j);
        }
    } else {
        let mut order: Vec<usize> = (0..ents.len()).collect();
        order.sort_unstable_by_key(|&j| ents[j].key);
        for (j, orig) in order.into_iter().enumerate() {
            out_slots.push((ents[orig].key, base + j));
            out_orig.push(orig);
        }
    }
    let _ = start;
}

#[inline]
fn lookup_entity(lane_slots: &[(u64, usize)], key: u64) -> Result<usize> {
    lane_slots
        .binary_search_by_key(&key, |&(k, _)| k)
        .map(|idx| lane_slots[idx].1)
        .map_err(|_| Error::Action("missing entity".into()))
}

/// Check candidate support when `!trusted`, using pre-sorted `lane_slots`
/// instead of `HashSet` and linear scans.
fn check_support_sorted(
    s: &Schema,
    lane_slots: &[(u64, usize)],
    candidates: &[Candidate],
) -> Result<()> {
    let first = candidates
        .first()
        .ok_or_else(|| Error::Action("empty live support".into()))?;
    ensure(
        usize::from(first.token.head) < s.heads,
        "invalid candidate head",
    )?;
    for c in candidates {
        ensure(
            c.token.head == first.token.head
                && c.features.len() == s.candidate
                && c.features.iter().all(|v| v.is_finite())
                && c.bias.abs() <= 100.,
            "invalid candidate, mixed head or bias",
        )?;
        if let Value::Entity(k) = c.token.value {
            ensure(
                lane_slots.binary_search_by_key(&k, |&(id, _)| id).is_ok(),
                "missing entity in candidate",
            )?;
        }
    }
    Ok(())
}

fn mat_slice(params: &[f32], m: Mat) -> &[f32] {
    &params[m.start..m.start + m.rows * m.cols]
}

fn mat_slice_mut(dw: &mut [f32], m: Mat) -> &mut [f32] {
    &mut dw[m.start..m.start + m.rows * m.cols]
}

/// Exact fast-path replacement for `Objective::accumulate` on `depth == 0`
/// `Encoder::Relational` models.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate(
    obj: &mut Objective,
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    rows: &[Row<'_>],
    opt: Optim,
    head_entropy: Option<&HeadEntropy>,
    grad_mask: GradMask,
    trusted: bool,
) -> Result<()> {
    let s = &model.schema;
    let p = &model.params;
    let b = rows.len();
    let w = model.network.width;
    let h = model.network.head;
    let kinds = s.kinds;
    let pool_by_kind = model.network.pool_by_kind;
    let cw = model.network.critic_width.unwrap_or(h);
    let n_extra = rel.critic_extra.len();
    let fusion_in_dim = l.fusion.rows - 1;
    let (priors, gain) = model.prior_heads();
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let capture_logits = opt.logit_l2 > 0. && grad_mask.entropy;
    let n_tasks = l.critic.cols;

    ensure(b > 0, "invalid entity batch size")?;
    ensure(
        rows.iter().all(|r| r.behavior.schema == *s),
        "lane count or schema mismatch",
    )?;
    if !trusted {
        for r in rows {
            r.behavior.check()?;
        }
    }

    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();

        // Count total entities and build sorted slot indices.
        sc.e_lane_off.clear();
        sc.e_lane_off.reserve(b + 1);
        sc.slots.clear();
        sc.e_orig.clear();
        sc.e_kind.clear();
        for r in rows {
            let base = sc.slots.len();
            sc.e_lane_off.push(base);
            let st = &r.behavior.state;
            let ents = &st.entities;
            if ents.windows(2).all(|pair| pair[0].key < pair[1].key) {
                for (j, e) in ents.iter().enumerate() {
                    sc.slots.push((e.key, base + j));
                    sc.e_orig.push(j);
                    sc.e_kind.push(e.kind);
                }
            } else {
                let mut order: Vec<usize> = (0..ents.len()).collect();
                order.sort_unstable_by_key(|&j| ents[j].key);
                for (j, orig) in order.into_iter().enumerate() {
                    sc.slots.push((ents[orig].key, base + j));
                    sc.e_orig.push(orig);
                    sc.e_kind.push(ents[orig].kind);
                }
            }
        }
        let total_e = sc.slots.len();
        sc.e_lane_off.push(total_e);

        // Resize forward activation buffers (zero alloc on steady state).
        sc.g_xhat.resize(b * w, 0.0);
        sc.g_inv.resize(b, 0.0);
        sc.g_ln.resize(b * w, 0.0);
        sc.g0.resize(b * w, 0.0);
        sc.film_t0.resize(b * w, 0.0);
        sc.film_t1.resize(b * w, 0.0);
        sc.e_xhat.resize(total_e * w, 0.0);
        sc.e_inv.resize(total_e, 0.0);
        sc.e_out_xhat.resize(total_e * w, 0.0);
        sc.e_out_inv.resize(total_e, 0.0);
        sc.e_all.resize(total_e * w, 0.0);
        sc.hg_xhat.resize(b * w, 0.0);
        sc.hg_inv.resize(b, 0.0);
        sc.fusion_in.clear();
        sc.fusion_in.resize(b * fusion_in_dim, 0.0);
        sc.ctx_xhat.resize(b * h, 0.0);
        sc.ctx_inv.resize(b, 0.0);
        sc.ctx_ln.resize(b * h, 0.0);
        sc.ctx.resize(b * h, 0.0);
        sc.vh0_pre.resize(b * cw, 0.0);
        sc.vh0.resize(b * cw, 0.0);
        sc.cx_xhat.resize(n_extra * b * cw, 0.0);
        sc.cx_inv.resize(n_extra * b, 0.0);
        sc.cx_silu.resize(n_extra * b * cw, 0.0);
        sc.cx_post.resize(n_extra * b * cw, 0.0);
        sc.kind_counts.resize(kinds, 0);
        sc.dtmp.resize((2 * w).max(cw).max(2 * h), 0.0);
        sc.dtmp2.resize((2 * w).max(cw).max(2 * h), 0.0);

        let inputs_w = mat_slice(p, l.inputs);
        let inputs_b = &inputs_w[(s.entity + kinds) * w..];
        let ln_g = mat_slice(p, rel.ln_g);
        let ln_e = mat_slice(p, rel.ln_e);
        let ln_out = mat_slice(p, rel.ln_out);
        let ln_ctx = mat_slice(p, rel.ln_ctx);
        let critic_w = mat_slice(p, l.critic);

        let mut raw_values = vec![0.0_f32; b];

        // ---- 1. Encoder + Critic forward ----
        let sc = &mut *sc;
        for lane in 0..b {
            let st = &rows[lane].behavior.state;
            let g_off = lane * w;
            let g_buf = &mut sc.g_ln[g_off..g_off + w];
            if s.global == 0 {
                let gb = mat_slice(p, l.global);
                g_buf.copy_from_slice(&gb[..w]);
            } else {
                linear_row(&st.global, l.global, p, g_buf, true);
            }
            ln_fwd_inplace(
                g_buf,
                ln_g,
                &mut sc.g_xhat[g_off..g_off + w],
                &mut sc.g_inv[lane],
            );
            for c in 0..w {
                sc.g0[g_off + c] = silu_f32(g_buf[c]);
            }

            let fin = &mut sc.fusion_in[lane * fusion_in_dim..(lane + 1) * fusion_in_dim];
            // h_global = LN(g0, ln_out)
            fin[..w].copy_from_slice(&sc.g0[g_off..g_off + w]);
            ln_fwd_inplace(
                &mut fin[..w],
                ln_out,
                &mut sc.hg_xhat[g_off..g_off + w],
                &mut sc.hg_inv[lane],
            );
            // g0 copy
            fin[w..2 * w].copy_from_slice(&sc.g0[g_off..g_off + w]);

            let e0 = sc.e_lane_off[lane];
            let e1 = sc.e_lane_off[lane + 1];
            let n_e = e1 - e0;
            sc.kind_counts.fill(0);
            if n_e > 0 {
                linear_row(
                    &sc.g0[g_off..g_off + w],
                    rel.film,
                    p,
                    &mut sc.dtmp[..2 * w],
                    false,
                );
                for c in 0..w {
                    sc.film_t0[g_off + c] = sc.dtmp[c].tanh();
                    sc.film_t1[g_off + c] = sc.dtmp[w + c].tanh();
                }
                let t0 = &sc.film_t0[g_off..g_off + w];
                let t1 = &sc.film_t1[g_off..g_off + w];
                for ei in e0..e1 {
                    let ent = &st.entities[sc.e_orig[ei]];
                    let kind = ent.kind;
                    sc.kind_counts[kind] += 1;
                    let eo = ei * w;
                    let eb = &mut sc.e_all[eo..eo + w];
                    eb.copy_from_slice(inputs_b);
                    let krow = &inputs_w[(s.entity + kind) * w..(s.entity + kind + 1) * w];
                    for (ov, &kv) in eb.iter_mut().zip(krow) {
                        *ov += kv;
                    }
                    for (col, &fv) in ent.features.iter().enumerate() {
                        if fv == 0.0 {
                            continue;
                        }
                        let wrow = &inputs_w[col * w..(col + 1) * w];
                        for (ov, &wv) in eb.iter_mut().zip(wrow) {
                            *ov += fv * wv;
                        }
                    }
                    ln_fwd_inplace(eb, ln_e, &mut sc.e_xhat[eo..eo + w], &mut sc.e_inv[ei]);
                    for c in 0..w {
                        eb[c] = eb[c] * (0.5 * t0[c] + 1.0) + 0.5 * t1[c];
                    }
                    ln_fwd_inplace(
                        eb,
                        ln_out,
                        &mut sc.e_out_xhat[eo..eo + w],
                        &mut sc.e_out_inv[ei],
                    );
                    let pool_slice = if pool_by_kind {
                        &mut fin[2 * w + kind * w..2 * w + (kind + 1) * w]
                    } else {
                        &mut fin[2 * w..3 * w]
                    };
                    for (pv, &ev) in pool_slice.iter_mut().zip(eb.iter()) {
                        *pv += ev;
                    }
                }
                if pool_by_kind {
                    for (k, &cnt) in sc.kind_counts.iter().enumerate() {
                        if cnt > 1 {
                            let inv_c = 1.0 / cnt as f32;
                            for pv in &mut fin[2 * w + k * w..2 * w + (k + 1) * w] {
                                *pv *= inv_c;
                            }
                        }
                    }
                } else {
                    let inv_c = 1.0 / n_e as f32;
                    for pv in &mut fin[2 * w..3 * w] {
                        *pv *= inv_c;
                    }
                }
            }
            let cnt_off = if pool_by_kind {
                2 * w + kinds * w
            } else {
                3 * w
            };
            for (k, &cnt) in sc.kind_counts.iter().enumerate() {
                if cnt > 0 {
                    fin[cnt_off + k] = (cnt as f32).ln_1p();
                }
            }

            // context = silu(LN(fusion_in @ W_fus + b_fus, ln_ctx))
            let ho = lane * h;
            let cln = &mut sc.ctx_ln[ho..ho + h];
            linear_row(fin, l.fusion, p, cln, false);
            ln_fwd_inplace(
                cln,
                ln_ctx,
                &mut sc.ctx_xhat[ho..ho + h],
                &mut sc.ctx_inv[lane],
            );
            for c in 0..h {
                sc.ctx[ho + c] = silu_f32(cln[c]);
            }

            // Critic MLP
            let co = lane * cw;
            linear_row(
                &sc.ctx[ho..ho + h],
                rel.critic_hidden,
                p,
                &mut sc.vh0_pre[co..co + cw],
                false,
            );
            for c in 0..cw {
                sc.vh0[co + c] = silu_f32(sc.vh0_pre[co + c]);
            }
            for (li, &(ln_m, lin_m)) in rel.critic_extra.iter().enumerate() {
                let lo = (li * b + lane) * cw;
                if li == 0 {
                    sc.dtmp[..cw].copy_from_slice(&sc.vh0[co..co + cw]);
                } else {
                    let po = ((li - 1) * b + lane) * cw;
                    sc.dtmp[..cw].copy_from_slice(&sc.cx_post[po..po + cw]);
                }
                ln_fwd_inplace(
                    &mut sc.dtmp[..cw],
                    mat_slice(p, ln_m),
                    &mut sc.cx_xhat[lo..lo + cw],
                    &mut sc.cx_inv[li * b + lane],
                );
                for c in 0..cw {
                    sc.cx_silu[lo + c] = silu_f32(sc.dtmp[c]);
                }
                linear_row(
                    &sc.cx_silu[lo..lo + cw],
                    lin_m,
                    p,
                    &mut sc.dtmp2[..cw],
                    false,
                );
                if li == 0 {
                    for c in 0..cw {
                        sc.cx_post[lo + c] = sc.vh0[co + c] + sc.dtmp2[c];
                    }
                } else {
                    let po = ((li - 1) * b + lane) * cw;
                    for c in 0..cw {
                        sc.cx_post[lo + c] = sc.cx_post[po + c] + sc.dtmp2[c];
                    }
                }
            }
            let vh_last = if n_extra == 0 {
                &sc.vh0[co..co + cw]
            } else {
                let lo = ((n_extra - 1) * b + lane) * cw;
                &sc.cx_post[lo..lo + cw]
            };
            let tk = if n_tasks > 1 {
                rows[lane].task.min(n_tasks - 1)
            } else {
                0
            };
            let mut val = critic_w[cw * n_tasks + tk];
            for (c, &vv) in vh_last.iter().enumerate() {
                val += vv * critic_w[c * n_tasks + tk];
            }
            ensure(val.is_finite(), "nonfinite value")?;
            raw_values[lane] = val;
        }

        // ---- 2. Autoregressive forward (live lanes only) ----
        let max_depth = rows
            .iter()
            .map(|r| r.behavior.choices.len())
            .max()
            .unwrap_or(0);
        if sc.depths.len() < max_depth {
            sc.depths.resize_with(max_depth, DepthCache::default);
        }
        sc.cur_hidden.resize(b * h, 0.0);
        sc.cur_hidden.copy_from_slice(&sc.ctx[..b * h]);
        sc.next_hidden.resize(b * h, 0.0);

        let keys_w = mat_slice(p, l.keys);
        let keys_k = l.keys.rows - 1;
        let keys_b = &keys_w[keys_k * h..];
        let ln_k = mat_slice(p, rel.ln_k);
        let ln_q = mat_slice(p, rel.ln_q);
        let ln_rec = mat_slice(p, rel.ln_rec);
        let query_w = mat_slice(p, l.query);

        let mut probs_all: Vec<Vec<Vec<f64>>> = vec![vec![]; b];
        let mut logits_all: Vec<Vec<Vec<f64>>> = if capture_logits {
            vec![vec![]; b]
        } else {
            vec![]
        };
        let mut new_logp = vec![0.0_f64; b];

        for depth in 0..max_depth {
            let dc = &mut sc.depths[depth];
            dc.active_lanes.clear();
            dc.lane_heads.clear();
            dc.cand_off.clear();
            dc.cand_ent.clear();
            dc.cand_raw_idx.clear();
            dc.hidden_in.clear();
            dc.q_xhat.clear();
            dc.q_inv.clear();
            dc.q_ln.clear();
            dc.q_out.clear();
            dc.k_xhat.clear();
            dc.k_inv.clear();
            dc.k_out.clear();
            dc.scores.clear();
            dc.has_next.clear();
            dc.chosen_cand.clear();
            dc.rec_pre.clear();
            dc.rec_silu.clear();
            dc.rec_xhat.clear();
            dc.rec_inv.clear();

            for (lane, row) in rows.iter().enumerate() {
                let Some(choice) = row.behavior.choices.get(depth) else {
                    continue;
                };
                let cands = &choice.candidates;
                let head = cands[0].token.head;
                dc.active_lanes.push(lane);
                dc.lane_heads.push(head);
                let c_start = dc.scores.len();
                dc.cand_off.push(c_start);

                let hid = &sc.cur_hidden[lane * h..(lane + 1) * h];
                dc.hidden_in.extend_from_slice(hid);

                // query = LN(hidden + W_q[head], ln_q) * prior_scale
                let qrow = &query_w[head as usize * h..(head as usize + 1) * h];
                sc.q_buf.resize(h, 0.0);
                for c in 0..h {
                    sc.q_buf[c] = hid[c] + qrow[c];
                }
                let q_base = dc.q_xhat.len();
                dc.q_xhat.resize(q_base + h, 0.0);
                let mut qinv = 0.0;
                ln_fwd_inplace(
                    &mut sc.q_buf[..h],
                    ln_q,
                    &mut dc.q_xhat[q_base..q_base + h],
                    &mut qinv,
                );
                dc.q_inv.push(qinv);
                dc.q_ln.extend_from_slice(&sc.q_buf[..h]);
                let prior_idx = priors.binary_search(&head).ok();
                if let Some(pr) = prior_idx {
                    let gs =
                        &p[l.residual_heads.start + pr * h..l.residual_heads.start + (pr + 1) * h];
                    for c in 0..h {
                        sc.q_buf[c] *= gs[c] * gain;
                    }
                }
                dc.q_out.extend_from_slice(&sc.q_buf[..h]);

                let offsets = prior_idx.map(|pr| {
                    let st = l.offsets.start + pr * l.offsets.cols;
                    &p[st..st + l.offsets.cols]
                });
                let lane_slots = &sc.slots[sc.e_lane_off[lane]..sc.e_lane_off[lane + 1]];
                let head_wrow = &keys_w
                    [(s.candidate + head as usize) * h..(s.candidate + head as usize + 1) * h];
                let mut probs = Vec::with_capacity(cands.len());
                let mut best = 0usize;
                sc.key_buf.resize(h, 0.0);
                for (j, cand) in cands.iter().enumerate() {
                    let kb = &mut sc.key_buf[..h];
                    kb.copy_from_slice(keys_b);
                    for (ov, &hv) in kb.iter_mut().zip(head_wrow) {
                        *ov += hv;
                    }
                    for (col, &fv) in cand.features.iter().enumerate() {
                        if fv == 0.0 {
                            continue;
                        }
                        let wrow = &keys_w[col * h..(col + 1) * h];
                        for (ov, &wv) in kb.iter_mut().zip(wrow) {
                            *ov += fv * wv;
                        }
                    }
                    let ent_ptr = match cand.token.value {
                        Value::Entity(k) => {
                            let ptr = lookup_entity(lane_slots, k)?;
                            let emb = &sc.e_all[ptr * w..(ptr + 1) * w];
                            let base_row = s.candidate + s.heads;
                            for (c, &ev) in emb.iter().enumerate() {
                                let wrow = &keys_w[(base_row + c) * h..(base_row + c + 1) * h];
                                for (ov, &wv) in kb.iter_mut().zip(wrow) {
                                    *ov += ev * wv;
                                }
                            }
                            ptr
                        }
                        _ => usize::MAX,
                    };
                    let k_base = dc.k_xhat.len();
                    dc.k_xhat.resize(k_base + h, 0.0);
                    let mut kinv = 0.0;
                    ln_fwd_inplace(kb, ln_k, &mut dc.k_xhat[k_base..k_base + h], &mut kinv);
                    dc.k_inv.push(kinv);
                    dc.k_out.extend_from_slice(kb);
                    dc.cand_ent.push(ent_ptr);
                    dc.cand_raw_idx.push(j);

                    let mut sc_val = dot_f32(&sc.q_buf[..h], kb) * inv_sqrt_h;
                    if let Some(ref ccfg) = model.context
                        && ccfg.heads.binary_search(&head).is_ok()
                    {
                        let cw_ctx = mat_slice(p, l.context);
                        let ccols = h + 1;
                        let mut acc = 0.0_f32;
                        let hrow = &cw_ctx[(s.candidate + head as usize) * ccols..];
                        acc += dot_f32(&hrow[..h], hid) + hrow[h];
                        for (col, &fv) in cand.features.iter().enumerate() {
                            if fv == 0.0 {
                                continue;
                            }
                            let crow = &cw_ctx[col * ccols..];
                            acc += fv * (dot_f32(&crow[..h], hid) + crow[h]);
                        }
                        if ent_ptr != usize::MAX {
                            let emb = &sc.e_all[ent_ptr * w..(ent_ptr + 1) * w];
                            let base_row = s.candidate + s.heads;
                            for (c, &ev) in emb.iter().enumerate() {
                                let crow = &cw_ctx[(base_row + c) * ccols..];
                                acc += ev * (dot_f32(&crow[..h], hid) + crow[h]);
                            }
                        }
                        sc_val += acc * ccfg.gain;
                    }
                    dc.scores.push(sc_val);
                    let adj = offsets.map_or(0.0_f64, |ws| {
                        f64::from(gain)
                            * ws.iter()
                                .zip(&cand.features)
                                .map(|(&a, &bv)| f64::from(a) * f64::from(bv))
                                .sum::<f64>()
                    });
                    let lv = f64::from(sc_val) + cand.bias + adj;
                    if lv > probs.get(best).copied().unwrap_or(f64::NEG_INFINITY) {
                        best = j;
                    }
                    probs.push(lv);
                }
                if capture_logits {
                    logits_all[lane].push(probs.clone());
                }
                let mx = probs[best];
                let mut sum = 0.0_f64;
                for x in &mut probs {
                    *x = (*x - mx).exp();
                    sum += *x;
                }
                ensure(sum.is_finite() && sum > 0.0, "nonfinite logits")?;
                for x in &mut probs {
                    *x /= sum;
                    ensure(*x > 0.0, "categorical probability underflow")?;
                }
                new_logp[lane] += probs[choice.chosen].ln();
                probs_all[lane].push(probs);

                let has_next = row.behavior.choices.len() > depth + 1;
                dc.has_next.push(has_next);
                let chosen_flat = c_start + choice.chosen;
                dc.chosen_cand.push(chosen_flat);
                if has_next {
                    let ckey = &dc.k_out[chosen_flat * h..(chosen_flat + 1) * h];
                    sc.dtmp[..h].copy_from_slice(hid);
                    sc.dtmp[h..2 * h].copy_from_slice(ckey);
                    linear_row(
                        &sc.dtmp[..2 * h],
                        l.recurrence,
                        p,
                        &mut sc.dtmp2[..h],
                        false,
                    );
                    dc.rec_pre.extend_from_slice(&sc.dtmp2[..h]);
                    for c in 0..h {
                        let sv = silu_f32(sc.dtmp2[c]);
                        dc.rec_silu.push(sv);
                        sc.dtmp2[c] = hid[c] + sv;
                    }
                    let r_base = dc.rec_xhat.len();
                    dc.rec_xhat.resize(r_base + h, 0.0);
                    let mut rinv = 0.0;
                    ln_fwd_inplace(
                        &mut sc.dtmp2[..h],
                        ln_rec,
                        &mut dc.rec_xhat[r_base..r_base + h],
                        &mut rinv,
                    );
                    dc.rec_inv.push(rinv);
                    sc.next_hidden[lane * h..(lane + 1) * h].copy_from_slice(&sc.dtmp2[..h]);
                } else {
                    dc.rec_pre.resize(dc.rec_pre.len() + h, 0.0);
                    dc.rec_silu.resize(dc.rec_silu.len() + h, 0.0);
                    dc.rec_xhat.resize(dc.rec_xhat.len() + h, 0.0);
                    dc.rec_inv.push(0.0);
                }
            }
            dc.cand_off.push(dc.scores.len());
            dc.dscores.clear();
            dc.dscores.resize(dc.scores.len(), 0.0);
            std::mem::swap(&mut sc.cur_hidden, &mut sc.next_hidden);
        }

        // ---- 3. PPO loss, stats, dvalues, dscores (exact f64) ----
        let mut dvalues = vec![0.0_f32; b];
        let mut any_dscore = false;
        let mut any_dvalue = false;
        for (lane, r) in rows.iter().enumerate() {
            let old = r.behavior;
            let log_ratio = new_logp[lane] - old.log_prob;
            let ratio = log_ratio.exp();
            ensure(ratio.is_finite(), "nonfinite probability ratio")?;
            obj.stats.ratio_min = obj.stats.ratio_min.min(ratio);
            obj.stats.ratio_max = obj.stats.ratio_max.max(ratio);
            obj.stats.nll -= new_logp[lane];
            obj.stats.approx_kl += ratio - 1.0 - log_ratio;
            let rw = r.weight;
            let (dlog, dvalue) = if let Some((weight, _)) = r.score {
                (weight * rw, 0.0)
            } else if let Some(target) = &r.target {
                let (actor, dlog_raw, outside) = clip_terms(ratio, target.advantage, opt.clip);
                let unnorm_val = model.unnorm_value(r.task, f64::from(raw_values[lane]));
                let unnorm_err = unnorm_val - target.target;
                obj.value_samples.push((target.target, unnorm_err));
                obj.stats.clipped += f64::from(outside);
                obj.stats.suppressed +=
                    f64::from(outside && dlog_raw == 0.0 && target.advantage != 0.0);
                obj.stats.value_error += unnorm_err * unnorm_err;
                let norm_err = if let Some(pa) = &model.popart {
                    f64::from(raw_values[lane]) - pa.normalize(r.task, target.target)
                } else {
                    unnorm_err
                };
                obj.stats.loss += rw * (actor + 0.5 * opt.critic * norm_err * norm_err);
                (
                    if grad_mask.actor_ppo {
                        dlog_raw * rw
                    } else {
                        0.0
                    },
                    if grad_mask.critic {
                        opt.critic * norm_err * rw
                    } else {
                        0.0
                    },
                )
            } else {
                obj.stats.loss -= rw * new_logp[lane];
                (if grad_mask.actor_ppo { -rw } else { 0.0 }, 0.0)
            };
            dvalues[lane] = dvalue as f32;
            if dvalues[lane] != 0.0 {
                any_dvalue = true;
            }
            for (k, orig) in old.choices.iter().enumerate() {
                if orig.candidates.len() == 1
                    || r.score.and_then(|x| x.1).is_some_and(|depth| depth != k)
                {
                    continue;
                }
                let head = orig.candidates[0].token.head;
                let hs = obj.by_head.entry(head).or_insert_with(|| HeadStats {
                    head,
                    ..HeadStats::default()
                });
                hs.n += 1;
                let pr = &probs_all[lane][k];
                let best = pr
                    .iter()
                    .enumerate()
                    .fold(0, |m, (i, &v)| if v > pr[m] { i } else { m });
                hs.correct += usize::from(best == orig.chosen);
                hs.nll -= pr[orig.chosen].ln();
                hs.selected_prob += pr[orig.chosen];
                let entropy = -pr.iter().map(|x| x * x.ln()).sum::<f64>();
                hs.entropy += entropy;
                hs.relative_entropy += entropy / (pr.len() as f64).ln();
                hs.kl += orig
                    .probabilities
                    .iter()
                    .zip(pr)
                    .map(|(x, y)| x * (x / y).ln())
                    .sum::<f64>();
                let ent_coef = if grad_mask.entropy {
                    head_entropy
                        .and_then(|m| m.get(&head).copied())
                        .unwrap_or(opt.entropy)
                } else {
                    0.0
                };
                obj.stats.loss -= rw * ent_coef * entropy;
                let logit_row = capture_logits.then(|| &logits_all[lane][k]);
                let logit_mean =
                    logit_row.map_or(0.0, |lg| lg.iter().sum::<f64>() / lg.len() as f64);
                let offset_start = priors
                    .binary_search(&head)
                    .ok()
                    .map(|ri| l.offsets.start + ri * l.offsets.cols);
                let dc = &mut sc.depths[k];
                let pos = dc.active_lanes.binary_search(&lane).expect("active lane");
                let c0 = dc.cand_off[pos];
                for (j, &prob) in pr.iter().enumerate() {
                    let score = dlog * (f64::from(j == orig.chosen) - prob);
                    let regularizer = rw * ent_coef * prob * (prob.ln() + entropy);
                    let z_pen = if let Some(lg) = logit_row {
                        rw * opt.logit_l2 * (lg[j] - logit_mean)
                    } else {
                        0.0
                    };
                    let ds = score + regularizer + z_pen;
                    hs.score_grad += ds * ds;
                    if let Some(start) = offset_start {
                        for (dst, &x) in obj.grads[start..]
                            .iter_mut()
                            .zip(&orig.candidates[j].features)
                        {
                            *dst += ds * f64::from(gain) * f64::from(x);
                        }
                    }
                    let dsf = ds as f32;
                    dc.dscores[c0 + j] = dsf;
                    if dsf != 0.0 {
                        any_dscore = true;
                    }
                }
            }
        }

        // ---- 4. Backward pass ----
        sc.dw.clear();
        sc.dw.resize(p.len(), 0.0);
        sc.dctx.clear();
        sc.dctx.resize(b * h, 0.0);
        sc.de_all.clear();
        sc.de_all.resize(total_e * w, 0.0);
        sc.dvh.resize(cw, 0.0);

        let split_shared = !obj.shared_critic.is_empty() && any_dvalue;
        if any_dvalue {
            for lane in 0..b {
                let dv = dvalues[lane];
                if dv == 0.0 {
                    continue;
                }
                let tk = if n_tasks > 1 {
                    rows[lane].task.min(n_tasks - 1)
                } else {
                    0
                };
                let co = lane * cw;
                let vh_last = if n_extra == 0 {
                    &sc.vh0[co..co + cw]
                } else {
                    let lo = ((n_extra - 1) * b + lane) * cw;
                    &sc.cx_post[lo..lo + cw]
                };
                let dcw = mat_slice_mut(&mut sc.dw, l.critic);
                dcw[cw * n_tasks + tk] += dv;
                for c in 0..cw {
                    dcw[c * n_tasks + tk] += dv * vh_last[c];
                    sc.dvh[c] = dv * critic_w[c * n_tasks + tk];
                }
                for li in (0..n_extra).rev() {
                    let (ln_m, lin_m) = rel.critic_extra[li];
                    let lo = (li * b + lane) * cw;
                    linear_row_bwd_w(
                        &sc.cx_silu[lo..lo + cw],
                        &sc.dvh[..cw],
                        lin_m,
                        &mut sc.dw,
                        false,
                    );
                    sc.dtmp[..cw].fill(0.0);
                    linear_row_bwd_x_add(&sc.dvh[..cw], lin_m, p, &mut sc.dtmp[..cw], cw);
                    for c in 0..cw {
                        let pre =
                            sc.cx_xhat[lo + c] * mat_slice(p, ln_m)[c] + mat_slice(p, ln_m)[cw + c];
                        sc.dtmp[c] *= silu_grad(pre);
                    }
                    ln_bwd_inplace(
                        &mut sc.dtmp[..cw],
                        &sc.cx_xhat[lo..lo + cw],
                        sc.cx_inv[li * b + lane],
                        mat_slice(p, ln_m),
                        mat_slice_mut(&mut sc.dw, ln_m),
                    );
                    for c in 0..cw {
                        sc.dvh[c] += sc.dtmp[c];
                    }
                }
                for c in 0..cw {
                    sc.dvh[c] *= silu_grad(sc.vh0_pre[co + c]);
                }
                let ho = lane * h;
                linear_row_bwd_w(
                    &sc.ctx[ho..ho + h],
                    &sc.dvh[..cw],
                    rel.critic_hidden,
                    &mut sc.dw,
                    false,
                );
                linear_row_bwd_x_add(
                    &sc.dvh[..cw],
                    rel.critic_hidden,
                    p,
                    &mut sc.dctx[ho..ho + h],
                    h,
                );
            }
            if split_shared {
                let shared_len = obj.shared_critic.len();
                encoder_backward(
                    sc,
                    rows,
                    s,
                    l,
                    rel,
                    p,
                    w,
                    h,
                    kinds,
                    pool_by_kind,
                    fusion_in_dim,
                    false,
                );
                for (dst, &x) in obj.shared_critic.iter_mut().zip(&sc.dw[..shared_len]) {
                    *dst += f64::from(x);
                }
                // Keep `sc.dctx` intact and clear only `sc.dw[..shared_len]` so the combined
                // encoder backward below produces the exact same `f32` rounding as `split_shared = false`
                // (preserving bitwise parity between `frozen_gradient` and `frozen_update`).
                sc.dw[..shared_len].fill(0.0);
            }
        }

        // Autoregressive backward
        if any_dscore {
            sc.dhidden.clear();
            sc.dhidden.resize(b * h, 0.0);
            sc.dhidden_next.clear();
            sc.dhidden_next.resize(b * h, 0.0);
            sc.dchosen_key.resize(h, 0.0);

            for depth in (0..max_depth).rev() {
                sc.dhidden_next.fill(0.0);
                let dc = &sc.depths[depth];
                for (pos, &lane) in dc.active_lanes.iter().enumerate() {
                    let ho = lane * h;
                    let dh_in = &mut sc.dhidden_next[ho..ho + h];
                    let has_next = dc.has_next[pos];
                    let mut nonzero_ck = false;
                    if has_next {
                        let dh_out = &sc.dhidden[ho..ho + h];
                        if dh_out.iter().any(|&v| v != 0.0) {
                            nonzero_ck = true;
                            sc.dtmp[..h].copy_from_slice(dh_out);
                            ln_bwd_inplace(
                                &mut sc.dtmp[..h],
                                &dc.rec_xhat[pos * h..(pos + 1) * h],
                                dc.rec_inv[pos],
                                ln_rec,
                                mat_slice_mut(&mut sc.dw, rel.ln_rec),
                            );
                            dh_in.copy_from_slice(&sc.dtmp[..h]);
                            for c in 0..h {
                                sc.dtmp[c] *= silu_grad(dc.rec_pre[pos * h + c]);
                            }
                            let cflat = dc.chosen_cand[pos];
                            let rec_dw = mat_slice_mut(&mut sc.dw, l.recurrence);
                            let hid_in = &dc.hidden_in[pos * h..(pos + 1) * h];
                            let ckey = &dc.k_out[cflat * h..(cflat + 1) * h];
                            let rec_db = &mut rec_dw[2 * h * h..(2 * h + 1) * h];
                            for (bv, &yv) in rec_db.iter_mut().zip(&sc.dtmp[..h]) {
                                *bv += yv;
                            }
                            for r_i in 0..h {
                                let av = hid_in[r_i];
                                let drow = &mut rec_dw[r_i * h..(r_i + 1) * h];
                                for (dv, &yv) in drow.iter_mut().zip(&sc.dtmp[..h]) {
                                    *dv += av * yv;
                                }
                            }
                            for r_i in 0..h {
                                let av = ckey[r_i];
                                let drow = &mut rec_dw[(h + r_i) * h..(h + r_i + 1) * h];
                                for (dv, &yv) in drow.iter_mut().zip(&sc.dtmp[..h]) {
                                    *dv += av * yv;
                                }
                            }
                            linear_row_bwd_x_add(&sc.dtmp[..h], l.recurrence, p, dh_in, h);
                            sc.dchosen_key[..h].fill(0.0);
                            let rec_w = mat_slice(p, l.recurrence);
                            for r_i in 0..h {
                                let wrow = &rec_w[(h + r_i) * h..(h + r_i + 1) * h];
                                sc.dchosen_key[r_i] = dot_f32(&sc.dtmp[..h], wrow);
                            }
                        }
                    }

                    let c0 = dc.cand_off[pos];
                    let c1 = dc.cand_off[pos + 1];
                    let cands = &rows[lane].behavior.choices[depth].candidates;
                    let head = dc.lane_heads[pos];
                    let q_out = &dc.q_out[pos * h..(pos + 1) * h];
                    sc.q_buf.resize(h, 0.0);
                    sc.q_buf[..h].fill(0.0);
                    let chosen_flat = dc.chosen_cand[pos];
                    let mut lane_any_ds = false;
                    let base_ent_row = s.candidate + s.heads;

                    let cctx_gain = model
                        .context
                        .as_ref()
                        .filter(|cc| cc.heads.binary_search(&head).is_ok())
                        .map_or(0.0_f32, |cc| cc.gain);

                    for ci in c0..c1 {
                        let dsf = dc.dscores[ci] * inv_sqrt_h;
                        let is_ck = nonzero_ck && ci == chosen_flat;
                        if dsf == 0.0 && !is_ck {
                            continue;
                        }
                        if cctx_gain != 0.0 && dc.dscores[ci] != 0.0 {
                            let ds_c = dc.dscores[ci] * cctx_gain;
                            let cw_ctx = mat_slice(p, l.context);
                            let dcw_ctx = mat_slice_mut(&mut sc.dw, l.context);
                            let ccols = h + 1;
                            let hid_in = &dc.hidden_in[pos * h..(pos + 1) * h];
                            let cand = &cands[dc.cand_raw_idx[ci]];
                            let hr = s.candidate + head as usize;
                            for c in 0..h {
                                dcw_ctx[hr * ccols + c] += ds_c * hid_in[c];
                                dh_in[c] += ds_c * cw_ctx[hr * ccols + c];
                            }
                            dcw_ctx[hr * ccols + h] += ds_c;
                            for (col, &fv) in cand.features.iter().enumerate() {
                                if fv == 0.0 {
                                    continue;
                                }
                                let gfv = ds_c * fv;
                                for c in 0..h {
                                    dcw_ctx[col * ccols + c] += gfv * hid_in[c];
                                    dh_in[c] += gfv * cw_ctx[col * ccols + c];
                                }
                                dcw_ctx[col * ccols + h] += gfv;
                            }
                            let ent_ptr = dc.cand_ent[ci];
                            if ent_ptr != usize::MAX {
                                let emb = &sc.e_all[ent_ptr * w..(ent_ptr + 1) * w];
                                let de = &mut sc.de_all[ent_ptr * w..(ent_ptr + 1) * w];
                                for (ec, &ev) in emb.iter().enumerate() {
                                    let rr = base_ent_row + ec;
                                    let gev = ds_c * ev;
                                    let mut de_acc = cw_ctx[rr * ccols + h];
                                    for c in 0..h {
                                        dcw_ctx[rr * ccols + c] += gev * hid_in[c];
                                        dh_in[c] += gev * cw_ctx[rr * ccols + c];
                                        de_acc += cw_ctx[rr * ccols + c] * hid_in[c];
                                    }
                                    dcw_ctx[rr * ccols + h] += gev;
                                    de[ec] += ds_c * de_acc;
                                }
                            }
                        }
                        sc.dtmp[..h].fill(0.0);
                        if dsf != 0.0 {
                            lane_any_ds = true;
                            let kout = &dc.k_out[ci * h..(ci + 1) * h];
                            add_scaled(&mut sc.q_buf[..h], kout, dsf);
                            add_scaled(&mut sc.dtmp[..h], q_out, dsf);
                        }
                        if is_ck {
                            for c in 0..h {
                                sc.dtmp[c] += sc.dchosen_key[c];
                            }
                        }
                        ln_bwd_inplace(
                            &mut sc.dtmp[..h],
                            &dc.k_xhat[ci * h..(ci + 1) * h],
                            dc.k_inv[ci],
                            ln_k,
                            mat_slice_mut(&mut sc.dw, rel.ln_k),
                        );
                        let dk = &sc.dtmp[..h];
                        let kdw = mat_slice_mut(&mut sc.dw, l.keys);
                        let kdb = &mut kdw[keys_k * h..(keys_k + 1) * h];
                        for (bv, &yv) in kdb.iter_mut().zip(dk) {
                            *bv += yv;
                        }
                        let khrow = &mut kdw[(s.candidate + head as usize) * h
                            ..(s.candidate + head as usize + 1) * h];
                        for (dv, &yv) in khrow.iter_mut().zip(dk) {
                            *dv += yv;
                        }
                        let cand = &cands[dc.cand_raw_idx[ci]];
                        for (col, &fv) in cand.features.iter().enumerate() {
                            if fv == 0.0 {
                                continue;
                            }
                            let drow = &mut kdw[col * h..(col + 1) * h];
                            for (dv, &yv) in drow.iter_mut().zip(dk) {
                                *dv += fv * yv;
                            }
                        }
                        let ent_ptr = dc.cand_ent[ci];
                        if ent_ptr != usize::MAX {
                            let emb = &sc.e_all[ent_ptr * w..(ent_ptr + 1) * w];
                            for (c, &ev) in emb.iter().enumerate() {
                                let drow =
                                    &mut kdw[(base_ent_row + c) * h..(base_ent_row + c + 1) * h];
                                for (dv, &yv) in drow.iter_mut().zip(dk) {
                                    *dv += ev * yv;
                                }
                            }
                            let de = &mut sc.de_all[ent_ptr * w..(ent_ptr + 1) * w];
                            for (c, dev) in de.iter_mut().enumerate() {
                                let wrow =
                                    &keys_w[(base_ent_row + c) * h..(base_ent_row + c + 1) * h];
                                *dev += dot_f32(dk, wrow);
                            }
                        }
                    }

                    if lane_any_ds {
                        if let Ok(pr) = priors.binary_search(&head) {
                            let gs = &p[l.residual_heads.start + pr * h
                                ..l.residual_heads.start + (pr + 1) * h];
                            let dgs = &mut sc.dw[l.residual_heads.start + pr * h
                                ..l.residual_heads.start + (pr + 1) * h];
                            let qln = &dc.q_ln[pos * h..(pos + 1) * h];
                            for c in 0..h {
                                dgs[c] += sc.q_buf[c] * gain * qln[c];
                                sc.q_buf[c] *= gs[c] * gain;
                            }
                        }
                        ln_bwd_inplace(
                            &mut sc.q_buf[..h],
                            &dc.q_xhat[pos * h..(pos + 1) * h],
                            dc.q_inv[pos],
                            ln_q,
                            mat_slice_mut(&mut sc.dw, rel.ln_q),
                        );
                        let qdw = mat_slice_mut(&mut sc.dw, l.query);
                        let qdrow = &mut qdw[head as usize * h..(head as usize + 1) * h];
                        for c in 0..h {
                            qdrow[c] += sc.q_buf[c];
                            dh_in[c] += sc.q_buf[c];
                        }
                    }
                }
                std::mem::swap(&mut sc.dhidden, &mut sc.dhidden_next);
            }
            for (dst, &src) in sc.dctx.iter_mut().zip(&sc.dhidden[..b * h]) {
                *dst += src;
            }
        }

        if any_dscore || any_dvalue {
            encoder_backward(
                sc,
                rows,
                s,
                l,
                rel,
                p,
                w,
                h,
                kinds,
                pool_by_kind,
                fusion_in_dim,
                any_dscore,
            );
        }

        for (dst, &x) in obj.grads.iter_mut().zip(&sc.dw) {
            *dst += f64::from(x);
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn encoder_backward(
    sc: &mut Scratch,
    rows: &[Row<'_>],
    s: &Schema,
    l: &Layout,
    rel: &RelationalLayout,
    p: &[f32],
    w: usize,
    h: usize,
    kinds: usize,
    pool_by_kind: bool,
    fusion_in_dim: usize,
    include_de_all: bool,
) {
    let b = rows.len();
    let ln_ctx = mat_slice(p, rel.ln_ctx);
    let ln_out = mat_slice(p, rel.ln_out);
    let ln_e = mat_slice(p, rel.ln_e);
    let ln_g = mat_slice(p, rel.ln_g);

    sc.dfusion_in.resize(fusion_in_dim, 0.0);
    sc.dg0.resize(w, 0.0);
    sc.dfilm.resize(2 * w, 0.0);
    sc.dtmp.resize(w.max(h), 0.0);
    sc.kind_counts.resize(kinds, 0);

    for lane in 0..b {
        let ho = lane * h;
        let go = lane * w;
        let dc_slice = &sc.dctx[ho..ho + h];
        let has_dc = dc_slice.iter().any(|&v| v != 0.0);
        let e0 = sc.e_lane_off[lane];
        let e1 = sc.e_lane_off[lane + 1];
        let n_e = e1 - e0;
        let has_de =
            include_de_all && n_e > 0 && sc.de_all[e0 * w..e1 * w].iter().any(|&v| v != 0.0);
        if !has_dc && !has_de {
            continue;
        }
        sc.dg0.fill(0.0);
        if has_dc {
            for c in 0..h {
                sc.dtmp[c] = dc_slice[c] * silu_grad(sc.ctx_ln[ho + c]);
            }
            ln_bwd_inplace(
                &mut sc.dtmp[..h],
                &sc.ctx_xhat[ho..ho + h],
                sc.ctx_inv[lane],
                ln_ctx,
                mat_slice_mut(&mut sc.dw, rel.ln_ctx),
            );
            let fin = &sc.fusion_in[lane * fusion_in_dim..(lane + 1) * fusion_in_dim];
            linear_row_bwd_w(fin, &sc.dtmp[..h], l.fusion, &mut sc.dw, false);
            sc.dfusion_in.fill(0.0);
            let non_count_dim = if pool_by_kind {
                2 * w + kinds * w
            } else {
                3 * w
            };
            linear_row_bwd_x_add(
                &sc.dtmp[..h],
                l.fusion,
                p,
                &mut sc.dfusion_in,
                non_count_dim,
            );

            // g0 skip
            sc.dg0.copy_from_slice(&sc.dfusion_in[w..2 * w]);
            // h_global = LN(g0, ln_out)
            ln_bwd_inplace(
                &mut sc.dfusion_in[..w],
                &sc.hg_xhat[go..go + w],
                sc.hg_inv[lane],
                ln_out,
                mat_slice_mut(&mut sc.dw, rel.ln_out),
            );
            for c in 0..w {
                sc.dg0[c] += sc.dfusion_in[c];
            }
        } else {
            sc.dfusion_in.fill(0.0);
        }

        if n_e > 0 {
            if has_dc {
                if pool_by_kind {
                    sc.kind_counts.fill(0);
                    for ei in e0..e1 {
                        sc.kind_counts[sc.e_kind[ei]] += 1;
                    }
                    for (k, &cnt) in sc.kind_counts.iter().enumerate() {
                        if cnt > 1 {
                            let inv_c = 1.0 / cnt as f32;
                            for v in &mut sc.dfusion_in[2 * w + k * w..2 * w + (k + 1) * w] {
                                *v *= inv_c;
                            }
                        }
                    }
                } else {
                    let inv_c = 1.0 / n_e as f32;
                    for v in &mut sc.dfusion_in[2 * w..3 * w] {
                        *v *= inv_c;
                    }
                }
            }
            sc.dfilm.fill(0.0);
            let st = &rows[lane].behavior.state;
            let t0 = &sc.film_t0[go..go + w];
            let t1 = &sc.film_t1[go..go + w];
            for ei in e0..e1 {
                let eo = ei * w;
                let kind = sc.e_kind[ei];
                let dpool = if pool_by_kind {
                    &sc.dfusion_in[2 * w + kind * w..2 * w + (kind + 1) * w]
                } else {
                    &sc.dfusion_in[2 * w..3 * w]
                };
                if include_de_all {
                    let de = &sc.de_all[eo..eo + w];
                    for c in 0..w {
                        sc.dtmp[c] = dpool[c] + de[c];
                    }
                } else {
                    sc.dtmp[..w].copy_from_slice(dpool);
                }
                if sc.dtmp[..w].iter().all(|&v| v == 0.0) {
                    continue;
                }
                ln_bwd_inplace(
                    &mut sc.dtmp[..w],
                    &sc.e_out_xhat[eo..eo + w],
                    sc.e_out_inv[ei],
                    ln_out,
                    mat_slice_mut(&mut sc.dw, rel.ln_out),
                );
                for c in 0..w {
                    let dy = sc.dtmp[c];
                    let e_raw = sc.e_xhat[eo + c] * ln_e[c] + ln_e[w + c];
                    sc.dfilm[c] += dy * e_raw;
                    sc.dfilm[w + c] += dy;
                    sc.dtmp[c] = dy * (0.5 * t0[c] + 1.0);
                }
                ln_bwd_inplace(
                    &mut sc.dtmp[..w],
                    &sc.e_xhat[eo..eo + w],
                    sc.e_inv[ei],
                    ln_e,
                    mat_slice_mut(&mut sc.dw, rel.ln_e),
                );
                let dy = &sc.dtmp[..w];
                let idw = mat_slice_mut(&mut sc.dw, l.inputs);
                let idb = &mut idw[(s.entity + kinds) * w..(s.entity + kinds + 1) * w];
                for (bv, &yv) in idb.iter_mut().zip(dy) {
                    *bv += yv;
                }
                let krow = &mut idw[(s.entity + kind) * w..(s.entity + kind + 1) * w];
                for (dv, &yv) in krow.iter_mut().zip(dy) {
                    *dv += yv;
                }
                let ent = &st.entities[sc.e_orig[ei]];
                for (col, &fv) in ent.features.iter().enumerate() {
                    if fv == 0.0 {
                        continue;
                    }
                    let drow = &mut idw[col * w..(col + 1) * w];
                    for (dv, &yv) in drow.iter_mut().zip(dy) {
                        *dv += fv * yv;
                    }
                }
            }
            for c in 0..w {
                sc.dfilm[c] *= 0.5 * (1.0 - t0[c] * t0[c]);
                sc.dfilm[w + c] *= 0.5 * (1.0 - t1[c] * t1[c]);
            }
            linear_row_bwd_w(&sc.g0[go..go + w], &sc.dfilm, rel.film, &mut sc.dw, false);
            linear_row_bwd_x_add(&sc.dfilm, rel.film, p, &mut sc.dg0, w);
        }

        for c in 0..w {
            sc.dg0[c] *= silu_grad(sc.g_ln[go + c]);
        }
        ln_bwd_inplace(
            &mut sc.dg0,
            &sc.g_xhat[go..go + w],
            sc.g_inv[lane],
            ln_g,
            mat_slice_mut(&mut sc.dw, rel.ln_g),
        );
        let st = &rows[lane].behavior.state;
        if s.global == 0 {
            let gdw = mat_slice_mut(&mut sc.dw, l.global);
            for (bv, &yv) in gdw[..w].iter_mut().zip(&sc.dg0) {
                *bv += yv;
            }
        } else {
            linear_row_bwd_w(&st.global, &sc.dg0, l.global, &mut sc.dw, true);
        }
    }
}

/// Exact fast-path inference for `sample_batch*`, `force_batch`, `force`,
/// `sample`, and `logits` (returns `(traces, logits)` with no autodiff graph).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn forward_infer(
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    states: &[&State],
    providers: &[&dyn Provider],
    task_ids: Option<&[usize]>,
    mut selection: Selection<'_>,
    trusted: bool,
    store_trace: bool,
) -> Result<(Vec<Trace>, Vec<Vec<Vec<f64>>>)> {
    let s = &model.schema;
    let p = &model.params;
    let b = states.len();
    let w = model.network.width;
    let h = model.network.head;
    let kinds = s.kinds;
    let pool_by_kind = model.network.pool_by_kind;
    let cw = model.network.critic_width.unwrap_or(h);
    let fusion_in_dim = l.fusion.rows - 1;
    let (priors, gain) = model.prior_heads();
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let n_tasks = l.critic.cols;

    ensure(b > 0, "invalid entity batch size")?;
    if let Some(ts) = task_ids {
        ensure(ts.len() == b, "task id count mismatch")?;
    }
    if !trusted {
        for st in states {
            st.validate(s)?;
        }
    }
    if let Selection::Recorded(recs, _) = &selection {
        ensure(recs.len() == b, "wrong recorded trace count")?;
        if !trusted {
            for r in *recs {
                r.check()?;
            }
        }
    } else {
        ensure(providers.len() == b, "wrong provider count")?;
        for pv in providers {
            ensure(pv.schema() == *s, "provider schema mismatch")?;
        }
    }

    SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.e_lane_off.clear();
        sc.slots.clear();
        sc.e_orig.clear();
        for st in states {
            let base = sc.slots.len();
            sc.e_lane_off.push(base);
            fill_sorted_slots(st, base, &mut sc.slots, &mut sc.e_orig);
        }
        let total_e = sc.slots.len();
        sc.e_lane_off.push(total_e);
        sc.e_all.resize(total_e * w, 0.0);
        sc.cur_hidden.resize(b * h, 0.0);
        sc.g0.resize(w, 0.0);
        sc.film_t0.resize(w, 0.0);
        sc.film_t1.resize(w, 0.0);
        sc.fusion_in.resize(fusion_in_dim, 0.0);
        sc.vh0.resize(cw, 0.0);
        sc.dtmp.resize((2 * w).max(cw).max(2 * h), 0.0);
        sc.dtmp2.resize((2 * w).max(cw).max(2 * h), 0.0);
        sc.kind_counts.resize(kinds, 0);

        let inputs_w = mat_slice(p, l.inputs);
        let inputs_b = &inputs_w[(s.entity + kinds) * w..];
        let ln_g = mat_slice(p, rel.ln_g);
        let ln_e = mat_slice(p, rel.ln_e);
        let ln_out = mat_slice(p, rel.ln_out);
        let ln_ctx = mat_slice(p, rel.ln_ctx);
        let critic_w = mat_slice(p, l.critic);

        let mut traces = Vec::with_capacity(b);
        for lane in 0..b {
            let st = states[lane];
            if s.global == 0 {
                sc.g0.copy_from_slice(&mat_slice(p, l.global)[..w]);
            } else {
                linear_row(&st.global, l.global, p, &mut sc.g0, true);
            }
            ln_fwd_infer(&mut sc.g0, ln_g);
            for v in &mut sc.g0 {
                *v = silu_f32(*v);
            }
            sc.fusion_in.fill(0.0);
            sc.fusion_in[..w].copy_from_slice(&sc.g0);
            ln_fwd_infer(&mut sc.fusion_in[..w], ln_out);
            sc.fusion_in[w..2 * w].copy_from_slice(&sc.g0);

            let e0 = sc.e_lane_off[lane];
            let e1 = sc.e_lane_off[lane + 1];
            let n_e = e1 - e0;
            sc.kind_counts.fill(0);
            if n_e > 0 {
                linear_row(&sc.g0, rel.film, p, &mut sc.dtmp[..2 * w], false);
                for c in 0..w {
                    sc.film_t0[c] = 0.5 * sc.dtmp[c].tanh() + 1.0;
                    sc.film_t1[c] = 0.5 * sc.dtmp[w + c].tanh();
                }
                for ei in e0..e1 {
                    let ent = &st.entities[sc.e_orig[ei]];
                    let kind = ent.kind;
                    sc.kind_counts[kind] += 1;
                    let eb = &mut sc.e_all[ei * w..(ei + 1) * w];
                    eb.copy_from_slice(inputs_b);
                    let krow = &inputs_w[(s.entity + kind) * w..(s.entity + kind + 1) * w];
                    for (ov, &kv) in eb.iter_mut().zip(krow) {
                        *ov += kv;
                    }
                    for (col, &fv) in ent.features.iter().enumerate() {
                        if fv == 0.0 {
                            continue;
                        }
                        let wrow = &inputs_w[col * w..(col + 1) * w];
                        for (ov, &wv) in eb.iter_mut().zip(wrow) {
                            *ov += fv * wv;
                        }
                    }
                    ln_fwd_infer(eb, ln_e);
                    for c in 0..w {
                        eb[c] = eb[c] * sc.film_t0[c] + sc.film_t1[c];
                    }
                    ln_fwd_infer(eb, ln_out);
                    let ps = if pool_by_kind {
                        &mut sc.fusion_in[2 * w + kind * w..2 * w + (kind + 1) * w]
                    } else {
                        &mut sc.fusion_in[2 * w..3 * w]
                    };
                    for (pv, &ev) in ps.iter_mut().zip(eb.iter()) {
                        *pv += ev;
                    }
                }
                if pool_by_kind {
                    for (k, &cnt) in sc.kind_counts.iter().enumerate() {
                        if cnt > 1 {
                            let inv_c = 1.0 / cnt as f32;
                            for pv in &mut sc.fusion_in[2 * w + k * w..2 * w + (k + 1) * w] {
                                *pv *= inv_c;
                            }
                        }
                    }
                } else {
                    let inv_c = 1.0 / n_e as f32;
                    for pv in &mut sc.fusion_in[2 * w..3 * w] {
                        *pv *= inv_c;
                    }
                }
            }
            let cnt_off = if pool_by_kind {
                2 * w + kinds * w
            } else {
                3 * w
            };
            for (k, &cnt) in sc.kind_counts.iter().enumerate() {
                if cnt > 0 {
                    sc.fusion_in[cnt_off + k] = (cnt as f32).ln_1p();
                }
            }
            let ho = lane * h;
            let hid = &mut sc.cur_hidden[ho..ho + h];
            linear_row(&sc.fusion_in, l.fusion, p, hid, false);
            ln_fwd_infer(hid, ln_ctx);
            for v in hid.iter_mut() {
                *v = silu_f32(*v);
            }
            linear_row(hid, rel.critic_hidden, p, &mut sc.vh0, false);
            for v in &mut sc.vh0 {
                *v = silu_f32(*v);
            }
            for &(ln_m, lin_m) in &rel.critic_extra {
                sc.dtmp[..cw].copy_from_slice(&sc.vh0);
                ln_fwd_infer(&mut sc.dtmp[..cw], mat_slice(p, ln_m));
                for v in &mut sc.dtmp[..cw] {
                    *v = silu_f32(*v);
                }
                linear_row(&sc.dtmp[..cw], lin_m, p, &mut sc.dtmp2[..cw], false);
                for c in 0..cw {
                    sc.vh0[c] += sc.dtmp2[c];
                }
            }
            let task = task_ids.map_or(0, |ts| ts[lane]);
            let tk = if n_tasks > 1 {
                task.min(n_tasks - 1)
            } else {
                0
            };
            let mut val = critic_w[cw * n_tasks + tk];
            for (c, &vv) in sc.vh0.iter().enumerate() {
                val += vv * critic_w[c * n_tasks + tk];
            }
            let revision = match &selection {
                Selection::Recorded(recs, _) => recs[lane].revision,
                _ => providers[lane].revision(),
            };
            traces.push(Trace {
                schema: s.clone(),
                revision,
                state: if store_trace {
                    st.clone()
                } else {
                    State {
                        global: vec![],
                        entities: vec![],
                    }
                },
                choices: vec![],
                log_prob: 0.0,
                value: model.unnorm_value(task, f64::from(val)),
            });
        }

        let keys_w = mat_slice(p, l.keys);
        let keys_b = &keys_w[(l.keys.rows - 1) * h..];
        let ln_k = mat_slice(p, rel.ln_k);
        let ln_q = mat_slice(p, rel.ln_q);
        let ln_rec = mat_slice(p, rel.ln_rec);
        let query_w = mat_slice(p, l.query);
        let base_ent_row = s.candidate + s.heads;

        let mut logits = vec![vec![]; b];
        let mut paths = vec![vec![]; b];
        let mut alive = vec![true; b];
        sc.q_buf.resize(h, 0.0);
        sc.key_buf.resize(h, 0.0);
        let mut chosen_key = vec![0.0_f32; h];

        for depth in 0..=s.max_len {
            let mut any_alive = false;
            for lane in 0..b {
                if !alive[lane] {
                    continue;
                }
                let lane_slots = &sc.slots[sc.e_lane_off[lane]..sc.e_lane_off[lane + 1]];
                let cands: Cow<'_, [Candidate]> = if let Selection::Recorded(recs, _) = &selection {
                    match recs[lane].choices.get(depth) {
                        Some(ch) => Cow::Borrowed(&ch.candidates),
                        None => {
                            alive[lane] = false;
                            continue;
                        }
                    }
                } else {
                    match providers[lane].next(&paths[lane])? {
                        Support::Complete => {
                            ensure(depth > 0, "empty completed action")?;
                            if let Selection::Force(given, _) = &selection {
                                ensure(
                                    given[lane].len() == depth,
                                    "unexpected suffix on complete path",
                                )?;
                            }
                            alive[lane] = false;
                            continue;
                        }
                        Support::Terminal => {
                            return Err(Error::Action(format!("terminal lane {lane}")));
                        }
                        Support::More(mut cs) => {
                            ensure(depth < s.max_len, "action exceeded schema bound")?;
                            if !trusted {
                                check_support_sorted(s, lane_slots, &cs)?;
                            }
                            cs.sort_unstable_by_key(|c| c.token);
                            if !trusted {
                                ensure(
                                    cs.windows(2).all(|pr| pr[0].token < pr[1].token),
                                    "duplicate candidate binding",
                                )?;
                            }
                            Cow::Owned(cs)
                        }
                    }
                };
                any_alive = true;
                let head = cands[0].token.head;
                let ho = lane * h;
                let hid = &sc.cur_hidden[ho..ho + h];
                let qrow = &query_w[head as usize * h..(head as usize + 1) * h];
                for c in 0..h {
                    sc.q_buf[c] = hid[c] + qrow[c];
                }
                ln_fwd_infer(&mut sc.q_buf[..h], ln_q);
                let prior_idx = priors.binary_search(&head).ok();
                if let Some(pr) = prior_idx {
                    let gs =
                        &p[l.residual_heads.start + pr * h..l.residual_heads.start + (pr + 1) * h];
                    for c in 0..h {
                        sc.q_buf[c] *= gs[c] * gain;
                    }
                }
                let offsets = prior_idx.map(|pr| {
                    let st = l.offsets.start + pr * l.offsets.cols;
                    &p[st..st + l.offsets.cols]
                });
                let head_wrow = &keys_w
                    [(s.candidate + head as usize) * h..(s.candidate + head as usize + 1) * h];
                let n = cands.len();
                let mut probs = Vec::with_capacity(n);
                let mut best = 0usize;
                for (j, cand) in cands.iter().enumerate() {
                    let kb = &mut sc.key_buf[..h];
                    kb.copy_from_slice(keys_b);
                    for (ov, &hv) in kb.iter_mut().zip(head_wrow) {
                        *ov += hv;
                    }
                    for (col, &fv) in cand.features.iter().enumerate() {
                        if fv == 0.0 {
                            continue;
                        }
                        let wrow = &keys_w[col * h..(col + 1) * h];
                        for (ov, &wv) in kb.iter_mut().zip(wrow) {
                            *ov += fv * wv;
                        }
                    }
                    let mut ent_ptr_inf = usize::MAX;
                    if let Value::Entity(k) = cand.token.value {
                        let ptr = lookup_entity(lane_slots, k)?;
                        ent_ptr_inf = ptr;
                        let emb = &sc.e_all[ptr * w..(ptr + 1) * w];
                        for (c, &ev) in emb.iter().enumerate() {
                            let wrow = &keys_w[(base_ent_row + c) * h..(base_ent_row + c + 1) * h];
                            for (ov, &wv) in kb.iter_mut().zip(wrow) {
                                *ov += ev * wv;
                            }
                        }
                    }
                    ln_fwd_infer(kb, ln_k);
                    let mut sc_val = dot_f32(&sc.q_buf[..h], kb) * inv_sqrt_h;
                    if let Some(ref ccfg) = model.context
                        && ccfg.heads.binary_search(&head).is_ok()
                    {
                        let cw_ctx = mat_slice(p, l.context);
                        let ccols = h + 1;
                        let mut acc = 0.0_f32;
                        let hrow = &cw_ctx[(s.candidate + head as usize) * ccols..];
                        acc += dot_f32(&hrow[..h], hid) + hrow[h];
                        for (col, &fv) in cand.features.iter().enumerate() {
                            if fv == 0.0 {
                                continue;
                            }
                            let crow = &cw_ctx[col * ccols..];
                            acc += fv * (dot_f32(&crow[..h], hid) + crow[h]);
                        }
                        if ent_ptr_inf != usize::MAX {
                            let emb = &sc.e_all[ent_ptr_inf * w..(ent_ptr_inf + 1) * w];
                            for (c, &ev) in emb.iter().enumerate() {
                                let crow = &cw_ctx[(base_ent_row + c) * ccols..];
                                acc += ev * (dot_f32(&crow[..h], hid) + crow[h]);
                            }
                        }
                        sc_val += acc * ccfg.gain;
                    }
                    let adj = offsets.map_or(0.0_f64, |ws| {
                        f64::from(gain)
                            * ws.iter()
                                .zip(&cand.features)
                                .map(|(&a, &bv)| f64::from(a) * f64::from(bv))
                                .sum::<f64>()
                    });
                    let lv = f64::from(sc_val) + cand.bias + adj;
                    if lv > probs.get(best).copied().unwrap_or(f64::NEG_INFINITY) {
                        best = j;
                    }
                    probs.push(lv);
                }
                if matches!(
                    selection,
                    Selection::Force(_, true) | Selection::Recorded(_, true)
                ) {
                    logits[lane].push(probs.clone());
                }
                if let Selection::DrawTemp(_, temp) = selection
                    && temp != 1.0
                {
                    for x in &mut probs {
                        *x /= temp;
                    }
                } else if let Selection::DrawExplore(_, mix) = selection
                    && n > 1
                    && let Some(&temp) = mix.temperature.get(&head)
                    && temp != 1.0
                {
                    for x in &mut probs {
                        *x /= temp;
                    }
                }
                let mx = probs[best];
                let mut sum = 0.0_f64;
                for x in &mut probs {
                    *x = (*x - mx).exp();
                    sum += *x;
                }
                ensure(sum.is_finite() && sum > 0.0, "nonfinite logits")?;
                for x in &mut probs {
                    *x /= sum;
                }
                if let Selection::DrawExplore(_, mix) = selection
                    && n > 1
                    && let Some(&eps) = mix.epsilon.get(&head)
                    && eps > 0.0
                {
                    let u = eps / n as f64;
                    let keep = 1.0 - eps;
                    for x in &mut probs {
                        *x = keep * (*x) + u;
                    }
                }
                for &x in &probs {
                    ensure(x > 0.0, "categorical probability underflow")?;
                }
                let chosen = match &mut selection {
                    Selection::Greedy => best,
                    Selection::Draw(rng)
                    | Selection::DrawTemp(rng, _)
                    | Selection::DrawExplore(rng, _) => {
                        if n == 1 {
                            0
                        } else {
                            let mut r = random(&mut rng[lane]);
                            probs
                                .iter()
                                .position(|pr| {
                                    r -= pr;
                                    r < 0.0
                                })
                                .unwrap_or(n - 1)
                        }
                    }
                    Selection::Force(given, _) => {
                        let token = given[lane].get(depth).ok_or_else(|| {
                            Error::Action(format!("incomplete path at prefix {depth}"))
                        })?;
                        cands
                            .iter()
                            .position(|c| c.token == *token)
                            .ok_or_else(|| {
                                Error::Action(format!("illegal {token:?} at prefix {depth}"))
                            })?
                    }
                    Selection::Recorded(recs, _) => recs[lane].choices[depth].chosen,
                };
                if !matches!(selection, Selection::Recorded(..)) {
                    paths[lane].push(cands[chosen].token);
                }
                // Recompute only the single chosen candidate key when advancing hidden (avoids storing all n keys).
                let need_next = match &selection {
                    Selection::Recorded(recs, _) => recs[lane].choices.len() > depth + 1,
                    _ => true,
                };
                if need_next {
                    let cand = &cands[chosen];
                    chosen_key.copy_from_slice(keys_b);
                    for (ov, &hv) in chosen_key.iter_mut().zip(head_wrow) {
                        *ov += hv;
                    }
                    for (col, &fv) in cand.features.iter().enumerate() {
                        if fv == 0.0 {
                            continue;
                        }
                        let wrow = &keys_w[col * h..(col + 1) * h];
                        for (ov, &wv) in chosen_key.iter_mut().zip(wrow) {
                            *ov += fv * wv;
                        }
                    }
                    if let Value::Entity(k) = cand.token.value {
                        let ptr = lookup_entity(lane_slots, k)?;
                        let emb = &sc.e_all[ptr * w..(ptr + 1) * w];
                        for (c, &ev) in emb.iter().enumerate() {
                            let wrow = &keys_w[(base_ent_row + c) * h..(base_ent_row + c + 1) * h];
                            for (ov, &wv) in chosen_key.iter_mut().zip(wrow) {
                                *ov += ev * wv;
                            }
                        }
                    }
                    ln_fwd_infer(&mut chosen_key, ln_k);
                    sc.dtmp[..h].copy_from_slice(hid);
                    sc.dtmp[h..2 * h].copy_from_slice(&chosen_key);
                    linear_row(
                        &sc.dtmp[..2 * h],
                        l.recurrence,
                        p,
                        &mut sc.dtmp2[..h],
                        false,
                    );
                    for c in 0..h {
                        sc.dtmp2[c] = hid[c] + silu_f32(sc.dtmp2[c]);
                    }
                    ln_fwd_infer(&mut sc.dtmp2[..h], ln_rec);
                    sc.cur_hidden[ho..ho + h].copy_from_slice(&sc.dtmp2[..h]);
                }
                traces[lane].log_prob += probs[chosen].ln();
                traces[lane].choices.push(Choice {
                    candidates: if store_trace {
                        cands.into_owned()
                    } else {
                        vec![]
                    },
                    chosen,
                    probabilities: probs,
                });
            }
            if !any_alive {
                break;
            }
        }
        if matches!(selection, Selection::Recorded(..)) {
            for t in &traces {
                ensure(t.value.is_finite(), "nonfinite value")?;
            }
        } else {
            for (pv, t) in providers.iter().zip(&traces) {
                ensure(
                    t.revision == pv.revision() && t.value.is_finite(),
                    "observation changed or nonfinite value",
                )?;
            }
        }
        Ok((traces, logits))
    })
}

/// Encode one state on `SCRATCH` and optionally return its unnormalized PopArt value.
/// Leaves `sc.slots[0..n_e]`, `sc.e_all[0..n_e * w]`, and `sc.cur_hidden[0..h]` populated.
#[allow(clippy::too_many_arguments)]
fn encode_single_infer(
    sc: &mut Scratch,
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    st: &State,
    task: usize,
    compute_value: bool,
) -> Result<f64> {
    let s = &model.schema;
    let p = &model.params;
    let w = model.network.width;
    let h = model.network.head;
    let kinds = s.kinds;
    let pool_by_kind = model.network.pool_by_kind;
    let cw = model.network.critic_width.unwrap_or(h);
    let fusion_in_dim = l.fusion.rows - 1;
    let n_tasks = l.critic.cols;

    st.validate(s)?;
    sc.slots.clear();
    sc.e_orig.clear();
    fill_sorted_slots(st, 0, &mut sc.slots, &mut sc.e_orig);
    let n_e = sc.slots.len();
    sc.e_all.resize(n_e * w, 0.0);
    sc.cur_hidden.resize(h, 0.0);
    sc.g0.resize(w, 0.0);
    sc.film_t0.resize(w, 0.0);
    sc.film_t1.resize(w, 0.0);
    sc.fusion_in.resize(fusion_in_dim, 0.0);
    sc.vh0.resize(cw, 0.0);
    sc.dtmp.resize((2 * w).max(cw).max(2 * h), 0.0);
    sc.dtmp2.resize((2 * w).max(cw).max(2 * h), 0.0);
    sc.kind_counts.resize(kinds, 0);

    let inputs_w = mat_slice(p, l.inputs);
    let inputs_b = &inputs_w[(s.entity + kinds) * w..];
    let ln_g = mat_slice(p, rel.ln_g);
    let ln_e = mat_slice(p, rel.ln_e);
    let ln_out = mat_slice(p, rel.ln_out);
    let ln_ctx = mat_slice(p, rel.ln_ctx);
    let critic_w = mat_slice(p, l.critic);

    if s.global == 0 {
        sc.g0.copy_from_slice(&mat_slice(p, l.global)[..w]);
    } else {
        linear_row(&st.global, l.global, p, &mut sc.g0, true);
    }
    ln_fwd_infer(&mut sc.g0, ln_g);
    for v in &mut sc.g0 {
        *v = silu_f32(*v);
    }
    sc.fusion_in.fill(0.0);
    sc.fusion_in[..w].copy_from_slice(&sc.g0);
    ln_fwd_infer(&mut sc.fusion_in[..w], ln_out);
    sc.fusion_in[w..2 * w].copy_from_slice(&sc.g0);

    sc.kind_counts.fill(0);
    if n_e > 0 {
        linear_row(&sc.g0, rel.film, p, &mut sc.dtmp[..2 * w], false);
        for c in 0..w {
            sc.film_t0[c] = 0.5 * sc.dtmp[c].tanh() + 1.0;
            sc.film_t1[c] = 0.5 * sc.dtmp[w + c].tanh();
        }
        for ei in 0..n_e {
            let ent = &st.entities[sc.e_orig[ei]];
            let kind = ent.kind;
            sc.kind_counts[kind] += 1;
            let eb = &mut sc.e_all[ei * w..(ei + 1) * w];
            eb.copy_from_slice(inputs_b);
            let krow = &inputs_w[(s.entity + kind) * w..(s.entity + kind + 1) * w];
            for (ov, &kv) in eb.iter_mut().zip(krow) {
                *ov += kv;
            }
            for (col, &fv) in ent.features.iter().enumerate() {
                if fv == 0.0 {
                    continue;
                }
                let wrow = &inputs_w[col * w..(col + 1) * w];
                for (ov, &wv) in eb.iter_mut().zip(wrow) {
                    *ov += fv * wv;
                }
            }
            ln_fwd_infer(eb, ln_e);
            for c in 0..w {
                eb[c] = eb[c] * sc.film_t0[c] + sc.film_t1[c];
            }
            ln_fwd_infer(eb, ln_out);
            let ps = if pool_by_kind {
                &mut sc.fusion_in[2 * w + kind * w..2 * w + (kind + 1) * w]
            } else {
                &mut sc.fusion_in[2 * w..3 * w]
            };
            for (pv, &ev) in ps.iter_mut().zip(eb.iter()) {
                *pv += ev;
            }
        }
        if pool_by_kind {
            for (k, &cnt) in sc.kind_counts.iter().enumerate() {
                if cnt > 1 {
                    let inv_c = 1.0 / cnt as f32;
                    for pv in &mut sc.fusion_in[2 * w + k * w..2 * w + (k + 1) * w] {
                        *pv *= inv_c;
                    }
                }
            }
        } else {
            let inv_c = 1.0 / n_e as f32;
            for pv in &mut sc.fusion_in[2 * w..3 * w] {
                *pv *= inv_c;
            }
        }
    }
    let cnt_off = if pool_by_kind {
        2 * w + kinds * w
    } else {
        3 * w
    };
    for (k, &cnt) in sc.kind_counts.iter().enumerate() {
        if cnt > 0 {
            sc.fusion_in[cnt_off + k] = (cnt as f32).ln_1p();
        }
    }
    let hid = &mut sc.cur_hidden[..h];
    if pool_by_kind {
        // Exact block-sparse fusion: skip empty entity-kind pooled slots whose entries are identically 0.0.
        let fw = mat_slice(p, l.fusion);
        let fk = l.fusion.rows - 1;
        hid.copy_from_slice(&fw[fk * h..(fk + 1) * h]);
        linear_row_add_dense(&sc.fusion_in[..2 * w], &fw[..2 * w * h], h, hid);
        for (k, &cnt) in sc.kind_counts.iter().enumerate() {
            if cnt > 0 {
                let start = 2 * w + k * w;
                linear_row_add_dense(
                    &sc.fusion_in[start..start + w],
                    &fw[start * h..(start + w) * h],
                    h,
                    hid,
                );
            }
        }
        for (k, &cnt) in sc.kind_counts.iter().enumerate() {
            if cnt > 0 {
                let row = cnt_off + k;
                let av = sc.fusion_in[row];
                let brow = &fw[row * h..(row + 1) * h];
                for (ov, &bv) in hid.iter_mut().zip(brow) {
                    *ov += av * bv;
                }
            }
        }
    } else {
        linear_row(&sc.fusion_in, l.fusion, p, hid, false);
    }
    ln_fwd_infer(hid, ln_ctx);
    for v in hid.iter_mut() {
        *v = silu_f32(*v);
    }
    if !compute_value {
        return Ok(0.0);
    }
    linear_row(hid, rel.critic_hidden, p, &mut sc.vh0, false);
    for v in &mut sc.vh0 {
        *v = silu_f32(*v);
    }
    for &(ln_m, lin_m) in &rel.critic_extra {
        sc.dtmp[..cw].copy_from_slice(&sc.vh0);
        ln_fwd_infer(&mut sc.dtmp[..cw], mat_slice(p, ln_m));
        for v in &mut sc.dtmp[..cw] {
            *v = silu_f32(*v);
        }
        linear_row(&sc.dtmp[..cw], lin_m, p, &mut sc.dtmp2[..cw], false);
        for c in 0..cw {
            sc.vh0[c] += sc.dtmp2[c];
        }
    }
    let tk = if n_tasks > 1 {
        task.min(n_tasks - 1)
    } else {
        0
    };
    let mut val = critic_w[cw * n_tasks + tk];
    for (c, &vv) in sc.vh0.iter().enumerate() {
        val += vv * critic_w[c * n_tasks + tk];
    }
    let unnorm = model.unnorm_value(task, f64::from(val));
    ensure(unnorm.is_finite(), "nonfinite value")?;
    Ok(unnorm)
}

pub(super) fn value_infer(
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    st: &State,
    task: usize,
) -> Result<f64> {
    SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        encode_single_infer(sc, model, l, rel, st, task, true)
    })
}

pub(super) fn value_infer_batch(
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    states: &[&State],
    task: usize,
) -> Result<Vec<f64>> {
    SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        let mut out = Vec::with_capacity(states.len());
        for &st in states {
            out.push(encode_single_infer(sc, model, l, rel, st, task, true)?);
        }
        Ok(out)
    })
}

/// Reset the lazy per-entity key projection cache in O(1) via generation stamp.
#[inline]
fn reset_ent_key_cache(sc: &mut Scratch, num_entities: usize, h: usize) {
    let need = num_entities * h;
    if sc.ent_key_proj.len() < need {
        sc.ent_key_proj.resize(need, 0.0);
    }
    if sc.ent_key_ready.len() < num_entities {
        sc.ent_key_ready.resize(num_entities, 0);
    }
    sc.ent_key_stamp = sc.ent_key_stamp.wrapping_add(1);
    if sc.ent_key_stamp == 0 {
        sc.ent_key_ready.fill(0);
        sc.ent_key_stamp = 1;
    }
}

/// Add the entity embedding contribution `e_all[ptr] @ keys_w[base_ent_row..]`
/// into `key_buf`, computing and caching the projection on first access.
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_cached_ent_key(
    key_buf: &mut [f32],
    ptr: usize,
    w: usize,
    h: usize,
    base_ent_row: usize,
    e_all: &[f32],
    keys_w: &[f32],
    ent_key_proj: &mut [f32],
    ent_key_ready: &mut [u32],
    stamp: u32,
) {
    let off = ptr * h;
    if ent_key_ready[ptr] != stamp {
        let dst = &mut ent_key_proj[off..off + h];
        dst.fill(0.0);
        let emb = &e_all[ptr * w..(ptr + 1) * w];
        linear_row_add_dense(
            emb,
            &keys_w[base_ent_row * h..(base_ent_row + w) * h],
            h,
            dst,
        );
        ent_key_ready[ptr] = stamp;
    }
    let cached = &ent_key_proj[off..off + h];
    for (ov, &cv) in key_buf.iter_mut().zip(cached) {
        *ov += cv;
    }
}

/// Zero-trace single-state autoregressive token decoder for fast learned planning
/// rollouts. Matches `sample` / `sample_batch_with_temperature` bit-for-bit on
/// tokens and RNG advancement while avoiding `State`/`Schema`/`Choice` cloning.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_single_infer(
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    st: &State,
    provider: &dyn Provider,
    rng: &mut u64,
    temperature: f64,
    greedy: bool,
) -> Result<Vec<Token>> {
    let s = &model.schema;
    let p = &model.params;
    let w = model.network.width;
    let h = model.network.head;
    let (priors, gain) = model.prior_heads();
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let keys_w = mat_slice(p, l.keys);
    let keys_b = &keys_w[(l.keys.rows - 1) * h..];
    let ln_k = mat_slice(p, rel.ln_k);
    let ln_q = mat_slice(p, rel.ln_q);
    let ln_rec = mat_slice(p, rel.ln_rec);
    let query_w = mat_slice(p, l.query);
    let base_ent_row = s.candidate + s.heads;

    SCRATCH.with(|cell| -> Result<Vec<Token>> {
        let sc = &mut *cell.borrow_mut();
        let _ = encode_single_infer(sc, model, l, rel, st, 0, false)?;
        let num_entities = sc.slots.len();
        reset_ent_key_cache(sc, num_entities, h);
        let stamp = sc.ent_key_stamp;

        let mut tokens = Vec::with_capacity(s.max_len.min(8));
        sc.q_buf.resize(h, 0.0);
        sc.key_buf.resize(h, 0.0);
        sc.beam_rec_in.resize(2 * h, 0.0);
        sc.beam_rec_out.resize(h, 0.0);
        let mut local_rng = *rng;

        for depth in 0..=s.max_len {
            match provider.next(&tokens)? {
                Support::Complete => {
                    ensure(depth > 0, "empty completed action")?;
                    *rng = local_rng;
                    return Ok(tokens);
                }
                Support::Terminal => {
                    return Err(Error::Action("terminal provider in decode_tokens".into()));
                }
                Support::More(mut cs) => {
                    ensure(depth < s.max_len, "action exceeded schema bound")?;
                    check_support_sorted(s, &sc.slots, &cs)?;
                    cs.sort_unstable_by_key(|c| c.token);
                    ensure(
                        cs.windows(2).all(|pr| pr[0].token < pr[1].token),
                        "duplicate candidate binding",
                    )?;
                    let head = cs[0].token.head;
                    let n = cs.len();
                    let head_wrow = &keys_w
                        [(s.candidate + head as usize) * h..(s.candidate + head as usize + 1) * h];

                    let chosen_idx = if n == 1 {
                        // Singleton: no RNG draw needed, compute key once for recurrence.
                        let cand = &cs[0];
                        sc.key_buf.copy_from_slice(keys_b);
                        for (ov, &hv) in sc.key_buf.iter_mut().zip(head_wrow) {
                            *ov += hv;
                        }
                        for (col, &fv) in cand.features.iter().enumerate() {
                            if fv == 0.0 {
                                continue;
                            }
                            let wrow = &keys_w[col * h..(col + 1) * h];
                            for (ov, &wv) in sc.key_buf.iter_mut().zip(wrow) {
                                *ov += fv * wv;
                            }
                        }
                        if let Value::Entity(k) = cand.token.value {
                            let ptr = lookup_entity(&sc.slots, k)?;
                            add_cached_ent_key(
                                &mut sc.key_buf,
                                ptr,
                                w,
                                h,
                                base_ent_row,
                                &sc.e_all,
                                keys_w,
                                &mut sc.ent_key_proj,
                                &mut sc.ent_key_ready,
                                stamp,
                            );
                        }
                        ln_fwd_infer(&mut sc.key_buf, ln_k);
                        sc.beam_rec_in[h..2 * h].copy_from_slice(&sc.key_buf);
                        0usize
                    } else {
                        let qrow = &query_w[head as usize * h..(head as usize + 1) * h];
                        for c in 0..h {
                            sc.q_buf[c] = sc.cur_hidden[c] + qrow[c];
                        }
                        ln_fwd_infer(&mut sc.q_buf, ln_q);
                        let prior_idx = priors.binary_search(&head).ok();
                        if let Some(pr) = prior_idx {
                            let gs = &p[l.residual_heads.start + pr * h
                                ..l.residual_heads.start + (pr + 1) * h];
                            for c in 0..h {
                                sc.q_buf[c] *= gs[c] * gain;
                            }
                        }
                        let offsets = prior_idx.map(|pr| {
                            let st_off = l.offsets.start + pr * l.offsets.cols;
                            &p[st_off..st_off + l.offsets.cols]
                        });
                        sc.beam_probs.clear();
                        sc.beam_cand_keys.clear();
                        let mut best = 0usize;
                        let mut best_lv = f64::NEG_INFINITY;
                        for (j, cand) in cs.iter().enumerate() {
                            sc.key_buf.copy_from_slice(keys_b);
                            for (ov, &hv) in sc.key_buf.iter_mut().zip(head_wrow) {
                                *ov += hv;
                            }
                            for (col, &fv) in cand.features.iter().enumerate() {
                                if fv == 0.0 {
                                    continue;
                                }
                                let wrow = &keys_w[col * h..(col + 1) * h];
                                for (ov, &wv) in sc.key_buf.iter_mut().zip(wrow) {
                                    *ov += fv * wv;
                                }
                            }
                            let mut ent_ptr = usize::MAX;
                            if let Value::Entity(k) = cand.token.value {
                                let ptr = lookup_entity(&sc.slots, k)?;
                                ent_ptr = ptr;
                                add_cached_ent_key(
                                    &mut sc.key_buf,
                                    ptr,
                                    w,
                                    h,
                                    base_ent_row,
                                    &sc.e_all,
                                    keys_w,
                                    &mut sc.ent_key_proj,
                                    &mut sc.ent_key_ready,
                                    stamp,
                                );
                            }
                            ln_fwd_infer(&mut sc.key_buf, ln_k);
                            sc.beam_cand_keys.extend_from_slice(&sc.key_buf);

                            let mut sc_val = dot_f32(&sc.q_buf, &sc.key_buf) * inv_sqrt_h;
                            if let Some(ref ccfg) = model.context
                                && ccfg.heads.binary_search(&head).is_ok()
                            {
                                let cw_ctx = mat_slice(p, l.context);
                                let ccols = h + 1;
                                let hid = &sc.cur_hidden[..h];
                                let mut acc = 0.0_f32;
                                let hrow = &cw_ctx[(s.candidate + head as usize) * ccols..];
                                acc += dot_f32(&hrow[..h], hid) + hrow[h];
                                for (col, &fv) in cand.features.iter().enumerate() {
                                    if fv == 0.0 {
                                        continue;
                                    }
                                    let crow = &cw_ctx[col * ccols..];
                                    acc += fv * (dot_f32(&crow[..h], hid) + crow[h]);
                                }
                                if ent_ptr != usize::MAX {
                                    let emb = &sc.e_all[ent_ptr * w..(ent_ptr + 1) * w];
                                    for (c, &ev) in emb.iter().enumerate() {
                                        let crow = &cw_ctx[(base_ent_row + c) * ccols..];
                                        acc += ev * (dot_f32(&crow[..h], hid) + crow[h]);
                                    }
                                }
                                sc_val += acc * ccfg.gain;
                            }
                            let adj = offsets.map_or(0.0_f64, |ws| {
                                f64::from(gain)
                                    * ws.iter()
                                        .zip(&cand.features)
                                        .map(|(&a, &bv)| f64::from(a) * f64::from(bv))
                                        .sum::<f64>()
                            });
                            let mut lv = f64::from(sc_val) + cand.bias + adj;
                            if !greedy && temperature != 1.0 {
                                lv /= temperature;
                            }
                            if lv > best_lv {
                                best_lv = lv;
                                best = j;
                            }
                            sc.beam_probs.push(lv);
                        }
                        let idx = if greedy {
                            ensure(best_lv.is_finite(), "nonfinite logits")?;
                            best
                        } else {
                            let mx = sc.beam_probs[best];
                            let mut sum = 0.0_f64;
                            for x in &mut sc.beam_probs {
                                *x = (*x - mx).exp();
                                sum += *x;
                            }
                            ensure(sum.is_finite() && sum > 0.0, "nonfinite logits")?;
                            for x in &mut sc.beam_probs {
                                *x /= sum;
                                ensure(*x > 0.0, "categorical probability underflow")?;
                            }
                            let mut r = random(&mut local_rng);
                            sc.beam_probs
                                .iter()
                                .position(|pr| {
                                    r -= pr;
                                    r < 0.0
                                })
                                .unwrap_or(n - 1)
                        };
                        sc.beam_rec_in[h..2 * h]
                            .copy_from_slice(&sc.beam_cand_keys[idx * h..(idx + 1) * h]);
                        idx
                    };

                    tokens.push(cs[chosen_idx].token);
                    sc.beam_rec_in[..h].copy_from_slice(&sc.cur_hidden[..h]);
                    linear_row(
                        &sc.beam_rec_in,
                        l.recurrence,
                        p,
                        &mut sc.beam_rec_out,
                        false,
                    );
                    for c in 0..h {
                        sc.beam_rec_out[c] = sc.cur_hidden[c] + silu_f32(sc.beam_rec_out[c]);
                    }
                    ln_fwd_infer(&mut sc.beam_rec_out, ln_rec);
                    sc.cur_hidden[..h].copy_from_slice(&sc.beam_rec_out);
                }
            }
        }
        Err(Error::Action("action exceeded schema bound".into()))
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn beam_infer(
    model: &Model,
    l: &Layout,
    rel: &RelationalLayout,
    st: &State,
    provider: &dyn Provider,
    beam_width: usize,
    anchors: &[Vec<Token>],
    temperature: f64,
    task: usize,
) -> Result<BeamOutput> {
    use super::beam::{BeamChild, finalize_beam, inherit_anchors, select_beam_children};

    let s = &model.schema;
    let p = &model.params;
    let w = model.network.width;
    let h = model.network.head;
    let (priors, gain) = model.prior_heads();
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let keys_w = mat_slice(p, l.keys);
    let keys_b = &keys_w[(l.keys.rows - 1) * h..];
    let ln_k = mat_slice(p, rel.ln_k);
    let ln_q = mat_slice(p, rel.ln_q);
    let ln_rec = mat_slice(p, rel.ln_rec);
    let query_w = mat_slice(p, l.query);
    let base_ent_row = s.candidate + s.heads;

    SCRATCH.with(|cell| -> Result<BeamOutput> {
        let sc = &mut *cell.borrow_mut();
        let value = encode_single_infer(sc, model, l, rel, st, task, true)?;
        let num_entities = sc.slots.len();
        reset_ent_key_cache(sc, num_entities, h);
        let stamp = sc.ent_key_stamp;

        struct ActiveNode {
            tokens: Vec<Token>,
            hidden: Vec<f32>,
            log_prob: f64,
            anchor_ids: Vec<usize>,
        }

        let mut active = vec![ActiveNode {
            tokens: Vec::new(),
            hidden: sc.cur_hidden[..h].to_vec(),
            log_prob: 0.0,
            anchor_ids: (0..anchors.len()).collect(),
        }];
        let mut completed = Vec::new();
        let mut exhaustive = true;
        sc.q_buf.resize(h, 0.0);
        sc.key_buf.resize(h, 0.0);
        sc.beam_rec_in.resize(2 * h, 0.0);
        sc.beam_rec_out.resize(h, 0.0);

        for depth in 0..=s.max_len {
            if active.is_empty() {
                break;
            }
            sc.beam_cand_keys.clear();
            let mut live_parents: Vec<usize> = Vec::new();
            let mut flat_offsets: Vec<usize> = Vec::new();
            let mut all_children: Vec<BeamChild> = Vec::new();

            for (p_idx, node) in active.iter().enumerate() {
                match provider.next(&node.tokens)? {
                    Support::Complete => {
                        ensure(depth > 0, "empty completed action")?;
                        completed.push(ScoredPath {
                            tokens: node.tokens.clone(),
                            log_prob: node.log_prob,
                        });
                    }
                    Support::Terminal => {
                        return Err(Error::Action("terminal provider in beam_search".into()));
                    }
                    Support::More(mut cs) => {
                        ensure(depth < s.max_len, "action exceeded schema bound")?;
                        check_support_sorted(s, &sc.slots, &cs)?;
                        cs.sort_unstable_by_key(|c| c.token);
                        ensure(
                            cs.windows(2).all(|pr| pr[0].token < pr[1].token),
                            "duplicate candidate binding",
                        )?;
                        let local_i = live_parents.len();
                        live_parents.push(p_idx);
                        flat_offsets.push(sc.beam_cand_keys.len() / h);

                        let head = cs[0].token.head;
                        let hid = &node.hidden;
                        let qrow = &query_w[head as usize * h..(head as usize + 1) * h];
                        for c in 0..h {
                            sc.q_buf[c] = hid[c] + qrow[c];
                        }
                        ln_fwd_infer(&mut sc.q_buf, ln_q);
                        let prior_idx = priors.binary_search(&head).ok();
                        if let Some(pr) = prior_idx {
                            let gs = &p[l.residual_heads.start + pr * h
                                ..l.residual_heads.start + (pr + 1) * h];
                            for c in 0..h {
                                sc.q_buf[c] *= gs[c] * gain;
                            }
                        }
                        let offsets = prior_idx.map(|pr| {
                            let st_off = l.offsets.start + pr * l.offsets.cols;
                            &p[st_off..st_off + l.offsets.cols]
                        });
                        let head_wrow = &keys_w[(s.candidate + head as usize) * h
                            ..(s.candidate + head as usize + 1) * h];

                        sc.beam_probs.clear();
                        let mut best = 0usize;
                        for (j, cand) in cs.iter().enumerate() {
                            sc.key_buf.copy_from_slice(keys_b);
                            for (ov, &hv) in sc.key_buf.iter_mut().zip(head_wrow) {
                                *ov += hv;
                            }
                            for (col, &fv) in cand.features.iter().enumerate() {
                                if fv == 0.0 {
                                    continue;
                                }
                                let wrow = &keys_w[col * h..(col + 1) * h];
                                for (ov, &wv) in sc.key_buf.iter_mut().zip(wrow) {
                                    *ov += fv * wv;
                                }
                            }
                            let mut ent_ptr = usize::MAX;
                            if let Value::Entity(k) = cand.token.value {
                                let ptr = lookup_entity(&sc.slots, k)?;
                                ent_ptr = ptr;
                                add_cached_ent_key(
                                    &mut sc.key_buf,
                                    ptr,
                                    w,
                                    h,
                                    base_ent_row,
                                    &sc.e_all,
                                    keys_w,
                                    &mut sc.ent_key_proj,
                                    &mut sc.ent_key_ready,
                                    stamp,
                                );
                            }
                            ln_fwd_infer(&mut sc.key_buf, ln_k);
                            sc.beam_cand_keys.extend_from_slice(&sc.key_buf);

                            let mut sc_val = dot_f32(&sc.q_buf, &sc.key_buf) * inv_sqrt_h;
                            if let Some(ref ccfg) = model.context
                                && ccfg.heads.binary_search(&head).is_ok()
                            {
                                let cw_ctx = mat_slice(p, l.context);
                                let ccols = h + 1;
                                let mut acc = 0.0_f32;
                                let hrow = &cw_ctx[(s.candidate + head as usize) * ccols..];
                                acc += dot_f32(&hrow[..h], hid) + hrow[h];
                                for (col, &fv) in cand.features.iter().enumerate() {
                                    if fv == 0.0 {
                                        continue;
                                    }
                                    let crow = &cw_ctx[col * ccols..];
                                    acc += fv * (dot_f32(&crow[..h], hid) + crow[h]);
                                }
                                if ent_ptr != usize::MAX {
                                    let emb = &sc.e_all[ent_ptr * w..(ent_ptr + 1) * w];
                                    for (c, &ev) in emb.iter().enumerate() {
                                        let crow = &cw_ctx[(base_ent_row + c) * ccols..];
                                        acc += ev * (dot_f32(&crow[..h], hid) + crow[h]);
                                    }
                                }
                                sc_val += acc * ccfg.gain;
                            }
                            let adj = offsets.map_or(0.0_f64, |ws| {
                                f64::from(gain)
                                    * ws.iter()
                                        .zip(&cand.features)
                                        .map(|(&a, &bv)| f64::from(a) * f64::from(bv))
                                        .sum::<f64>()
                            });
                            let lv = (f64::from(sc_val) + cand.bias + adj) / temperature;
                            if lv
                                > sc.beam_probs
                                    .get(best)
                                    .copied()
                                    .unwrap_or(f64::NEG_INFINITY)
                            {
                                best = j;
                            }
                            sc.beam_probs.push(lv);
                        }
                        let mx = sc.beam_probs[best];
                        let mut sum = 0.0_f64;
                        for x in &mut sc.beam_probs {
                            *x = (*x - mx).exp();
                            sum += *x;
                        }
                        ensure(sum.is_finite() && sum > 0.0, "nonfinite logits")?;
                        for x in &mut sc.beam_probs {
                            *x /= sum;
                            ensure(*x > 0.0, "categorical probability underflow")?;
                        }
                        for (j, cand) in cs.iter().enumerate() {
                            let mut tokens = Vec::with_capacity(node.tokens.len() + 1);
                            tokens.extend_from_slice(&node.tokens);
                            tokens.push(cand.token);
                            let anchor_ids = inherit_anchors(
                                &node.anchor_ids,
                                anchors,
                                depth,
                                cand.token,
                                j == best,
                            );
                            all_children.push(BeamChild {
                                parent: local_i,
                                cand_idx: j,
                                tokens,
                                log_prob: node.log_prob + sc.beam_probs[j].ln(),
                                anchor_ids,
                            });
                        }
                    }
                }
            }

            if all_children.is_empty() {
                break;
            }
            let kept = select_beam_children(all_children, beam_width, &mut exhaustive);
            let mut next_active = Vec::with_capacity(kept.len());
            for child in kept {
                let parent_node = &active[live_parents[child.parent]];
                let key_idx = flat_offsets[child.parent] + child.cand_idx;
                let chosen_key = &sc.beam_cand_keys[key_idx * h..(key_idx + 1) * h];
                sc.beam_rec_in[..h].copy_from_slice(&parent_node.hidden);
                sc.beam_rec_in[h..2 * h].copy_from_slice(chosen_key);
                linear_row(
                    &sc.beam_rec_in,
                    l.recurrence,
                    p,
                    &mut sc.beam_rec_out,
                    false,
                );
                for c in 0..h {
                    sc.beam_rec_out[c] = parent_node.hidden[c] + silu_f32(sc.beam_rec_out[c]);
                }
                ln_fwd_infer(&mut sc.beam_rec_out, ln_rec);
                next_active.push(ActiveNode {
                    tokens: child.tokens,
                    hidden: sc.beam_rec_out.clone(),
                    log_prob: child.log_prob,
                    anchor_ids: child.anchor_ids,
                });
            }
            active = next_active;
        }

        finalize_beam(value, completed, exhaustive)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ToyProv {
        schema: Schema,
        rev: u64,
        keys: Vec<u64>,
    }
    impl Provider for ToyProv {
        fn schema(&self) -> Schema {
            self.schema.clone()
        }
        fn revision(&self) -> u64 {
            self.rev
        }
        fn next(&self, prefix: &[Token]) -> Result<Support> {
            match prefix.len() {
                0 => Ok(Support::More(vec![
                    Candidate {
                        token: Token {
                            head: 0,
                            value: Value::Flag(false),
                        },
                        features: vec![1.0, 0.0, 0.0],
                        bias: 0.25,
                    },
                    Candidate {
                        token: Token {
                            head: 0,
                            value: Value::Flag(true),
                        },
                        features: vec![0.0, 1.0, -0.5],
                        bias: -0.1,
                    },
                ])),
                1 if prefix[0].value == Value::Flag(true) => Ok(Support::More(
                    (0..3)
                        .map(|c| Candidate {
                            token: Token {
                                head: 1,
                                value: Value::Category(c),
                            },
                            features: vec![c as f32 * 0.3, 0.0, 1.0],
                            bias: 0.05 * c as f64,
                        })
                        .collect(),
                )),
                2 if !self.keys.is_empty() && prefix[1].value != Value::Category(0) => {
                    Ok(Support::More(
                        self.keys
                            .iter()
                            .enumerate()
                            .map(|(i, &k)| Candidate {
                                token: Token {
                                    head: 2,
                                    value: Value::Entity(k),
                                },
                                features: vec![0.0, (i as f32) * 0.25, -0.2],
                                bias: -0.02 * i as f64,
                            })
                            .collect(),
                    ))
                }
                _ => Ok(Support::Complete),
            }
        }
    }

    fn make_state(seed: u64, s: &Schema, n_ent: usize) -> State {
        let mut r = seed;
        let global = (0..s.global)
            .map(|_| {
                if random(&mut r) < 0.4 {
                    0.0
                } else {
                    (random(&mut r) * 2.0 - 1.0) as f32
                }
            })
            .collect();
        let mut entities: Vec<Entity> = (0..n_ent)
            .map(|i| Entity {
                key: 100 + ((i * 7 + seed as usize) % 97) as u64 + (i as u64) * 100,
                kind: (random(&mut r) * s.kinds as f64) as usize % s.kinds,
                features: (0..s.entity)
                    .map(|_| {
                        if random(&mut r) < 0.6 {
                            0.0
                        } else {
                            (random(&mut r) * 2.0 - 1.0) as f32
                        }
                    })
                    .collect(),
            })
            .collect();
        if seed % 2 == 1 {
            entities.reverse();
        }
        State { global, entities }
    }

    fn assert_close(label: &str, a: f64, b: f64, tol: f64) {
        let d = (a - b).abs();
        assert!(
            d <= tol,
            "{label}: fast={a:.8e} burn={b:.8e} diff={d:.8e} > tol={tol:.1e}"
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_config(
        name: &str,
        s: Schema,
        net: Network,
        use_popart: bool,
        use_priors: bool,
        split_shared: bool,
        logit_l2: f64,
        use_ctx: bool,
    ) {
        let mut m = Model::new(s.clone(), net, 42).unwrap();
        if use_popart {
            m = m.with_popart(3, 0.2, 1e-2, 42).unwrap();
        }
        if use_priors {
            m = m.with_prior_heads(&[0, 2], 0.7).unwrap();
        }
        if use_ctx {
            m = m.with_context_heads(&[1, 2], 0.8).unwrap();
        }
        if use_popart {
            m.update_popart(0, &[2.5, 3.1]).unwrap();
            m.update_popart(1, &[-1.0, -0.5]).unwrap();
            m.update_popart(2, &[0.4, 0.9]).unwrap();
        }
        let l = m.layout().unwrap();
        let rel = l.relational.as_ref().unwrap();
        assert!(m.uses_fast_rel(&l), "{name}: expected fast_rel");

        let counts = [0, 5, 11, 4, 8, 2];
        let states: Vec<State> = counts
            .iter()
            .enumerate()
            .map(|(i, &ne)| make_state(1000 + i as u64, &s, ne))
            .collect();
        let provs: Vec<ToyProv> = states
            .iter()
            .enumerate()
            .map(|(i, st)| ToyProv {
                schema: s.clone(),
                rev: i as u64 + 1,
                keys: st.entities.iter().take(4).map(|e| e.key).collect(),
            })
            .collect();
        let srefs: Vec<&State> = states.iter().collect();
        let prefs: Vec<&dyn Provider> = provs.iter().map(|p| p as &dyn Provider).collect();
        let tasks = vec![0, 1, 2, 1, 0, 2];

        // 1. Inference parity (Draw)
        let mut rng_f = vec![11, 22, 33, 44, 55, 66];
        let mut rng_b = rng_f.clone();
        let (tr_f, _) = forward_infer(
            &m,
            &l,
            rel,
            &srefs,
            &prefs,
            Some(&tasks),
            Selection::Draw(&mut rng_f),
            false,
            true,
        )
        .unwrap();
        let w = vec_on(&m.params, &infer_device());
        let fw_b = m
            .forward_with_tasks(
                &srefs,
                &prefs,
                Some(&tasks),
                Selection::Draw(&mut rng_b),
                &w,
                false,
                true,
            )
            .unwrap();
        for (i, (tf, tb)) in tr_f.iter().zip(&fw_b.traces).enumerate() {
            assert_close(&format!("{name}/val[{i}]"), tf.value, tb.value, 2e-5);
            assert_eq!(tf.tokens(), tb.tokens(), "{name}/tok[{i}]");
            assert_close(&format!("{name}/lp[{i}]"), tf.log_prob, tb.log_prob, 2e-5);
        }

        // Perturb weights slightly so PPO ratio != 1.0 and clipping engages.
        let mut rng_p = 777u64;
        let traces_old = tr_f;
        let mut m2 = m.clone();
        for x in &mut m2.params {
            *x += ((random(&mut rng_p) * 2.0 - 1.0) * 0.15) as f32;
        }
        let l2 = m2.layout().unwrap();
        let rel2 = l2.relational.as_ref().unwrap();

        // 2. Logits parity on recorded trace
        let (_, lg_f) = forward_infer(
            &m2,
            &l2,
            rel2,
            &[&traces_old[1].state],
            &[],
            None,
            Selection::Recorded(&[&traces_old[1]], true),
            false,
            false,
        )
        .unwrap();
        let w2 = vec_on(&m2.params, &infer_device());
        let lg_b = m2
            .replay_with_scores(&[&traces_old[1]], &w2, true, false, false)
            .unwrap()
            .logits;
        for (d, (af, ab)) in lg_f[0].iter().zip(&lg_b[0]).enumerate() {
            for (j, (&xf, &xb)) in af.iter().zip(ab).enumerate() {
                assert_close(&format!("{name}/logit[{d}][{j}]"), xf, xb, 5e-5);
            }
        }

        // 3. Full PPO gradient parity (including shared_critic split)
        let rows: Vec<Row<'_>> = traces_old
            .iter()
            .enumerate()
            .map(|(i, t)| Row {
                behavior: t,
                target: Some(Target {
                    advantage: if i % 2 == 0 { 1.35 } else { -0.85 },
                    target: 0.4 * i as f64 - 0.9,
                    delta: 0.1,
                    discount: 0.99,
                    reward: 0.2,
                }),
                score: None,
                weight: 1.0 / (i as f64 + 1.0),
                task: tasks[i],
            })
            .collect();
        let opt = Optim {
            lr: 1e-3,
            clip: Some(0.2),
            entropy: 0.01,
            critic: 0.5,
            logit_l2,
            max_grad: 1.0,
            normalize: true,
            ..Default::default()
        };
        let mut he = HeadEntropy::new();
        he.insert(2, 0.03);
        let shared_len = if split_shared { l2.counts.shared } else { 0 };
        let mut of = Objective::empty(m2.params.len(), shared_len);
        let mut ob = Objective::empty(m2.params.len(), shared_len);
        accumulate(
            &mut of,
            &m2,
            &l2,
            rel2,
            &rows,
            opt,
            Some(&he),
            GradMask::ALL,
            true,
        )
        .unwrap();
        ob.accumulate_burn(&m2, &l2, &rows, opt, Some(&he), GradMask::ALL, true)
            .unwrap();

        assert_close(&format!("{name}/loss"), of.stats.loss, ob.stats.loss, 5e-5);
        assert_close(&format!("{name}/nll"), of.stats.nll, ob.stats.nll, 5e-5);
        assert_close(
            &format!("{name}/kl"),
            of.stats.approx_kl,
            ob.stats.approx_kl,
            5e-5,
        );
        assert_close(
            &format!("{name}/ve"),
            of.stats.value_error,
            ob.stats.value_error,
            5e-5,
        );
        let max_g = of
            .grads
            .iter()
            .zip(&ob.grads)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_g < 2e-4, "{name}/grads max_diff={max_g:.6e}");
        if split_shared {
            let max_sc = of
                .shared_critic
                .iter()
                .zip(&ob.shared_critic)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_sc < 2e-4, "{name}/shared_critic max_diff={max_sc:.6e}");
        }
    }

    #[test]
    fn fast_rel_matches_burn_across_configs() {
        let s = Schema {
            namespace: "toy".into(),
            version: 1,
            max_len: 4,
            heads: 4,
            kinds: 5,
            entity: 16,
            global: 10,
            candidate: 3,
        };
        let base = Network {
            encoder: Encoder::Relational,
            width: 16,
            depth: 0,
            attention: 16,
            attn_heads: 4,
            head: 16,
            ..Default::default()
        };
        check_config("base", s.clone(), base, false, false, false, 0.0, false);
        check_config(
            "split_zloss",
            s.clone(),
            base,
            false,
            false,
            true,
            0.005,
            false,
        );
        check_config(
            "pool_by_kind",
            s.clone(),
            Network {
                pool_by_kind: true,
                ..base
            },
            false,
            false,
            true,
            0.0,
            false,
        );
        check_config(
            "bigcrit_d3",
            s.clone(),
            Network {
                critic_width: Some(24),
                critic_depth: Some(3),
                ..base
            },
            false,
            false,
            true,
            0.0,
            false,
        );
        check_config(
            "popart_priors_ctx",
            s.clone(),
            Network {
                pool_by_kind: true,
                ..base
            },
            true,
            true,
            true,
            0.002,
            true,
        );
        let s0 = Schema { global: 0, ..s };
        check_config(
            "no_global",
            s0,
            Network {
                width: 32,
                head: 32,
                ..base
            },
            false,
            false,
            false,
            0.0,
            false,
        );
    }
}
