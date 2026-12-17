//! Multi-task gradient decomposition and gradient-conflict projection (PCGrad).
use super::*;

/// Full decomposition of a frozen minibatch descent gradient into PPO policy,
/// entropy regularization, and critic components (`total == ppo_actor + entropy + critic`).
pub struct GradientParts {
    pub ppo_actor: Vec<f64>,
    pub entropy: Vec<f64>,
    pub critic: Vec<f64>,
    pub total: Vec<f64>,
    pub stats: Stats,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PcGradStats {
    pub tasks: usize,
    pub pairs: usize,
    pub conflicts: usize,
    pub mean_cos: f64,
    pub retention_ratio: f64,
    pub raw_norm: f64,
    pub projected_norm: f64,
}

pub fn cosine(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    let mut dot = 0.;
    let mut na = 0.;
    let mut nb = 0.;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let d = (na * nb).sqrt();
    (d > 0. && d.is_finite()).then(|| (dot / d).clamp(-1., 1.))
}

/// Project Conflicting Gradients (Yu et al., 2020) over per-task descent
/// gradients. Optionally scales each projected task gradient by `weights`
/// (defaults to uniform `1 / grads.len()` when `None`).
pub fn pcgrad_combine(
    grads: &[Vec<f64>],
    weights: Option<&[f64]>,
    seed: u64,
) -> Result<(Vec<f64>, PcGradStats)> {
    ensure(
        !grads.is_empty(),
        "pcgrad requires at least one task gradient",
    )?;
    let dim = grads[0].len();
    ensure(
        grads.iter().all(|g| g.len() == dim),
        "pcgrad gradient dimension mismatch",
    )?;
    if let Some(w) = weights {
        ensure(
            w.len() == grads.len() && w.iter().all(|x| x.is_finite() && *x >= 0.),
            "invalid pcgrad weights",
        )?;
    }
    let k = grads.len();
    let w_sum: f64 = weights.map_or(k as f64, |w| w.iter().sum());
    ensure(w_sum > 0., "pcgrad weights must sum to > 0")?;
    let w_norm: Vec<f64> = match weights {
        Some(w) => w.iter().map(|&x| x / w_sum).collect(),
        None => vec![1. / k as f64; k],
    };

    let mut raw_avg = vec![0.; dim];
    let mut weighted_norm_sum = 0.;
    for (g, &wi) in grads.iter().zip(&w_norm) {
        weighted_norm_sum += wi * norm(g);
        for (dst, &x) in raw_avg.iter_mut().zip(g) {
            *dst += wi * x;
        }
    }
    let raw_norm = norm(&raw_avg);

    let mut pairs = 0usize;
    let mut conflicts = 0usize;
    let mut cos_sum = 0.;
    let mut cos_n = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            pairs += 1;
            if let Some(c) = cosine(&grads[i], &grads[j]) {
                cos_sum += c;
                cos_n += 1;
                if c < 0. {
                    conflicts += 1;
                }
            }
        }
    }

    let mut rng = seed ^ 0x6a09_e667_bb67_ae85;
    let mut projected = grads.to_vec();
    let mut order: Vec<usize> = (0..k).collect();
    for (i, gi) in projected.iter_mut().enumerate() {
        for a in (1..k).rev() {
            let b = (random(&mut rng) * (a + 1) as f64) as usize;
            order.swap(a, b);
        }
        for &j in &order {
            if j == i {
                continue;
            }
            let gj = &grads[j];
            let mut dot = 0.;
            let mut nj2 = 0.;
            for (&x, &y) in gi.iter().zip(gj) {
                dot += x * y;
                nj2 += y * y;
            }
            if dot < 0. && nj2 > 1e-24 {
                let coeff = dot / nj2;
                for (x, &y) in gi.iter_mut().zip(gj) {
                    *x -= coeff * y;
                }
            }
        }
    }

    let mut out = vec![0.; dim];
    for (g, &wi) in projected.iter().zip(&w_norm) {
        for (dst, &x) in out.iter_mut().zip(g) {
            *dst += wi * x;
        }
    }
    let projected_norm = norm(&out);
    let stats = PcGradStats {
        tasks: k,
        pairs,
        conflicts,
        mean_cos: if cos_n > 0 {
            cos_sum / cos_n as f64
        } else {
            0.
        },
        retention_ratio: if weighted_norm_sum > 0. {
            raw_norm / weighted_norm_sum
        } else {
            0.
        },
        raw_norm,
        projected_norm,
    };
    Ok((out, stats))
}
