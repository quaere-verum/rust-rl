//! Multi-task PopArt (Hessel et al., 2019) adaptive value normalization.
//!
//! Tracks per-task running first and second moments of value targets and
//! preserves unnormalized scalar predictions `sigma_k * (w_k^T h + b_k) + mu_k`
//! whenever the normalization parameters `(mu_k, sigma_k)` change.
use crate::{Result, core::ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopArt {
    pub num_tasks: usize,
    pub beta: f64,
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub mean: Vec<f64>,
    pub second: Vec<f64>,
    pub sigma: Vec<f64>,
    pub updates: Vec<u64>,
}

impl PopArt {
    pub fn new(num_tasks: usize, beta: f64, sigma_min: f64) -> Result<Self> {
        let s = Self {
            num_tasks,
            beta,
            sigma_min,
            sigma_max: 1e4,
            mean: vec![0.; num_tasks],
            second: vec![1.; num_tasks],
            sigma: vec![1.; num_tasks],
            updates: vec![0; num_tasks],
        };
        s.validate()?;
        Ok(s)
    }

    pub fn validate(&self) -> Result<()> {
        let k = self.num_tasks;
        ensure(
            (1..=256).contains(&k)
                && self.beta.is_finite()
                && self.beta > 0.
                && self.beta <= 1.
                && self.sigma_min.is_finite()
                && self.sigma_min > 0.
                && self.sigma_max.is_finite()
                && self.sigma_max >= self.sigma_min
                && self.mean.len() == k
                && self.second.len() == k
                && self.sigma.len() == k
                && self.updates.len() == k
                && self.mean.iter().all(|x| x.is_finite())
                && self.second.iter().all(|x| x.is_finite())
                && self
                    .sigma
                    .iter()
                    .all(|x| x.is_finite() && *x >= self.sigma_min * 0.99),
            "invalid PopArt state",
        )
    }

    #[inline]
    pub fn task_index(&self, task: usize) -> usize {
        if self.num_tasks == 1 {
            0
        } else {
            task.min(self.num_tasks - 1)
        }
    }

    #[inline]
    pub fn normalize(&self, task: usize, y: f64) -> f64 {
        let k = self.task_index(task);
        (y - self.mean[k]) / self.sigma[k]
    }

    #[inline]
    pub fn unnormalize(&self, task: usize, y_hat: f64) -> f64 {
        let k = self.task_index(task);
        self.sigma[k] * y_hat + self.mean[k]
    }

    /// Update statistics for `task` from unnormalized `targets` and rescale the
    /// `task`-th output column of an affine matrix laid out row-major as
    /// `[in_dim + 1, num_tasks]` (last row holds biases) so that unnormalized
    /// predictions are preserved identically.
    pub fn update_and_preserve(
        &mut self,
        task: usize,
        targets: &[f64],
        critic_mat: &mut [f32],
        in_dim: usize,
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let k = self.task_index(task);
        let cols = self.num_tasks;
        ensure(
            critic_mat.len() == (in_dim + 1) * cols,
            "PopArt critic matrix shape mismatch",
        )?;
        let n = targets.len() as f64;
        let batch_mean = targets.iter().sum::<f64>() / n;
        let batch_second = targets.iter().map(|&y| y * y).sum::<f64>() / n;
        ensure(
            batch_mean.is_finite() && batch_second.is_finite(),
            "nonfinite PopArt target batch",
        )?;
        let old_mu = self.mean[k];
        let old_sigma = self.sigma[k];
        let (new_mu, new_second) = if self.updates[k] == 0 {
            (batch_mean, batch_second)
        } else {
            (
                (1. - self.beta) * old_mu + self.beta * batch_mean,
                (1. - self.beta) * self.second[k] + self.beta * batch_second,
            )
        };
        let var = (new_second - new_mu * new_mu).max(0.);
        let new_sigma = var.sqrt().clamp(self.sigma_min, self.sigma_max);
        let ratio = old_sigma / new_sigma;
        for row in 0..in_dim {
            let idx = row * cols + k;
            critic_mat[idx] = (f64::from(critic_mat[idx]) * ratio) as f32;
        }
        let b_idx = in_dim * cols + k;
        critic_mat[b_idx] =
            ((old_sigma * f64::from(critic_mat[b_idx]) + old_mu - new_mu) / new_sigma) as f32;
        self.mean[k] = new_mu;
        self.second[k] = new_second;
        self.sigma[k] = new_sigma;
        self.updates[k] += 1;
        Ok(())
    }
}
