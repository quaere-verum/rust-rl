use crate::{Result, core::ensure, train::counters::RunCounters};
use serde::{Deserialize, Serialize};

/// Credit only the transitions collected after warmup.
pub(super) fn collection_credit(before: u64, after: u64, warmup: u64, rate: f64) -> f64 {
    after.saturating_sub(before.max(warmup)) as f64 * rate
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Counter {
    EnvironmentTransitions,
    PhysicalSteps,
    VectorSteps,
    CompletedEpisodes,
    LearnerUpdates,
}
impl Counter {
    pub fn read(self, c: &RunCounters) -> u64 {
        match self {
            Self::EnvironmentTransitions => c.env_steps,
            Self::PhysicalSteps => c.physical_steps(),
            Self::VectorSteps => c.vector_steps,
            Self::CompletedEpisodes => c.episodes,
            Self::LearnerUpdates => c.updates,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Schedule {
    Constant(f64),
    Linear {
        counter: Counter,
        start: f64,
        end: f64,
        duration: u64,
    },
}
impl Schedule {
    #[cfg(feature = "neural")]
    pub(super) fn probability(&self, counters: &RunCounters, error: &str) -> Result<f64> {
        let value = self.value(counters)?;
        ensure((0.0..=1.0).contains(&value), error)?;
        Ok(value)
    }

    pub fn value(&self, c: &RunCounters) -> Result<f64> {
        match *self {
            Self::Constant(x) => {
                ensure(x.is_finite(), "schedule value must be finite")?;
                Ok(x)
            }
            Self::Linear {
                counter,
                start,
                end,
                duration,
            } => {
                ensure(
                    start.is_finite() && end.is_finite() && duration > 0,
                    "invalid linear schedule",
                )?;
                Ok(start + (end - start) * (counter.read(c) as f64 / duration as f64).min(1.))
            }
        }
    }
}

/// Step-indexed scalar annealing schedule independent of `RunCounters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ScalarSchedule {
    Constant(f64),
    Linear {
        start: f64,
        end: f64,
        steps: u64,
    },
    Cosine {
        start: f64,
        end: f64,
        #[serde(default)]
        warmup: u64,
        steps: u64,
    },
    Step {
        initial: f64,
        factor: f64,
        every: u64,
    },
}

impl ScalarSchedule {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Constant(x) => ensure(x.is_finite(), "schedule value must be finite"),
            Self::Linear { start, end, steps } => ensure(
                start.is_finite() && end.is_finite() && steps > 0,
                "invalid linear scalar schedule",
            ),
            Self::Cosine {
                start,
                end,
                warmup,
                steps,
            } => ensure(
                start.is_finite() && end.is_finite() && steps > 0 && warmup < steps,
                "invalid cosine scalar schedule",
            ),
            Self::Step {
                initial,
                factor,
                every,
            } => ensure(
                initial.is_finite() && factor.is_finite() && factor > 0. && every > 0,
                "invalid step scalar schedule",
            ),
        }
    }

    pub fn value_at(&self, step: u64) -> Result<f64> {
        self.validate()?;
        Ok(match *self {
            Self::Constant(x) => x,
            Self::Linear { start, end, steps } => {
                let t = (step as f64 / steps as f64).min(1.);
                start + (end - start) * t
            }
            Self::Cosine {
                start,
                end,
                warmup,
                steps,
            } => {
                if warmup > 0 && step < warmup {
                    start * ((step + 1) as f64 / warmup as f64)
                } else {
                    let decay = (steps - warmup) as f64;
                    let t = (step.saturating_sub(warmup) as f64 / decay).min(1.);
                    let cos = 0.5 * (1. + (std::f64::consts::PI * t).cos());
                    end + (start - end) * cos
                }
            }
            Self::Step {
                initial,
                factor,
                every,
            } => {
                let k = (step / every).min(i32::MAX as u64) as i32;
                initial * factor.powi(k)
            }
        })
    }
}
