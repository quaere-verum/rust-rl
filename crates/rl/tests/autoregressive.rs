#![cfg(feature = "neural")]
#[path = "../examples/autoregressive.rs"]
mod toy;
use rl::{
    Result,
    autoregressive::*,
    core::{checkpoint::Checkpoint, reward::Reward},
};
use toy::{GOOD, Pick, enumerate};

fn model(encoder: Encoder) -> Model {
    Model::new(
        Pick::default().schema(),
        Network {
            encoder,
            width: 5,
            head: 6,
            attention: 4,
            ..Default::default()
        },
        42,
    )
    .unwrap()
}
fn traces(m: &Model, p: Pick) -> Result<Vec<Trace>> {
    enumerate(&p, vec![])?
        .iter()
        .map(|path| m.force(&p.observe(), &p, path))
        .collect()
}
fn entropy(p: &[f64]) -> f64 {
    -p.iter().map(|&x| x * x.ln()).sum::<f64>()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} vs {y} within {tol}")
}

#[test]
fn enumerable_mass_entropy_and_rejections() -> Result<()> {
    let p = Pick::default();
    let m = model(Encoder::Pooled);
    let paths = traces(&m, p)?;
    assert_eq!(paths.len(), 3);
    let mass: Vec<_> = paths.iter().map(|t| t.log_prob.exp()).collect();
    close(mass.iter().sum(), 1., 1e-10);
    let mut conditional = 0.;
    for (path, probability) in paths.iter().zip(&mass) {
        path.validate(&p)?;
        close(path.value, paths[0].value, 1e-7);
        let h = path
            .choices
            .iter()
            .map(|c| entropy(&c.probabilities))
            .sum::<f64>();
        conditional += probability * h;
        let expected = path
            .choices
            .iter()
            .map(|c| c.probabilities[c.chosen])
            .product();
        close(*probability, expected, 1e-10);
        let mut lane = p;
        let _ = path.execute(&mut lane)?;
        assert!(path.execute(&mut lane).is_err());
        assert!(matches!(lane.next(&[])?, Support::Terminal));
        assert_eq!(m.evaluate(path)?.tokens(), path.tokens());
    }
    close(conditional, entropy(&mass), 1e-10);
    let mut lane = p;
    let mut bad = paths[2].tokens();
    bad[2].value = Value::Entity(100);
    assert!(m.force(&lane.observe(), &lane, &bad).is_err());
    for action in [&bad[..], &bad[..1], &bad[..2], &[][..]] {
        assert!(lane.dispatch(0, action).is_err());
        assert!(!lane.done)
    }
    let mut malformed = paths[2].clone();
    malformed.choices[1].chosen = 2;
    assert!(malformed.execute(&mut lane).is_err());
    assert!(m.evaluate(&malformed).is_err());
    let mut counts = [0usize; 3];
    for draw in 0..64 {
        let mut rngs = (0..32).map(|i| draw * 32 + i).collect::<Vec<_>>();
        let samples = m.sample_batch(&vec![p.observe(); 32], &[p; 32], &mut rngs, false)?;
        for sampled in samples {
            let i = paths
                .iter()
                .position(|t| sampled.tokens() == t.tokens())
                .unwrap();
            counts[i] += 1;
            close(sampled.log_prob, paths[i].log_prob, 1e-5);
        }
    }
    for (count, probability) in counts.iter().zip(&mass) {
        close(*count as f64 / 2048., *probability, 0.04)
    }
    Ok(())
}

#[test]
fn mixed_lane_gradients_and_references_survive_remapping() -> Result<()> {
    for encoder in [
        Encoder::Pooled,
        Encoder::Attention,
        Encoder::Relational,
        Encoder::Latent,
    ] {
        let m = model(encoder);
        let p = Pick::default();
        let q = Pick { extra: true, ..p };
        let rev = Pick { reverse: true, ..p };
        let a = traces(&m, p)?;
        let b = traces(&m, q)?;
        let mixed = vec![a[0].clone(), b[1].clone(), a[2].clone()];
        let batch = m.evaluate_batch(&mixed)?;
        let (_, gradient) = m.nll_gradient(&mixed)?;
        let mut expected = vec![0.; gradient.len()];
        for (x, y) in mixed.iter().zip(batch) {
            close(x.log_prob, y.log_prob, 2e-5);
            close(x.value, y.value, 2e-5);
            let (_, g) = m.nll_gradient(std::slice::from_ref(x))?;
            for (k, v) in g.iter().enumerate() {
                expected[k] += v / 3.;
            }
        }
        for (&x, &y) in gradient.iter().zip(&expected) {
            close(x, y, 5e-5)
        }
        let mut streams = [41, 42, 43];
        let out = m.sample_batch(
            &[p.observe(), q.observe(), rev.observe()],
            &[p, q, rev],
            &mut streams,
            false,
        )?;
        for (i, lane) in [p, q, p].iter().enumerate() {
            let mut stream = 41 + i as u64;
            let trace = m.sample(&lane.observe(), lane, &mut stream, false)?;
            assert_eq!(stream, streams[i]);
            assert_eq!(out[i].tokens(), trace.tokens());
            close(out[i].log_prob, trace.log_prob, 1e-5);
        }
        let mut lanes = [p, q, rev];
        let steps = collect(&m, &mut lanes, &mut streams, false)?;
        assert_eq!(steps.len(), 3);
        assert!(lanes.iter().all(|l| l.done));
        let old = streams;
        assert!(collect(&m, &mut lanes, &mut streams, false).is_err());
        assert_eq!(old, streams);
    }
    Ok(())
}

fn perturb(m: &Model, direction: &[f64], eps: f64) -> Result<Model> {
    let mut record = serde_json::to_value(m)?;
    let parameters = record["params"].as_array_mut().unwrap();
    for (x, d) in parameters.iter_mut().zip(direction) {
        *x = serde_json::json!((x.as_f64().unwrap() + eps * d) as f32)
    }
    Ok(serde_json::from_value(record)?)
}
fn step(trace: &Trace, r: Reward, next: Option<f64>) -> Transition {
    Transition {
        trace: trace.clone(),
        reward: r,
        training: None,
        terminated: next.is_none(),
        truncated: false,
        next_value: next.unwrap_or(0.),
    }
}
#[test]
fn discounted_last_tick_lambda_and_bootstrap_across_resets() -> Result<()> {
    let mut t = traces(&model(Encoder::Attention), Pick::default())?.remove(0);
    t.value = 1.;
    let mut episode = vec![
        step(&t, Reward::from_primitives(vec![0., 2.])?, Some(1.)),
        step(&t, Reward::One(4.), Some(2.)),
        step(&t, Reward::One(8.), None),
    ];
    episode[1].truncated = true;
    let y = targets(&episode, 0.5, 0.75)?;
    close(y[2].advantage, 7., 1e-12);
    close(y[1].advantage, 4., 1e-12);
    close(y[0].reward, 1., 1e-12);
    close(y[0].delta, 0.25, 1e-12);
    close(y[0].advantage, 0.25 + 0.25 * 0.75 * 0.75 * 4., 1e-12);
    let half = physical_lambda(Some(30.), 2.)?;
    close(half.powi(60), 0.5, 1e-12);
    assert_eq!(physical_lambda(None, 2.)?, 1.);
    assert!(physical_lambda(Some(-3.), 2.).is_err());
    episode[1].truncated = false;
    episode[1].next_value = 1.;
    for s in &mut episode {
        s.reward = Reward::One(0.5)
    }
    let physical = targets(&episode, 0.75, 0.5)?;
    let regular = rl::data::gae::gae(
        &[0.5; 3],
        &[1.; 3],
        &[1., 1., 0.],
        &[false, false, true],
        &[false; 3],
        0.75,
        0.5,
    )?;
    for (a, b) in physical.iter().zip(&regular.0) {
        close(a.advantage, *b as f64, 1e-7)
    }
    Ok(())
}

/// Exact two-state tree. Pass and bad terminate; good enters a second
/// three-way game. Score 1 iff both actions chose the good target.
fn exact(m: &Model) -> Result<f64> {
    let a = traces(m, Pick::default())?;
    let b = traces(
        m,
        Pick {
            extra: true,
            ..Default::default()
        },
    )?;
    Ok((a[2].log_prob + b[2].log_prob).exp())
}
#[test]
fn expected_variable_length_gradient_has_episode_units() -> Result<()> {
    for family in [
        Encoder::Pooled,
        Encoder::Attention,
        Encoder::Relational,
        Encoder::Latent,
    ] {
        let m = model(family);
        let opts = Optim {
            normalize: false,
            clip: None,
            entropy: 0.,
            critic: 0.,
            ..Default::default()
        };
        let a = traces(&m, Pick::default())?;
        let b = traces(
            &m,
            Pick {
                extra: true,
                ..Default::default()
            },
        )?;
        let mut episodes = vec![];
        for first in &a {
            if first.tokens().last().unwrap().value == GOOD {
                for second in &b {
                    let win = second.tokens().last().unwrap().value == GOOD;
                    episodes.push(vec![
                        step(first, Reward::One(0.), Some(second.value)),
                        step(second, Reward::One(if win { 1. } else { 0. }), None),
                    ]);
                }
            } else {
                episodes.push(vec![step(first, Reward::One(0.), None)])
            }
        }
        let mut grad = vec![0.; m.parameters().len()];
        let mut wrong = grad.clone();
        for episode in &episodes {
            let mass = episode.iter().map(|s| s.trace.log_prob).sum::<f64>().exp();
            let (stats, g) = m.ppo_gradient(std::slice::from_ref(episode), 1., 1., opts)?;
            close(stats.ratio_max, 1., 1e-5);
            for (i, d) in g.iter().enumerate() {
                grad[i] -= mass * d;
                wrong[i] -= mass * d / episode.len() as f64;
            }
        }
        let norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            norm > 0.005,
            "{family:?}: norm={norm:.6e}, exact={:.6e}, a2={:.4}, b2={:.4}",
            exact(&m)?,
            a[2].log_prob.exp(),
            b[2].log_prob.exp()
        );
        let direction = grad.iter().map(|x| x / norm).collect::<Vec<_>>();
        let layer_normed = matches!(family, Encoder::Relational | Encoder::Latent);
        let eps = if layer_normed { 0.001 } else { 0.005 };
        let finite = (exact(&perturb(&m, &direction, eps)?)?
            - exact(&perturb(&m, &direction, -eps)?)?)
            / (2. * eps);
        close(norm, finite, if layer_normed { 5e-4 } else { 2e-4 });
        let biased = wrong
            .iter()
            .zip(&direction)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        assert!((biased - finite).abs() > 1e-3);
    }
    Ok(())
}
#[test]
fn single_joint_clip_supervision_and_checkpoint() -> Result<()> {
    let mut m = model(Encoder::Pooled);
    let good = traces(&m, Pick::default())?.remove(2);
    let mut behavior = good.clone();
    // Both stochastic conditional ratios are 1.15. Only their product clips.
    for c in &mut behavior.choices {
        if c.candidates.len() == 1 {
            continue;
        }
        c.probabilities[c.chosen] /= 1.15;
        c.probabilities[1 - c.chosen] = 1. - c.probabilities[c.chosen];
    }
    behavior.log_prob -= 2. * 1.15f64.ln();
    let mut s = step(&behavior, Reward::One(1.), None);
    s.training = Some(behavior.value + 1.);
    let opts = Optim {
        critic: 0.,
        ..Default::default()
    };
    let (stats, _) = m.ppo_gradient(&[vec![s.clone()]], 1., 1., opts)?;
    close(stats.ratio_max, 1.15 * 1.15, 1e-6);
    close(stats.clipped, 1., 1e-8);
    close(stats.loss, -1.2, 1e-6);
    close(stats.grad_norm, 0., 1e-7);
    s.training = Some(behavior.value - 1.);
    assert!(m.ppo_gradient(&[vec![s]], 1., 1., opts)?.0.actor_grad > 0.01);
    let data = [good.clone()];
    for _ in 0..48 {
        m.bc(&data, Optim { lr: 0.03, ..opts })?;
    }
    println!(
        "Target before {} after {}",
        good.log_prob.exp(),
        m.evaluate(&good)?.log_prob.exp()
    );
    assert!(m.evaluate(&good)?.log_prob > -0.1);
    let mut clone = model(Encoder::Pooled);
    let saved = m.checkpoint()?;
    clone.restore(&saved)?;
    assert!(model(Encoder::Attention).restore(&saved).is_err());
    m.bc(&data, opts)?;
    clone.bc(&data, opts)?;
    assert_eq!(m.parameters(), clone.parameters());
    Ok(())
}

#[test]
fn solves_the_nonfirst_target() -> Result<()> {
    let (before, after) = toy::train()?;
    println!("Expected reward {before:.5} -> {after:.5}");
    assert!(after > before + 0.35 && after > 0.85);
    Ok(())
}

#[test]
fn entropy_regularization_is_conditional_and_excludes_singletons() -> Result<()> {
    let model = model(Encoder::Pooled);
    let paths = traces(&model, Pick::default())?;
    let opt = Optim {
        entropy: 0.1,
        ..Default::default()
    };
    let mut updated = model.clone();
    let stats = updated.bc(&paths, opt)?;
    let expected = paths
        .iter()
        .map(|t| {
            let h = t
                .choices
                .iter()
                .map(|c| entropy(&c.probabilities))
                .sum::<f64>();
            -t.log_prob - h * opt.entropy
        })
        .sum::<f64>()
        / paths.len() as f64;
    close(stats.loss, expected, 1e-5);
    assert_eq!(
        stats
            .heads
            .iter()
            .map(|h| (h.head, h.n))
            .collect::<Vec<_>>(),
        vec![(0, 3), (2, 2)]
    );
    // At a uniform root the short and long branches each get half the
    // mass. Exact *joint* entropy is maximized at 2/3 for the long branch.
    let h_half = entropy(&[0.5, 0.25, 0.25]);
    let h_uniform = entropy(&[1. / 3.; 3]);
    assert!(h_uniform > h_half);
    // Paying per-decision entropy over the same physical time would
    // prefer four one-tick interventions to one four-tick intervention.
    assert!(4. * h_half > h_uniform);
    Ok(())
}

#[test]
fn remapped_dispatch_and_schema_bound() -> Result<()> {
    let m = model(Encoder::Pooled);
    let p = Pick::default();
    let path = traces(&m, p)?.remove(2);
    let mut reverse = Pick { reverse: true, ..p };
    path.execute(&mut reverse)?;
    let mut stale = path.clone();
    stale.revision += 1;
    assert!(stale.execute(&mut Pick::default()).is_err());
    struct Loop;
    impl Provider for Loop {
        fn revision(&self) -> u64 {
            0
        }
        fn schema(&self) -> Schema {
            Pick::default().schema()
        }
        fn next(&self, _: &[Token]) -> Result<Support> {
            Pick::default().next(&[])
        }
    }
    let mut rng = 7;
    assert!(m.sample(&p.observe(), &Loop, &mut rng, false).is_err());
    assert_eq!(rng, 7);
    Ok(())
}

/// The categorical choice is a duration. At the next poll a *fixed*
/// stochastic controller changes the option with probability 0.6 when
/// allowed. Only the duration policy is differentiated.
struct Interval {
    prior: [f64; 3],
}
impl Default for Interval {
    fn default() -> Self {
        Self {
            prior: [0.2, 0.3, 0.5],
        }
    }
}
impl Provider for Interval {
    fn schema(&self) -> Schema {
        Schema {
            namespace: "options".into(),
            heads: 1,
            max_len: 1,
            candidate: 3,
            ..Pick::default().schema()
        }
    }
    fn revision(&self) -> u64 {
        0
    }
    fn next(&self, prefix: &[Token]) -> Result<Support> {
        match prefix {
            [] => Ok(Support::More(
                (0..3)
                    .map(|i| {
                        let mut features = vec![0.; 3];
                        features[i] = 1.;
                        Candidate {
                            token: Token {
                                head: 0,
                                value: Value::Quantity(i as u32),
                            },
                            features,
                            bias: self.prior[i].ln(),
                        }
                    })
                    .collect(),
            )),
            [
                Token {
                    head: 0,
                    value: Value::Quantity(0..=2),
                },
            ] => Ok(Support::Complete),
            _ => Err(rl::Error::Action("invalid option".into())),
        }
    }
}
fn intervals(m: &Model, p: &Interval, change_pays: bool) -> Result<Vec<Trace>> {
    let mut state = Pick::default().observe();
    state.global[0] = if change_pays { 1. } else { -1. };
    enumerate(p, vec![])?
        .iter()
        .map(|path| m.force(&state, p, path))
        .collect()
}
fn expected_payoff(m: &Model, change_pays: bool, poll: usize) -> Result<f64> {
    let p = intervals(m, &Interval::default(), change_pays)?;
    let switch: f64 = p
        .iter()
        .take(poll + 1)
        .map(|t| t.log_prob.exp() * 0.6)
        .sum();
    Ok(if change_pays { switch } else { 1. - switch })
}
#[test]
fn duration_gradient_matches_exact_mixture_and_vanishes_after_expiry() -> Result<()> {
    let p = Interval::default();
    let m = Model::new(p.schema(), Network::default(), 23)?.with_prior_heads(&[0], 3.)?;
    let opts = Optim {
        critic: 0.,
        clip: None,
        entropy: 0.,
        normalize: false,
        ..Default::default()
    };
    let mut held_direction = vec![];
    for poll in [1, 2] {
        for change_pays in [true, false] {
            let mut grad = vec![0.; m.parameters().len()];
            let mut total = 0.;
            for (x, t) in intervals(&m, &p, change_pays)?.iter().enumerate() {
                close(t.log_prob.exp(), p.prior[x], 1e-10);
                let switching = if x <= poll { 0.6 } else { 0. };
                for (switch, prob) in [(true, switching), (false, 1. - switching)] {
                    if prob == 0. {
                        continue;
                    }
                    // Future controller decisions are exogenous, with no
                    // likelihood term. Payoff arrives one tick after the poll.
                    let reward = f32::from(switch == change_pays);
                    let mut r = vec![0.; poll];
                    r.push(reward);
                    let episode = vec![step(t, Reward::from_primitives(r)?, None)];
                    let (stats, g) = m.ppo_gradient(&[episode], 1., 1., opts)?;
                    close(stats.ratio_max, 1., 1e-7);
                    let mass = t.log_prob.exp() * prob;
                    total += mass * reward as f64;
                    for (dst, d) in grad.iter_mut().zip(g) {
                        *dst -= mass * d
                    }
                }
            }
            close(total, expected_payoff(&m, change_pays, poll)?, 1e-10);
            let norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
            if poll == 2 {
                // Time has passed every expiry. The return is independent of x.
                assert!(norm < 1e-6);
            } else {
                assert!(norm > 0.1);
                if change_pays {
                    held_direction = grad.iter().map(|v| v / norm).collect();
                }
            }
            let eps = 0.001;
            let numeric =
                (expected_payoff(&perturb(&m, &held_direction, eps)?, change_pays, poll)?
                    - expected_payoff(&perturb(&m, &held_direction, -eps)?, change_pays, poll)?)
                    / (2. * eps);
            let directional = grad.iter().zip(&held_direction).map(|(x, y)| x * y).sum();
            close(directional, numeric, 1e-4);
            if poll == 2 {
                close(numeric, 0., 1e-9)
            } else {
                assert_eq!(numeric > 0., change_pays)
            }
        }
    }
    Ok(())
}

#[test]
fn exact_initial_prior_head_can_overcome_a_rare_choice_bias() -> Result<()> {
    let p = Interval {
        prior: [0.9998, 0.0001, 0.0001],
    };
    let base = Model::new(p.schema(), Network::default(), 35)?;
    let mut m = base.clone().with_prior_heads(&[0], 3.)?;
    assert_eq!(
        base.parameters(),
        &m.parameters()[..base.parameters().len()]
    );
    assert_eq!(base.counts().shared, m.counts().shared);
    assert_eq!(base.counts().critic, m.counts().critic);
    assert_eq!(m.prior_heads(), (&[0][..], 3.));
    assert!(base.clone().with_prior_heads(&[0, 0], 3.).is_err());
    assert!(base.clone().with_prior_heads(&[1], 3.).is_err());
    assert!(base.clone().with_prior_heads(&[0], 0.).is_err());
    let t = intervals(&m, &p, true)?.remove(2);
    close(t.log_prob.exp(), 0.0001, 1e-12);
    let opt = Optim {
        lr: 0.03,
        ..Default::default()
    };
    let example = vec![t];
    let (stats, g) = m.nll_gradient(&example)?;
    let head = &stats.heads[0];
    assert!(head.prior_grad > 0. && head.score_grad > 0.);
    close(head.selected_prob, 0.0001, 1e-12);
    // Initial gradients reach both the conditional option residual and
    // the unbounded feature offset, even with zero initial scores.
    assert!(
        g[base.parameters().len()..][..12]
            .iter()
            .any(|d| d.abs() > 1e-5)
    );
    assert!(g[g.len() - 1].abs() > 1.);
    // Test context dependence after the first step, before a supervised
    // single-label task drives both softmaxes to saturation.
    m.bc(&example, opt)?;
    let other = intervals(&m, &p, false)?.remove(2);
    assert!((m.evaluate(&example[0])?.log_prob - other.log_prob).abs() > 1e-8);
    for _ in 1..96 {
        m.bc(&example, opt)?;
    }
    let fitted = m.evaluate(&example[0])?;
    assert!(fitted.log_prob.exp() > 0.9);
    let mut restored = base.clone().with_prior_heads(&[0], 3.)?;
    let saved = m.checkpoint()?;
    restored.restore(&saved)?;
    assert!(base.clone().restore(&saved).is_err());
    assert!(base.with_prior_heads(&[0], 2.)?.restore(&saved).is_err());
    restored.bc(&example, opt)?;
    m.bc(&example, opt)?;
    assert_eq!(restored.parameters(), m.parameters());
    Ok(())
}

#[test]
fn statistics_distinguish_shared_actor_and_critic_gradients() -> Result<()> {
    let m = model(Encoder::Pooled).with_prior_heads(&[2, 0], 2.)?;
    let p = Pick::default();
    let mut examples = traces(&m, p)?;
    examples.extend(traces(&m, Pick { extra: true, ..p })?);
    let batch = m.evaluate_batch(&examples)?;
    for (x, y) in examples.iter().zip(&batch) {
        close(x.log_prob, y.log_prob, 1e-6);
        close(x.value, y.value, 1e-6);
    }
    let episodes = examples
        .iter()
        .enumerate()
        .map(|(j, t)| vec![step(t, Reward::One((j % 3) as f32), None)])
        .collect::<Vec<_>>();
    let opts = Optim {
        normalize: true,
        ..Default::default()
    };
    let (s, g) = m.ppo_gradient(&episodes, 1., 1., opts)?;
    let (_, actor) = m.ppo_gradient(&episodes, 1., 1., Optim { critic: 0., ..opts })?;
    let norm = |a: &[f64]| a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let shared = m.counts().shared;
    close(s.shared_actor_grad, norm(&actor[..shared]), 1e-6);
    let critic: Vec<_> = g.iter().zip(&actor).map(|(x, y)| x - y).collect();
    close(s.shared_critic_grad, norm(&critic[..shared]), 1e-6);
    close(s.shared_grad, norm(&g[..shared]), 1e-6);
    close(
        s.grad_norm.powi(2),
        s.actor_grad.powi(2) + s.critic_grad.powi(2) + s.shared_grad.powi(2),
        1e-6,
    );
    assert!(s.shared_critic_grad > 0. && s.actor_grad > 0. && s.critic_grad > 0.);
    assert!(s.advantage_std > 0.);
    close(
        s.advantage_mean,
        1. - examples.iter().map(|x| x.value).sum::<f64>() / 6.,
        1e-7,
    );
    close(
        s.explained_variance.unwrap(),
        1. - s.advantage_std.powi(2) * 1.5,
        1e-6,
    );
    Ok(())
}

#[test]
fn clipping_outside_differs_from_suppressed() {
    for (ratio, adv, loss, slope) in [
        (1.4, 1., -1.2, 0.),
        (1.4, -1., 1.4, 1.4),
        (0.5, -1., 0.8, 0.),
        (0.5, 1., -0.5, -0.5),
    ] {
        let (actual, g, outside) = clip_terms(ratio, adv, Some(0.2));
        close(actual, loss, 1e-14);
        close(g, slope, 1e-14);
        assert!(outside);
    }
}
#[test]
fn frozen_episode_minibatches_and_restored_adam() -> Result<()> {
    let mut m = model(Encoder::Pooled).with_prior_heads(&[0], 3.)?;
    let paths = traces(&m, Pick::default())?;
    let batch = vec![
        vec![
            step(&paths[1], Reward::One(1.), Some(paths[2].value)),
            step(&paths[2], Reward::One(0.), None),
        ],
        vec![step(&paths[0], Reward::One(0.25), None)],
    ];
    let opt = Optim {
        normalize: true,
        ..Default::default()
    };
    let rollout = Frozen::new(&batch, 1., 0.9, true)?;
    let frozen = m.frozen_gradient(&rollout, &[0, 1], opt)?;
    let first = m.frozen_gradient(&rollout, &[0], opt)?;
    let second = m.frozen_gradient(&rollout, &[1], opt)?;
    assert_eq!(first.stats.suppressed, 0.);
    assert!(m.frozen_gradient(&rollout, &[2], opt).is_err());
    let stop = Groups {
        stop_critic: true,
        ..Default::default()
    };
    let detached = frozen.combined(stop);
    let mut actor_reference = vec![0.; m.parameters().len()];
    for (lane, t) in batch.iter().zip(&rollout.targets) {
        for (x, y) in lane.iter().zip(t) {
            let v = m.score_gradient(std::slice::from_ref(&x.trace), &[-y.advantage / 2.])?;
            for (dst, s) in actor_reference.iter_mut().zip(v) {
                *dst += s;
            }
        }
    }
    for i in 0..m.parameters().len() {
        close(
            (first.total[i] + second.total[i]) * 0.5,
            frozen.total[i],
            1e-6,
        );
        close(frozen.total[i], frozen.critic[i] + frozen.actor[i], 1e-12);
        close(frozen.actor[i], actor_reference[i], 1e-6);
        if i < m.counts().shared {
            close(detached[i], frozen.actor[i], 1e-12)
        }
    }
    let base = m.clone();
    let info = m.apply_gradient(&frozen.total, opt, Groups::default())?;
    assert!(info.before >= info.after && info.displacement > 0.);
    let mut legacy = base.clone();
    legacy.ppo(&batch, 1., 0.9, opt)?;
    assert_eq!(m.parameters(), legacy.parameters());
    assert_eq!(m.moments(), legacy.moments());
    let mut fast = base.clone();
    let fast_stats = fast.frozen_update(&rollout, &[0, 1], opt, Groups::default())?;
    assert_eq!(fast.parameters(), legacy.parameters());
    assert_eq!(fast.moments(), legacy.moments());
    close(fast_stats.loss, frozen.stats.loss, 1e-12);
    close(fast_stats.grad_norm, frozen.stats.grad_norm, 1e-12);
    let mut resumed = base.clone();
    resumed.restore(&m.checkpoint()?)?;
    let zero = vec![0.; m.parameters().len()];
    for x in [&mut m, &mut resumed] {
        let step = x.apply_gradient(&zero, opt, Groups::default())?;
        assert_eq!(step.before, 0.);
        assert!(step.displacement > 0.);
    }
    assert_eq!(m.parameters(), resumed.parameters());
    assert_eq!(m.moments(), resumed.moments());
    let unchanged = m.clone();
    assert!(
        m.apply_gradient(&[f64::NAN], opt, Groups::default())
            .is_err()
    );
    assert_eq!(m.parameters(), unchanged.parameters());
    assert_eq!(m.moments(), unchanged.moments());
    Ok(())
}
#[test]
fn direct_and_context_gradients_reach_upstream_after_first_step() -> Result<()> {
    let old = model(Encoder::Pooled).with_prior_heads(&[0], 2.)?;
    let mut m = old
        .clone()
        .with_direct_heads(&[0], 2.)?
        .with_context_heads(&[2], 1.)?;
    let t = traces(&m, Pick::default())?.remove(2);
    assert_eq!(m.evaluate(&t)?.log_prob, old.evaluate(&t)?.log_prob);
    assert_eq!(m.logits(&t)?[0], vec![0., 0.]);
    let g = m.head_gradient(&t, 0)?;
    assert!(g[..m.counts().shared].iter().all(|v| *v == 0.));
    m.apply_gradient(&g, Optim::default(), Groups::default())?;
    let after = m.head_gradient(&t, 0)?;
    assert!(after[..m.counts().shared].iter().any(|v| v.abs() > 1e-6));
    let g = m.score_gradient(std::slice::from_ref(&t), &[1.])?;
    let conditional = (0..t.choices.len())
        .map(|d| m.head_gradient(&t, d))
        .collect::<Result<Vec<_>>>()?;
    for (i, &v) in g.iter().enumerate() {
        close(conditional.iter().map(|x| x[i]).sum(), v, 1e-5)
    }
    let expected = g.iter().map(|x| x * x).sum::<f64>();
    for eps in [0.002, 0.0005] {
        let j = |h| -> Result<f64> { Ok(perturb(&m, &g, h)?.evaluate(&t)?.log_prob) };
        close((j(eps)? - j(-eps)?) / (2. * eps), expected, 2e-3);
    }
    assert!(m.head_gradient(&t, 1)?.iter().all(|v| *v == 0.));
    let flat = m
        .blocks()
        .into_iter()
        .flat_map(|(_, range)| range)
        .collect::<Vec<_>>();
    assert_eq!(flat, (0..g.len()).collect::<Vec<_>>());
    Ok(())
}
#[test]
fn independent_critic_preserves_actor_and_respects_block_limits() -> Result<()> {
    let old = model(Encoder::Pooled);
    let mut independent = old.clone().with_separate_critic()?;
    let c = independent.counts();
    assert_eq!(c.shared, 0);
    assert_eq!(c.total, old.counts().total + old.counts().shared);
    let t = traces(&old, Pick::default())?.remove(2);
    assert_eq!(independent.evaluate(&t)?, t);
    let b = vec![vec![step(&t, Reward::One(2.), None)]];
    let f = Frozen::new(&b, 1., 1., false)?;
    let opt = Optim::default();
    let g = independent.frozen_gradient(&f, &[0], opt)?;
    assert!(g.actor[..c.critic].iter().all(|x| *x == 0.));
    assert!(g.critic[c.critic..].iter().all(|x| *x == 0.));
    let groups = Groups {
        critic_lr: Some(0.0005),
        critic_max_grad: Some(0.01),
        stop_critic: false,
    };
    let info = independent.apply_gradient(&g.critic, opt, groups)?;
    close(info.after, 0.01, 1e-8);
    let y = independent.evaluate(&t)?;
    assert_eq!(t.choices, y.choices);
    assert_ne!(t.value, y.value);
    Ok(())
}

#[test]
fn relational_encoder_film_transformer_separate_critic_and_checkpoints() -> Result<()> {
    let p = Pick::default();
    let q = Pick { extra: true, ..p };
    let rev = Pick { reverse: true, ..p };
    for encoder in [Encoder::Relational, Encoder::Latent] {
        for depth in [0usize, 2] {
            let net = Network {
                encoder,
                width: 8,
                depth,
                attention: 8,
                attn_heads: 4,
                head: 8,
                ..Default::default()
            };
            let base = Model::new(p.schema(), net, 77)?.with_prior_heads(&[0], 3.)?;
            // Entity order invariance and padded-lane batch invariance.
            let t_p = traces(&base, p)?;
            let t_rev = traces(&base, rev)?;
            assert_eq!(t_p.len(), t_rev.len());
            for a in &t_p {
                let b = t_rev
                    .iter()
                    .find(|x| x.tokens() == a.tokens())
                    .expect("matching reversed path");
                close(a.log_prob, b.log_prob, 1e-6);
                close(a.value, b.value, 1e-6);
            }
            let t_q = traces(&base, q)?;
            let batch = base.evaluate_batch(&[t_p[2].clone(), t_q[2].clone()])?;
            close(batch[0].log_prob, t_p[2].log_prob, 2e-5);
            close(batch[0].value, t_p[2].value, 2e-5);
            close(batch[1].log_prob, t_q[2].log_prob, 2e-5);
            close(batch[1].value, t_q[2].value, 2e-5);

            // Separate critic preserves initial outputs and cleanly partitions gradients/blocks.
            let mut split = base.clone().with_separate_critic()?;
            let c = split.counts();
            assert_eq!(c.shared, 0);
            assert_eq!(c.total, base.counts().total + base.counts().shared);
            let flat = split
                .blocks()
                .into_iter()
                .flat_map(|(_, r)| r)
                .collect::<Vec<_>>();
            assert_eq!(flat, (0..c.total).collect::<Vec<_>>());
            // Batch replay and the separate critic both use Burn. Check exact parity
            // there, then compare with force(), which may use the fused CPU kernel.
            let shared = base.evaluate_batch(std::slice::from_ref(&t_p[2]))?;
            assert_eq!(split.evaluate(&t_p[2])?, shared[0]);
            assert_eq!(shared[0].tokens(), t_p[2].tokens());
            close(shared[0].log_prob, t_p[2].log_prob, 1e-6);
            close(shared[0].value, t_p[2].value, 1e-6);
            for (a, b) in shared[0].choices.iter().zip(&t_p[2].choices) {
                assert_eq!(a.candidates, b.candidates);
                assert_eq!(a.probabilities.len(), b.probabilities.len());
                for (&x, &y) in a.probabilities.iter().zip(&b.probabilities) {
                    close(x, y, 1e-6);
                }
            }

            let eps = vec![
                vec![step(&t_p[2], Reward::One(1.), None)],
                vec![step(&t_q[1], Reward::One(0.), None)],
            ];
            let frozen = Frozen::new(&eps, 1., 1., true)?;
            let opt = Optim {
                normalize: true,
                ..Default::default()
            };
            let g = split.frozen_gradient(&frozen, &[0, 1], opt)?;
            assert!(g.actor[..c.critic].iter().all(|x| *x == 0.));
            assert!(g.critic[c.critic..].iter().all(|x| *x == 0.));

            let mut fast = split.clone();
            fast.frozen_update(&frozen, &[0, 1], opt, Groups::default())?;
            split.apply_gradient(&g.total, opt, Groups::default())?;
            assert_eq!(fast.parameters(), split.parameters());
            assert_eq!(fast.moments(), split.moments());

            // Checkpoint round-trip.
            let mut restored = base.clone().with_separate_critic()?;
            restored.restore(&split.checkpoint()?)?;
            assert_eq!(restored.parameters(), split.parameters());
            assert_eq!(restored.moments(), split.moments());
        }
    }
    // Reject non-divisible attention / attn_heads.
    assert!(
        Model::new(
            p.schema(),
            Network {
                encoder: Encoder::Relational,
                width: 8,
                attention: 6,
                attn_heads: 4,
                head: 8,
                ..Default::default()
            },
            1,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn force_batch_temperature_and_optim_schedule() -> Result<()> {
    use rl::train::schedule::ScalarSchedule;
    let p = Pick::default();
    let q = Pick { extra: true, ..p };
    let rev = Pick { reverse: true, ..p };
    let m = model(Encoder::Relational);
    let states = [p.observe(), q.observe(), rev.observe()];
    let providers = [p, q, rev];
    let mut rngs = [11, 22, 33];
    let sampled = m.sample_batch(&states, &providers, &mut rngs, false)?;
    let paths: Vec<Vec<Token>> = sampled.iter().map(Trace::tokens).collect();
    let forced = m.force_batch(&states, &providers, &paths)?;
    assert_eq!(sampled, forced);

    let mut rngs_t1 = [11, 22, 33];
    let t1 = m.sample_batch_with_temperature(&states, &providers, &mut rngs_t1, 1.0)?;
    assert_eq!(sampled, t1);
    assert_eq!(rngs, rngs_t1);

    let mut rngs_hot = [11, 22, 33];
    let hot = m.sample_batch_with_temperature(&states, &providers, &mut rngs_hot, 4.0)?;
    for tr in &hot {
        tr.check()?;
    }
    assert!(
        m.sample_batch_with_temperature(&states, &providers, &mut rngs_hot, 0.0)
            .is_err()
    );

    let base = Optim::default();
    let sched = OptimSchedule {
        lr: Some(ScalarSchedule::Cosine {
            start: 0.002,
            end: 0.0002,
            warmup: 2,
            steps: 10,
        }),
        entropy: Some(ScalarSchedule::Linear {
            start: 0.004,
            end: 0.0,
            steps: 10,
        }),
        clip: Some(ScalarSchedule::Step {
            initial: 0.2,
            factor: 0.5,
            every: 5,
        }),
    };
    sched.validate(base)?;
    close(sched.at(base, 0)?.lr, 0.001, 1e-12);
    close(sched.at(base, 1)?.lr, 0.002, 1e-12);
    close(sched.at(base, 10)?.lr, 0.0002, 1e-12);
    close(sched.at(base, 5)?.entropy, 0.002, 1e-12);
    close(sched.at(base, 10)?.entropy, 0.0, 1e-12);
    close(sched.at(base, 5)?.clip.unwrap(), 0.1, 1e-12);
    Ok(())
}

#[derive(Clone, Copy)]
struct SpatialPick {
    reverse: bool,
    with_passive: bool,
}

impl SpatialPick {
    fn schema() -> Schema {
        Schema {
            namespace: "spatial_pick".into(),
            version: 1,
            max_len: 2,
            heads: 2,
            global: 2,
            entity: 3,
            kinds: 2,
            candidate: 1,
        }
    }
    fn observe(&self) -> State {
        let mut entities = vec![
            Entity {
                key: 10,
                kind: 0,
                features: vec![0.1, -0.2, 1.0],
            },
            Entity {
                key: 20,
                kind: 0,
                features: vec![0.8, 0.4, -0.5],
            },
        ];
        if self.with_passive {
            entities.push(Entity {
                key: 30,
                kind: 1,
                features: vec![0.15, -0.15, 0.25],
            });
            entities.push(Entity {
                key: 40,
                kind: 1,
                features: vec![-0.9, 0.7, 0.25],
            });
        }
        if self.reverse {
            entities.reverse();
        }
        State {
            global: vec![0.5, -0.25],
            entities,
        }
    }
}

impl Provider for SpatialPick {
    fn schema(&self) -> Schema {
        Self::schema()
    }
    fn revision(&self) -> u64 {
        u64::from(self.with_passive)
    }
    fn next(&self, prefix: &[Token]) -> Result<Support> {
        let mk = |head: u16, id: u64, f: f32| Candidate {
            token: Token {
                head,
                value: Value::Entity(id),
            },
            features: vec![f],
            bias: 0.,
        };
        match prefix {
            [] => Ok(Support::More(vec![mk(0, 10, 0.), mk(0, 20, 1.)])),
            [_] => {
                let mut opts = vec![mk(1, 10, 0.), mk(1, 20, 0.)];
                if self.with_passive {
                    opts.push(mk(1, 30, 1.));
                    opts.push(mk(1, 40, 1.));
                }
                Ok(Support::More(opts))
            }
            [_, _] => Ok(Support::Complete),
            _ => Err(rl::Error::Action("unexpected prefix".into())),
        }
    }
}

#[test]
fn relational_pool_spatial_passive_and_grouped_frozen() -> Result<()> {
    // Default Network JSON omits the three new optional fields for backward compatibility.
    let def_json = serde_json::to_string(&Network::default())?;
    assert!(!def_json.contains("pool_by_kind"));
    assert!(!def_json.contains("spatial_cols"));
    assert!(!def_json.contains("passive_kind_mask"));

    // Invalid spatial_cols rejected.
    for bad in [[0, 0], [0, 3], [5, 1]] {
        let net = Network {
            encoder: Encoder::Relational,
            spatial_cols: Some(bad),
            ..Default::default()
        };
        assert!(Model::new(SpatialPick::schema(), net, 1).is_err());
    }

    let a = SpatialPick {
        reverse: false,
        with_passive: true,
    };
    let a_rev = SpatialPick {
        reverse: true,
        with_passive: true,
    };
    let b = SpatialPick {
        reverse: false,
        with_passive: false,
    };
    let path_a = vec![
        Token {
            head: 0,
            value: Value::Entity(10),
        },
        Token {
            head: 1,
            value: Value::Entity(30),
        },
    ];
    let path_b = vec![
        Token {
            head: 0,
            value: Value::Entity(20),
        },
        Token {
            head: 1,
            value: Value::Entity(10),
        },
    ];
    for depth in [0usize, 1] {
        for passive_mask in [0u64, 1u64 << 1] {
            let net = Network {
                encoder: Encoder::Relational,
                width: 8,
                depth,
                attention: 8,
                attn_heads: 2,
                head: 8,
                pool_by_kind: true,
                spatial_cols: Some([0, 1]),
                passive_kind_mask: passive_mask,
                ..Default::default()
            };
            let mut m = Model::new(SpatialPick::schema(), net, 19)?;
            let ta = m.force(&a.observe(), &a, &path_a)?;
            let ta_rev = m.force(&a_rev.observe(), &a_rev, &path_a)?;
            close(ta.log_prob, ta_rev.log_prob, 1e-5);
            close(ta.value, ta_rev.value, 1e-5);

            // Mixed batch: lane with passive entities + lane without passive entities.
            let tb = m.force(&b.observe(), &b, &path_b)?;
            let forced_batch = m.force_batch(
                &[a.observe(), b.observe()],
                &[a, b],
                &[path_a.clone(), path_b.clone()],
            )?;
            let eval_batch = m.evaluate_batch(&forced_batch)?;
            for (x, y) in forced_batch.iter().zip(&eval_batch) {
                close(x.log_prob, y.log_prob, 2e-5);
                close(x.value, y.value, 2e-5);
            }
            close(forced_batch[0].log_prob, ta.log_prob, 2e-5);
            close(forced_batch[1].log_prob, tb.log_prob, 2e-5);

            // All-no-passive batch also works cleanly when passive_kind_mask != 0.
            let only_b = m.evaluate_batch(std::slice::from_ref(&tb))?;
            close(only_b[0].log_prob, tb.log_prob, 2e-5);

            // Gradient flow & checkpoint round-trip.
            let eps = vec![
                vec![Transition {
                    trace: ta.clone(),
                    reward: Reward::One(1.0),
                    training: None,
                    terminated: true,
                    truncated: false,
                    next_value: 0.,
                }],
                vec![Transition {
                    trace: tb.clone(),
                    reward: Reward::One(-1.0),
                    training: None,
                    terminated: true,
                    truncated: false,
                    next_value: 0.,
                }],
            ];
            let frozen = Frozen::new(&eps, 1., 1., true)?;
            let opt = Optim {
                normalize: true,
                ..Default::default()
            };
            let g = m.frozen_gradient(&frozen, &[0, 1], opt)?;
            assert!(g.total.iter().all(|v| v.is_finite()));
            assert!(g.stats.grad_norm > 0.);
            m.apply_gradient(&g.total, Optim::default(), Groups::default())?;
            let mut restored = Model::new(SpatialPick::schema(), net, 19)?;
            restored.restore(&m.checkpoint()?)?;
            assert_eq!(restored.parameters(), m.parameters());
            assert_eq!(restored.moments(), m.moments());
        }
    }

    // Frozen::new_grouped normalizes multi-episode groups independently; singleton falls back.
    let m = model(Encoder::Pooled);
    let t = traces(&m, Pick::default())?.remove(0);
    let v = t.value;
    let mk_ep = |r: f32| {
        vec![Transition {
            trace: t.clone(),
            reward: Reward::One(r),
            training: None,
            terminated: true,
            truncated: false,
            next_value: 0.,
        }]
    };
    let eps = vec![
        mk_ep(v as f32 + 1.0),
        mk_ep(v as f32 + 3.0),
        mk_ep(v as f32 + 100.0),
        mk_ep(v as f32 + 300.0),
        mk_ep(v as f32 + 50.0),
    ];
    let groups = [0usize, 0, 1, 1, 2];
    assert!(Frozen::new_grouped(&eps, Some(&[0, 1]), 1., 1., true).is_err());
    let gf = Frozen::new_grouped(&eps, Some(&groups), 1., 1., true)?;
    let glob = Frozen::new(&eps, 1., 1., true)?;
    close(gf.targets[0][0].advantage, -1.0, 1e-4);
    close(gf.targets[1][0].advantage, 1.0, 1e-4);
    close(gf.targets[2][0].advantage, -1.0, 1e-4);
    close(gf.targets[3][0].advantage, 1.0, 1e-4);
    close(
        gf.targets[4][0].advantage,
        glob.targets[4][0].advantage,
        1e-9,
    );
    let raw = Frozen::new_grouped(&eps, Some(&groups), 1., 1., false)?;
    close(raw.targets[0][0].advantage, 1.0, 1e-5);
    close(raw.targets[3][0].advantage, 300.0, 1e-4);
    Ok(())
}

#[test]
fn frontier_018_extensions() -> Result<()> {
    use rl::train::curriculum::{PlrMetric, SchedulerConfig, TaskObservation, TaskScheduler};
    use std::collections::BTreeMap;

    // 1. Build provenance is populated.
    assert_eq!(rl::BUILD_INFO.source_hash.len(), 64);
    assert!(
        rl::BUILD_INFO
            .source_hash
            .chars()
            .all(|c| c.is_ascii_hexdigit())
    );
    assert!(!rl::BUILD_INFO.git_rev.is_empty());

    // 2. Independent critic width/depth + PopArt exact output preservation + checkpoint round-trip.
    let net = Network {
        encoder: Encoder::Relational,
        width: 8,
        depth: 0,
        attention: 8,
        attn_heads: 2,
        head: 8,
        critic_width: Some(16),
        critic_depth: Some(2),
        ..Default::default()
    };
    let mut m = Model::new(Pick::default().schema(), net, 77)?
        .with_popart(3, 0.5, 1e-3, 77)?
        .with_prior_heads(&[0], 1.5)?;
    m.capture_init();
    assert!(m.counts().critic > 16 * 16);
    let st = Pick::default().observe();
    let v_before: Vec<f64> = (0..3).map(|k| m.value_task(&st, k).unwrap()).collect();
    m.update_popart(0, &[10.0, 20.0, 30.0])?;
    m.update_popart(1, &[-5.0, -4.0, -3.0])?;
    m.update_popart(2, &[100.0, 150.0, 200.0])?;
    for (k, &vb) in v_before.iter().enumerate() {
        let va = m.value_task(&st, k)?;
        close(va, vb, 1e-4);
    }
    let mut restored = Model::new(Pick::default().schema(), net, 99)?
        .with_popart(3, 0.5, 1e-3, 99)?
        .with_prior_heads(&[0], 1.5)?;
    restored.restore(&m.checkpoint()?)?;
    assert_eq!(restored.parameters(), m.parameters());
    assert_eq!(restored.popart(), m.popart());
    assert_eq!(restored.init_params(), m.init_params());

    // 3. ExploreMix records exact behavior distribution and joint log_prob.
    let mut explore = ExploreMix::default();
    explore.epsilon.insert(0, 0.4);
    explore.temperature.insert(0, 2.0);
    let p = Pick::default();
    let base_paths = traces(&m, p)?;
    let mut rngs = [12345u64];
    let tr = m
        .sample_batch_with_options(
            &[p.observe()],
            &[p],
            &mut rngs,
            false,
            Some(&explore),
            Some(&[1]),
        )?
        .remove(0);
    tr.check()?;
    let matching = base_paths
        .iter()
        .find(|bp| bp.tokens() == tr.tokens())
        .unwrap();
    // Depth 0 has head 0; if non-singleton, verify exact epsilon + temp transform.
    let base_logits = m.logits(matching)?;
    if base_logits[0].len() > 1 {
        let scaled: Vec<f64> = base_logits[0].iter().map(|&x| x / 2.0).collect();
        let mx = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = scaled.iter().map(|&x| (x - mx).exp()).collect();
        let sm: f64 = ex.iter().sum();
        let n = ex.len() as f64;
        for (j, &obs_p) in tr.choices[0].probabilities.iter().enumerate() {
            close(obs_p, 0.6 * (ex[j] / sm) + 0.4 / n, 1e-6);
        }
    }

    // 4. Gradient decomposition, head entropy, logit_l2, and reduction modes.
    let ep_short = vec![Transition {
        trace: base_paths[0].clone(),
        reward: Reward::One(1.0),
        training: None,
        terminated: true,
        truncated: false,
        next_value: 0.,
    }];
    let ep_long = vec![
        Transition {
            trace: base_paths[0].clone(),
            reward: Reward::One(0.2),
            training: None,
            terminated: false,
            truncated: false,
            next_value: base_paths[1].value,
        },
        Transition {
            trace: base_paths[1].clone(),
            reward: Reward::One(0.8),
            training: None,
            terminated: true,
            truncated: false,
            next_value: 0.,
        },
    ];
    let eps = vec![ep_short, ep_long];
    let frozen = Frozen::new(&eps, 1.0, 1.0, false)?;
    let mut he = BTreeMap::new();
    he.insert(0, 0.02);
    let opt = Optim {
        entropy: 0.01,
        critic: 0.5,
        logit_l2: 0.005,
        reduction: Reduction::MeanEpisodeDecision,
        ..Default::default()
    };
    let tasks = [0usize, 1];
    let full = m.frozen_gradient_with(&frozen, &[0, 1], Some(&tasks), opt, Some(&he), false)?;
    let parts = m.frozen_gradient_parts(&frozen, &[0, 1], Some(&tasks), opt, Some(&he))?;
    for i in 0..full.total.len() {
        close(full.total[i], parts.total[i], 2e-5);
        close(
            parts.total[i],
            parts.ppo_actor[i] + parts.entropy[i] + parts.critic[i],
            1e-12,
        );
    }
    // Check Episode vs Decision reduction ratio (= total_decisions / n_episodes = 3 / 2).
    let g_ep = m.frozen_gradient_with(
        &frozen,
        &[0, 1],
        Some(&tasks),
        Optim {
            reduction: Reduction::Episode,
            ..opt
        },
        None,
        false,
    )?;
    let g_dec = m.frozen_gradient_with(
        &frozen,
        &[0, 1],
        Some(&tasks),
        Optim {
            reduction: Reduction::Decision,
            ..opt
        },
        None,
        false,
    )?;
    close(g_ep.stats.grad_norm / g_dec.stats.grad_norm, 1.5, 1e-5);

    // 5. PCGrad projects conflicting vectors and leaves aligned vectors intact.
    let (comb, st_pc) = pcgrad_combine(&[vec![1.0, 1.0], vec![-1.0, 1.0]], None, 1)?;
    assert_eq!(st_pc.conflicts, 0);
    close(comb[0], 0.0, 1e-12);
    close(comb[1], 1.0, 1e-12);
    let (comb2, st_pc2) = pcgrad_combine(&[vec![2.0, 0.0], vec![-1.0, 1.0]], None, 2)?;
    assert_eq!(st_pc2.conflicts, 1);
    assert!(st_pc2.mean_cos < 0.);
    // g0 projected onto g1=(-1,1): dot=-2, ||g1||^2=2 -> (2,0) - (-1)*(-1,1) = (1, 1).
    // g1 projected onto g0=(2,0): dot=-2, ||g0||^2=4 -> (-1,1) - (-0.5)*(2,0) = (0, 1).
    // Mean = (0.5, 1.0).
    close(comb2[0], 0.5, 1e-12);
    close(comb2[1], 1.0, 1e-12);

    // 6. AdamW weight_decay and L2-init + shrink_and_perturb preserve norm/bias when excluded.
    let mask = m.decay_mask();
    assert!(mask.iter().any(|&b| b) && mask.iter().any(|&b| !b));
    let mut m_reg = m.clone();
    let p_orig = m_reg.parameters().to_vec();
    let zero_g = vec![0.0; p_orig.len()];
    m_reg.apply_gradient(
        &zero_g,
        Optim {
            lr: 0.1,
            weight_decay: 0.5,
            l2_init: 0.0,
            ..Default::default()
        },
        Groups::default(),
    )?;
    for i in 0..p_orig.len() {
        if !mask[i] {
            assert_eq!(m_reg.parameters()[i], p_orig[i]);
        } else if p_orig[i].abs() > 1e-3 {
            assert!(m_reg.parameters()[i].abs() < p_orig[i].abs());
        }
    }
    // L2-init toward original anchor pulls decayed weights back toward init_params.
    let dist_before: f64 = m_reg
        .parameters()
        .iter()
        .zip(&p_orig)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        .sqrt();
    m_reg.apply_gradient(
        &zero_g,
        Optim {
            lr: 0.1,
            l2_init: 2.0,
            ..Default::default()
        },
        Groups::default(),
    )?;
    let dist_after: f64 = m_reg
        .parameters()
        .iter()
        .zip(&p_orig)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(dist_after < dist_before);
    let mut m_sp = m.clone();
    let disp = m_sp.shrink_and_perturb(0.9, 0.1, 999, true, false)?;
    assert!(disp > 0.);
    for i in 0..p_orig.len() {
        if !mask[i] {
            assert_eq!(m_sp.parameters()[i], p_orig[i]);
        }
    }

    // 7. Network inspection, churn, and disposable actor/critic probes.
    let ns = m.inspect_network(std::slice::from_ref(&st), &base_paths)?;
    assert_eq!(ns.total_params, m.parameters().len());
    assert!(ns.activations.iter().all(|a| a.erank_raw.is_finite()));
    let churn = m.measure_churn(&base_paths, &m_sp)?;
    assert!(churn.mean_kl >= 0. && churn.mean_kl.is_finite());
    let probe_items: Vec<ActorProbeItem> = base_paths
        .iter()
        .filter(|t| t.choices[0].candidates.len() > 1)
        .map(|t| {
            let k = t.choices[0].candidates.len();
            let mut target = vec![0.05 / (k - 1) as f64; k];
            target[0] = 0.95;
            ActorProbeItem {
                trace: t.clone(),
                depth: 0,
                target,
            }
        })
        .collect();
    if !probe_items.is_empty() {
        let before_params = m.parameters().to_vec();
        let pr = m.run_actor_probe(&probe_items, 0.02, 5.0, 20, ProbeSubset::All)?;
        assert_eq!(m.parameters(), before_params.as_slice());
        assert!(pr.final_loss < pr.initial_loss);
    }
    let cr = m.run_critic_probe(
        &[(st.clone(), v_before[0] + 2.0)],
        0.05,
        5.0,
        20,
        ProbeSubset::CriticOnly,
    )?;
    assert!(cr.final_loss < cr.initial_loss);

    // 8. Curriculum schedulers enforce floor, allocate exact lanes, and boost forgetting.
    let cfgs = vec![
        SchedulerConfig::Uniform,
        SchedulerConfig::Fixed {
            weights: vec![1.0, 3.0, 2.0],
        },
        SchedulerConfig::Tscl {
            window: 4,
            ema: 0.5,
            temp: 0.5,
            floor: 0.1,
            forgetting_weight: 5.0,
            use_abs_lp: false,
        },
        SchedulerConfig::Plr {
            ema: 0.5,
            score_temp: 1.0,
            staleness_coef: 0.3,
            floor: 0.1,
            metric: PlrMetric::PositiveValueLoss,
        },
        SchedulerConfig::Exp3S {
            window: 4,
            gamma: 0.1,
            alpha: 0.05,
            eta: 0.5,
            floor: 0.1,
        },
        SchedulerConfig::Hybrid {
            window: 4,
            ema: 0.5,
            lp_weight: 1.0,
            pvl_weight: 0.5,
            forget_weight: 2.0,
            staleness_coef: 0.2,
            temp: 1.0,
            floor: 0.1,
        },
    ];
    for cfg in cfgs {
        let mut sc = TaskScheduler::new(cfg.clone(), 3)?;
        for t in 0..6 {
            let s0 = if t < 3 { 0.9 } else { 0.2 }; // Task 0 regresses (forgetting)
            let s1 = 0.2 + 0.12 * t as f64; // Task 1 steadily improves
            let s2 = 0.5; // Task 2 flat
            sc.observe(&[
                TaskObservation {
                    score: s0,
                    pvl: 0.8,
                    abs_gae: 1.0,
                    ceiling: 1.0,
                    episodes: 4,
                },
                TaskObservation {
                    score: s1,
                    pvl: 0.3,
                    abs_gae: 0.4,
                    ceiling: 1.0,
                    episodes: 4,
                },
                TaskObservation {
                    score: s2,
                    pvl: 0.1,
                    abs_gae: 0.2,
                    ceiling: 1.0,
                    episodes: 4,
                },
            ])?;
        }
        let alloc = sc.allocate_lanes(16, 42);
        assert_eq!(alloc.len(), 16);
        assert!(alloc.iter().all(|&i| i < 3));
        if matches!(cfg, SchedulerConfig::Tscl { .. }) {
            assert!(sc.weights()[0] > sc.weights()[2]);
            assert!(sc.weights().iter().all(|&w| w >= 0.1 - 1e-9));
        }
        let rt: TaskScheduler = serde_json::from_str(&serde_json::to_string(&sc)?)?;
        assert_eq!(rt.weights(), sc.weights());
    }
    Ok(())
}
