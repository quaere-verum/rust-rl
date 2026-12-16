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
    for encoder in [Encoder::Pooled, Encoder::Attention] {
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
    for family in [Encoder::Pooled, Encoder::Attention] {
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
        assert!(norm > 0.005);
        let direction = grad.iter().map(|x| x / norm).collect::<Vec<_>>();
        let eps = 0.005;
        let finite = (exact(&perturb(&m, &direction, eps)?)?
            - exact(&perturb(&m, &direction, -eps)?)?)
            / (2. * eps);
        close(norm, finite, 2e-4);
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
