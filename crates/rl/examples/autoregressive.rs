//! An enumerable, one-step game. Pass, or choose one of two objects.
//! The positive object is always the second legal pointer.
use rl::{Error, Result, autoregressive::*, core::reward::Reward};
#[derive(Clone, Copy, Debug, Default)]
pub struct Pick {
    pub done: bool,
    pub extra: bool,
    pub reverse: bool,
}
fn option(head: u16, value: Value, input: f32) -> Candidate {
    Candidate {
        token: Token { head, value },
        features: vec![input],
        bias: 0.,
    }
}
const PASS: Value = Value::Category(0);
const PICK: Value = Value::Category(1);
const CONFIRM: Value = Value::Flag(true);
pub const GOOD: Value = Value::Entity(12);
const BAD: Value = Value::Entity(4);

impl Provider for Pick {
    fn schema(&self) -> Schema {
        Schema {
            namespace: "pick".into(),
            version: 1,
            max_len: 3,
            heads: 3,
            global: 1,
            entity: 1,
            kinds: 2,
            candidate: 1,
        }
    }
    fn revision(&self) -> u64 {
        u64::from(self.done)
    }
    fn next(&self, prefix: &[Token]) -> Result<Support> {
        if self.done && prefix.is_empty() {
            return Ok(Support::Terminal);
        }
        let mut support = match prefix {
            [] => vec![option(0, PASS, -1.), option(0, PICK, 1.)],
            [
                Token {
                    head: 0,
                    value: PASS,
                },
            ] => return Ok(Support::Complete),
            [
                Token {
                    head: 0,
                    value: PICK,
                },
            ] => vec![option(1, CONFIRM, 1.)],
            [
                Token {
                    head: 0,
                    value: PICK,
                },
                Token {
                    head: 1,
                    value: CONFIRM,
                },
            ] => vec![option(2, BAD, 0.), option(2, GOOD, 0.)],
            [
                Token {
                    head: 0,
                    value: PICK,
                },
                Token {
                    head: 1,
                    value: CONFIRM,
                },
                Token {
                    head: 2,
                    value: GOOD | BAD,
                },
            ] => return Ok(Support::Complete),
            _ => return Err(Error::Action("unreachable prefix".into())),
        };
        if self.reverse {
            support.reverse()
        }
        Ok(Support::More(support))
    }
}
impl Environment for Pick {
    fn observe(&self) -> State {
        let mut entities = vec![
            Entity {
                key: 4,
                kind: 0,
                features: vec![-1.],
            },
            Entity {
                key: 12,
                kind: 0,
                features: vec![1.],
            },
        ];
        if self.extra {
            entities.push(Entity {
                key: 99,
                kind: 1,
                features: vec![0.4],
            })
        }
        if self.reverse {
            entities.reverse()
        }
        State {
            global: vec![1.],
            entities,
        }
    }
    fn dispatch(&mut self, revision: u64, path: &[Token]) -> Result<Receipt> {
        validate_path(self, revision, path)?;
        let reward = match path.last().map(|t| t.value) {
            Some(GOOD) => Reward::from_primitives(vec![0., 0., 1.])?,
            Some(PASS) => Reward::One(0.),
            _ => Reward::from_primitives(vec![0., 0.])?,
        };
        self.done = true;
        Ok(Receipt {
            reward,
            terminated: true,
            truncated: false,
        })
    }
}
pub fn enumerate(env: &impl Provider, mut prefix: Vec<Token>) -> Result<Vec<Vec<Token>>> {
    let mut paths = Vec::new();
    match env.next(&prefix)? {
        Support::More(candidates) => {
            assert!(prefix.len() < env.schema().max_len && !candidates.is_empty());
            for candidate in candidates {
                prefix.push(candidate.token);
                paths.extend(enumerate(env, prefix.clone())?);
                prefix.pop();
            }
        }
        Support::Complete => paths.push(prefix),
        Support::Terminal => (),
    }
    Ok(paths)
}
pub fn expected(model: &Model) -> Result<f64> {
    let env = Pick::default();
    let mut score = 0.;
    for path in enumerate(&env, vec![])? {
        let trace = model.force(&env.observe(), &env, &path)?;
        let mut lane = env;
        score += trace.log_prob.exp() * f64::from(trace.execute(&mut lane)?.reward.total());
    }
    Ok(score)
}
pub fn train() -> Result<(f64, f64)> {
    let mut model = Model::new(Pick::default().schema(), Network::default(), 89)?;
    let before = expected(&model)?;
    let mut streams = (0..24).collect::<Vec<u64>>();
    let opt = Optim {
        lr: 0.025,
        ..Default::default()
    };
    for _ in 0..16 {
        let mut envs = vec![Pick::default(); streams.len()];
        let episodes = collect(&model, &mut envs, &mut streams, false)?
            .into_iter()
            .map(|t| vec![t])
            .collect::<Vec<_>>();
        let diagnostics = model.ppo(&episodes, 1., 1., opt)?;
        assert!(diagnostics.approx_kl < 1e-10);
        model.ppo(&episodes, 1., 1., opt)?;
    }
    Ok((before, expected(&model)?))
}
#[allow(dead_code)]
fn main() -> Result<()> {
    let (before, after) = train()?;
    println!("Expected reward after 16 batches of 24 episodes, {before:.5} -> {after:.5}");
    Ok(())
}
