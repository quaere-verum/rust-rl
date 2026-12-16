# Learning typed action sequences

Use `rl::autoregressive` for an action whose legal arguments depend on preceding choices. The [example](../crates/rl/examples/autoregressive.rs) offers a pass or a selection. Selection requires a confirmation with only one legal answer, followed by a pointer to one of two objects. The second object pays one on the third physical tick. No other choice pays. Always completing an operation with its first legal target cannot solve this task.

From the workspace root with Rust 1.95 and a C++ linker

```sh
cargo run --release --locked -p rust-rl --example autoregressive
cargo test --release --locked -p rust-rl --test autoregressive -- --nocapture
cargo check --release --locked -p rust-rl --no-default-features --lib
```

In the CPU example, 16 independent batches of 24 single-decision games, two updates per batch, increased exact expected reward from 0.27646 to 0.96518. Probabilities are computed by traversing all three leaves. This is a pipeline check for a deliberately solvable task.

## Interface and migration

The protocol supplements the finite, discrete, continuous, conditional and graph interfaces. Those interfaces and their resets, collectors, likelihood contracts and checkpoint formats are unchanged. Existing agents can keep their existing environment. An application adopting the new interface supplies a parallel `Provider` and, for the ready-made vector collector, `Environment`. Reuse its original simulator and validator. There is no automatic conversion from a partially bound action to a fully bound one.

With default features disabled the [protocol and targets](../crates/rl/src/autoregressive/mod.rs) remain available. The [model, training and collector](../crates/rl/src/autoregressive/learn.rs) require `neural`, enabled by default. Names below are in `rl::autoregressive`.

1. Choose a `Schema` namespace and positive version. Set the global, entity and candidate feature widths, entity category count, number of semantic heads and maximum complete path length. Bump the application version when feature transforms, head meanings, timing labels or token bindings change. Width checks alone cannot detect those differences.
2. Expose a public `State`. Every entity has a unique opaque key, zero-based category and a fixed-width feature vector. The number of entities can vary. Include order or priority explicitly as features where needed. Neither row offset nor entity key is a numerical input. A public encoding can be built from an existing structured observation.
3. Implement `Provider::next`. A prefix is a slice of `Token { head, value }`. Values can be categorical, a quantity, a flag or an entity key. `More` gives the candidates for one head. Every offered choice must admit at least one legal completion within the schema bound. Expose a singleton when a head is deterministic. The head, value type and number of remaining choices may vary by prefix. `Complete` marks exactly one full action. `Terminal` means no action is allowed. Return an error for an invalid prefix. The policy checks visited supports and cannot certify a provider's unvisited paths without enumerating them.
4. Choose numerical candidate features explicitly. Encode nonentity categories, flag meanings or quantities in these features. A pointer also gathers its entity's representation. Features must be finite. An optional fixed `bias` in [−100,100] adds to the candidate logit. Use zero unless declaring a prior. The learned score and the bias both contribute to the behavior law, and the trace preserves both the input features and the bias.
5. Give each independent lane an observation revision. Change it on every transition and reset, including a return to a numerically identical state. Implement `dispatch` with `validate_path` and staged validation before committing resources. Emit one `Receipt` with chronological `core::reward::Reward`, termination and truncation flags. For a truncation keep the factual successor available for bootstrapping. Never reset inside dispatch. `Trace::execute` checks the state and every visited support before invoking the environment. Direct callers must enforce the same checks as appropriate.

## Exact initial categorical priors

The optional `Model::new(schema, network, seed)?.with_prior_heads(&[0, 2], 3.0)?` configures two semantic heads before training. Put log reference masses in `Candidate.bias` and distinguish options by their features or pointers. At initialization a selected head returns those masses normalized over its actual support, regardless of preceding choices or support sizes on later heads. Use a zero bias for equal masses. Set a positive finite gain and distinct valid head numbers. All other heads retain the original scoring function.

For a selected head of width H, key k, prefix query q, and numerical candidate features f, the logit is

```text
bias + gain × (dot(q × k, residual) / sqrt(H) + dot(f, offset))
```

The elementwise product uses the same keys and queries as ordinary heads. Each selected head adds H residual weights and one unbounded linear offset weight per numerical candidate feature. Both vectors start at zero. The first update reaches the added weights directly and following updates can also train the encoder through them. Distinct one-hot feature columns give independent trainable offsets for categorical alternatives. Equal numerical features and keys cannot distinguish two alternatives except by their fixed biases. The implementation uses Burn for the conditioned residual and the f64 host softmax for the final offset and its derivative. Exogenous choices should be recorded by the application outside the path. Set entropy to zero where choices are intentionally redundant.

These new actor weights are appended after common parameters without drawing extra random numbers. Use the same superset of heads in comparisons. `prior_heads()` returns their sorted IDs and gain. Checkpoint restore checks both. Existing models default to the original scoring and parameter layout and do not serialize a new field. One regression fits an initially 0.0001-probability outcome above 0.9. Another enumerates a duration choice with stochastic fixed continuation, verifies the expected-return derivative in two opposing contexts and checks the expected gradient vanishes when all durations have already expired.

## Sampling, demonstrations and replay

`Model::new(schema, network, seed)` initializes a shared actor and critic. `sample` and `sample_batch` accept independent caller-owned `u64` SplitMix streams. Snapshot those streams with the environment and task generator. The streams advance only on stochastic heads with more than one choice. Greedy evaluation maximizes each conditional, breaking ties in ascending token order. It does not search for the most probable leaf. Sampling canonicalizes each support by semantic token before drawing. The batch order does not enter the random stream. The CPU backend may change the last floating-point bits for different matrix shapes. For bitwise continuation restore the same batch partition and ordering.

`force` traverses a complete supplied path without advancing the environment. It rejects missing or invalid arguments, trailing arguments and out-of-budget branches. `Trace` stores the schema, public observation, revision, choices, stable keys, legal supports, behavior probabilities, joint log probability and pre-action value. Persist these records via serde. Call `check` on imported records before extracting tokens. An external importer must also establish that a recorded action belongs to its source trajectory. A consistency check cannot authenticate external labels.

For supervised training collect only fully observed paths. Omit a sample with unknown labels or integrate over its missing argument outside this baseline. `bc` takes one minibatch of traces and averages joint negative log likelihood over examples. `evaluate` and `evaluate_batch` reproduce the visited paths using current parameters and the stored candidates. They do not inspect the current environment. `nll_gradient` exposes the corresponding loss and gradients. `parameters` returns the same flat order. `reset_optimizer` starts a fresh optimizer after transfer while retaining the shared encoder and actor weights.

## Batch layout and neural computation

The f32 Burn Flex implementation uses the library's tensor helpers, autodiff backend and `core::checkpoint::Checkpoint` trait. Each lane encodes one observation per decision. Global and type-conditioned entity projections share residual MLP layers. The attention variant also applies scaled dot-product self-attention over real entity rows and the global context. Padding is excluded from key probabilities and every pooled statistic. Both models pool by category with either a mean or a sum divided by square root count. Log counts are retained. The value comes directly from the fused context before any argument is sampled.

For each depth the live candidates form one ragged matrix. Each row joins a learned semantic-head indicator, supplied features and the referenced entity when present. Its score uses a scaled dot product with a head-conditioned context. The chosen key updates the context for the next argument. Even a singleton may condition subsequent choices. It contributes exactly zero log probability, entropy and direct score gradient. Completed paths have no rows at later depths. There is no padded action product. `counts` partitions the flat weights into shared, actor-only and critic-only parameters without double counting. Width, residual depth, pooling, attention dimension and head width are independent `Network` options.

`collect` makes one synchronous step of independent cloneable environments. It stages lanes and random streams until every receipt is valid. Its temporary clones avoid partial vector mutation. Neither simulator clones nor unvisited action branches enter a transition. Custom hosts can use `sample_batch` directly and populate `Transition` from the same authoritative receipts. The reference collector evaluates live successor values independently. Hosts may reuse the next pre-action prediction if it belongs to the same frozen policy and factual successor.

## Targets and optimization

Store each chronological lane in a separate `Vec<Transition>`. The factual reward stays in `reward`. A supplied `training` override is a complete **already physically discounted** aggregate. It replaces that aggregate only for targets. The duration and continuation still follow the factual trace. Store the frozen next-state value, including on an external cutoff. A true terminal ignores that value. If transforming rewards, use the matching value convention on both sides.

`targets` uses `Reward::discounted_f64`. For duration k, delta is the discounted aggregate plus γᵏ times the successor prediction on a bootstrap, minus the pre-action prediction. The advantage adds (γλ)ᵏ times the following advantage unless the transition ends an episode, is truncated or closes a fragment. A fragment bootstraps from its factual successor but has no following advantage. `physical_lambda(Some(h), rate)` converts a half-life in seconds to a per-tick decay. `None` selects one. The older `data::gae` per-decision convention remains available for existing learners.

For `ppo` or `ppo_gradient` supply a fixed number of episodes or fragments. The loss sums contributions over decisions and divides by the number of input sequences. Split at every reset. A batch of unequal fragments therefore estimates a mean per supplied fragment. Use complete episodes when estimating an episodic objective. Optional advantage standardization applies across all real decisions together. Internal subbatches of 32 (128 with prior heads) bound activation memory without changing that denominator. Reuse the same frozen traces and bootstraps for each PPO epoch. A minibatch is one call, with one clipped Adam update and persisted first and second moments.

The selected conditional log probabilities sum to one joint log probability. PPO exponentiates its difference from the frozen behavior value and clips once. `clip: None` disables ratio clipping. The scalar likelihood derivatives and loss diagnostics use f64. Burn propagates the resulting cotangents through the entire f32 encoder and prefix computations. Global gradient norm clipping precedes Adam. `Stats.loss` reports the training reduction. NLL, approximate KL (ratio − 1 − log ratio), value MSE and the fraction outside the ratio band are per decision. Ratio extrema cover the real decisions. Gradient norms are before gradient clipping. `actor_grad` excludes shared weights.

`HeadStats` excludes singleton visits. Accuracy counts whether the highest-scored token matches the supplied one. NLL, conditional entropy and conditional KL are means at the recorded visits to each head. Conditional KL sums over all available candidates in that prefix. Multiply the head means by their visit counts and divide by decisions to estimate the behavior-weighted chain sum. It is an exact joint KL only when prefixes have been integrated under the full old law. Entropy becomes a Monte Carlo estimate of current joint entropy only when prefixes come from the current policy.

The optional entropy coefficient regularizes conditional distributions at recorded prefixes. Prefix visitation is held fixed in this gradient. It is not the full gradient of joint entropy. For the example tree, a uniform root and a uniform second choice give masses 1/2, 1/4, 1/4. Maximizing joint entropy would assign 2/3 to the longer branch and give all three leaves equal mass. A per-decision entropy payment can also favor more decisions per physical interval. The default coefficient is zero.

### Reading update diagnostics

`advantage_mean` and `advantage_std` describe all real decisions before normalization. `explained_variance` uses one minus the variance of target errors divided by the variance of frozen value targets. Constant targets and supervised batches give `None`. `actor_grad`, `critic_grad` and `shared_grad` partition the total gradient by parameter ownership. `shared_critic_grad` uses a separate value-only backward pass with the same cotangents, and `shared_actor_grad` uses the difference from the combined gradient before taking its norm. The two shared contributions can reinforce or cancel. The second pass is diagnostic only and never changes the update.

`HeadStats.selected_prob` averages current probability on recorded tokens. `score_grad` is the Euclidean norm of the reduced loss derivatives over every candidate logit at that head's non-singleton visits. `prior_grad` measures the aggregate gradient norm on that head's optional residual and offset parameters. A nonzero score gradient can coexist with a zero parameter gradient after aggregation. These diagnostics describe sampled loss derivatives, not expected learning progress.

## Persistence and verification

Serialize `Model` or call `checkpoint` to obtain a `LearnerRecord` containing a versioned neural model, feature and action schema, optimizer state and update index. `restore` validates before replacing the destination. Record optimizer hyperparameters, streams, lane and data positions alongside it in the application. To resume between updates preserve incomplete fragments and their frozen behavior traces. A checkpoint at a full collection boundary is simpler.

[Tests](../crates/rl/tests/autoregressive.rs) check the exhaustive leaf law and 2,048 samples, invalid addresses, stale paths, replay after mutation, singleton effects, shuffled rows and candidates, clipping on the complete path, physical discount and truncation, padded-lane gradients, supervised fitting, checkpoint restoration and return improvement. The two-state test traverses every complete variable-length episode. It compares the probability-weighted actor gradient at the behavior point with a finite difference of expected return. Dividing each episode by its own number of decisions fails this comparison.
