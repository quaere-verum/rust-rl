//! Single-encode beam + anchor action-tree search for planning guidance.
use super::*;

pub(super) struct BeamChild {
    pub parent: usize,
    pub cand_idx: usize,
    pub tokens: Vec<Token>,
    pub log_prob: f64,
    pub anchor_ids: Vec<usize>,
}

pub(super) fn inherit_anchors(
    parent_anchors: &[usize],
    anchors: &[Vec<Token>],
    depth: usize,
    cand_token: Token,
    is_best: bool,
) -> Vec<usize> {
    if parent_anchors.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &aid in parent_anchors {
        let keep = if depth < anchors[aid].len() {
            cand_token == anchors[aid][depth]
        } else {
            is_best
        };
        if keep {
            out.push(aid);
        }
    }
    out
}

/// Keep the top `beam_width` children by `(descending log_prob, ascending tokens)`
/// plus any child carrying at least one active anchor tag.
pub(super) fn select_beam_children(
    mut children: Vec<BeamChild>,
    beam_width: usize,
    exhaustive: &mut bool,
) -> Vec<BeamChild> {
    let total = children.len();
    children.sort_by(|a, b| {
        b.log_prob
            .total_cmp(&a.log_prob)
            .then_with(|| a.tokens.cmp(&b.tokens))
    });
    let mut kept = Vec::with_capacity(total.min(beam_width.saturating_add(8)));
    for (rank, child) in children.into_iter().enumerate() {
        if rank < beam_width || !child.anchor_ids.is_empty() {
            kept.push(child);
        }
    }
    if kept.len() < total {
        *exhaustive = false;
    }
    kept
}

pub(super) fn finalize_beam(
    value: f64,
    mut completed: Vec<ScoredPath>,
    exhaustive: bool,
) -> Result<BeamOutput> {
    ensure(
        !completed.is_empty() && value.is_finite(),
        "empty completed beam or nonfinite value",
    )?;
    completed.sort_by(|a, b| {
        b.log_prob
            .total_cmp(&a.log_prob)
            .then_with(|| a.tokens.cmp(&b.tokens))
    });
    let mut covered_mass = 0.0_f64;
    for p in &completed {
        ensure(p.log_prob.is_finite(), "nonfinite beam log_prob")?;
        covered_mass += p.log_prob.exp();
    }
    ensure(covered_mass.is_finite(), "nonfinite beam probability mass")?;
    Ok(BeamOutput {
        value,
        paths: completed,
        covered_mass,
        exhaustive,
    })
}

impl Model {
    /// Score complete legal paths from a single encoded `State` using bounded beam
    /// expansion plus protected `anchors` (partial prefixes or complete paths).
    ///
    /// - Encodes `state` once and evaluates `value` for `task` (with PopArt unnormalization).
    /// - Applies `temperature` scaling (`> 0`) to every head's logits before softmax.
    /// - Follows each entry in `anchors` while legal; if an anchor is a partial prefix,
    ///   protects its greedy conditional continuation until `Support::Complete`.
    ///   Illegal anchors are ignored without error.
    pub fn beam_search(
        &self,
        state: &State,
        provider: &impl Provider,
        beam_width: usize,
        anchors: &[Vec<Token>],
        temperature: f64,
        task: usize,
    ) -> Result<BeamOutput> {
        ensure(
            beam_width > 0 && temperature.is_finite() && temperature > 0.0,
            "beam_width and temperature must be finite and positive",
        )?;
        ensure(
            provider.schema() == self.schema,
            "provider schema mismatch in beam_search",
        )?;
        let l = self.layout()?;
        ensure(
            l.counts.total == self.params.len(),
            "network parameter mismatch",
        )?;
        let revision = provider.revision();
        let out = if let Some(rel) = &l.relational
            && self.uses_fast_rel(&l)
        {
            fast_rel::beam_infer(
                self,
                &l,
                rel,
                state,
                provider,
                beam_width,
                anchors,
                temperature,
                task,
            )?
        } else {
            self.beam_burn(&l, state, provider, beam_width, anchors, temperature, task)?
        };
        ensure(
            provider.revision() == revision,
            "provider revision mutated during beam_search",
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn beam_burn(
        &self,
        l: &Layout,
        state: &State,
        provider: &dyn Provider,
        beam_width: usize,
        anchors: &[Vec<Token>],
        temperature: f64,
        task: usize,
    ) -> Result<BeamOutput> {
        let dev = infer_device();
        let w = vec_on(&self.params, &dev);
        let encoded = self.encode(&[state], l, &w, false)?;
        let raw_val = if let Some(cols) = &encoded.value_cols {
            let k = self.popart.as_ref().map_or(0, |p| p.task_index(task));
            cols.clone().narrow(1, k, 1).into_scalar::<f32>() as f64
        } else {
            encoded.value.clone().into_scalar::<f32>() as f64
        };
        let value = self.unnorm_value(task, raw_val);
        let slots = &encoded.slots[0];
        let null_entity = (encoded.entities.dims()[0] - 1) as i32;
        let stride = self.schema.candidate + self.schema.heads;

        struct ActiveNode {
            tokens: Vec<Token>,
            log_prob: f64,
            anchor_ids: Vec<usize>,
            prev_pos: Option<[f32; 2]>,
        }

        let mut active = vec![ActiveNode {
            tokens: Vec::new(),
            log_prob: 0.0,
            anchor_ids: (0..anchors.len()).collect(),
            prev_pos: None,
        }];
        let mut hidden = encoded.global.clone();
        let mut completed = Vec::new();
        let mut exhaustive = true;

        for depth in 0..=self.schema.max_len {
            if active.is_empty() {
                break;
            }
            let b = active.len();
            let mut live_parents = Vec::new();
            let mut supports: Vec<Vec<Candidate>> = Vec::new();
            let mut owners = Vec::new();
            let mut pointers = Vec::new();
            let mut heads = Vec::new();
            let mut features = Vec::new();

            for (i, node) in active.iter().enumerate() {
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
                    Support::More(mut candidates) => {
                        ensure(depth < self.schema.max_len, "action exceeded schema bound")?;
                        check_support(&self.schema, state, &candidates)?;
                        candidates.sort_unstable_by_key(|c| c.token);
                        let local_idx = live_parents.len() as i32;
                        live_parents.push(i);
                        heads.push(i32::from(candidates[0].token.head));
                        for c in &candidates {
                            owners.push(local_idx);
                            pointers.push(match c.token.value {
                                Value::Entity(k) => {
                                    let idx = slots
                                        .binary_search_by_key(&k, |&(id, _)| id)
                                        .map_err(|_| Error::Action("missing entity".into()))?;
                                    slots[idx].1
                                }
                                _ => null_entity,
                            });
                            features.extend_from_slice(&c.features);
                            let start = features.len();
                            features.resize(start + self.schema.heads, 0.0);
                            features[start + c.token.head as usize] = 1.0;
                        }
                        supports.push(candidates);
                    }
                }
            }

            let total = owners.len();
            if total == 0 {
                break;
            }
            let live_b = live_parents.len();
            let live_hidden = if live_b == b {
                hidden.clone()
            } else {
                let idxs: Vec<i32> = live_parents.iter().map(|&i| i as i32).collect();
                hidden.select(0, indices_on(idxs, &dev))
            };

            let pointers_copy = pointers.clone();
            let inputs = Tensor::cat(
                vec![
                    matrix_on_device(features, total, stride, &dev),
                    encoded
                        .entities
                        .clone()
                        .select(0, indices_on(pointers, &dev)),
                ],
                1,
            );
            let pair_bias = if !encoded.positions.is_empty()
                && let Some(rel) = &l.relational
                && let Some(sp_mat) = rel.spatial_pair
            {
                let mut pf = vec![0.0_f32; total * 4];
                for (row_idx, (&owner, &ptr)) in owners.iter().zip(&pointers_copy).enumerate() {
                    let parent = &active[live_parents[owner as usize]];
                    if let (Some(pp), Some(cp)) = (parent.prev_pos, encoded.positions[ptr as usize])
                    {
                        let dx = cp[0] - pp[0];
                        let dy = cp[1] - pp[1];
                        let d = dx.abs() + dy.abs();
                        pf[row_idx * 4] = dx;
                        pf[row_idx * 4 + 1] = dy;
                        pf[row_idx * 4 + 2] = d;
                        pf[row_idx * 4 + 3] = (-6.0 * d).exp();
                    }
                }
                let head_oh = inputs
                    .clone()
                    .narrow(1, self.schema.candidate, self.schema.heads);
                Some(
                    (matrix_on_device(pf, total, 4, &dev).matmul(sp_mat.get(&w)) * head_oh)
                        .sum_dim(1)
                        .reshape([total]),
                )
            } else {
                None
            };
            let keys = if let Some(rel) = &l.relational {
                relational::layer_norm(relational::linear(inputs.clone(), l.keys, &w), rel.ln_k, &w)
            } else {
                inputs.clone().matmul(l.keys.get(&w)).tanh()
            };
            let (priors, gain) = self.prior_heads();
            let residual_rows: Vec<_> = if priors.is_empty() {
                vec![]
            } else {
                heads
                    .iter()
                    .map(|&head| {
                        priors.binary_search(&(head as u16)).unwrap_or(priors.len()) as i32
                    })
                    .collect()
            };
            let mut query = {
                let raw_q =
                    live_hidden.clone() + l.query.get(&w).select(0, indices_on(heads, &dev));
                if let Some(rel) = &l.relational {
                    relational::layer_norm(raw_q, rel.ln_q, &w)
                } else {
                    raw_q.tanh()
                }
            };
            if residual_rows.iter().any(|&r| (r as usize) < priors.len()) {
                let scales = Tensor::cat(
                    vec![
                        l.residual_heads.get(&w) * gain,
                        filled_on(1, self.network.head, 1.0, &dev),
                    ],
                    0,
                );
                query = query * scales.select(0, indices_on(residual_rows.clone(), &dev));
            }
            let instances = indices_on(owners, &dev);
            let query = query.select(0, instances.clone());
            let scores = (query * keys.clone()).sum_dim(1).reshape([total])
                / (self.network.head as f32).sqrt();
            let scores = if let Some(pb) = pair_bias {
                scores + pb
            } else {
                scores
            };
            let scores = if self.context.is_some() || self.direct.is_some() {
                let prefix = Tensor::cat(
                    vec![live_hidden.clone(), filled_on(live_b, 1, 1.0, &dev)],
                    1,
                )
                .select(0, instances);
                let mut out = scores;
                for (cfg, mat, replace) in [
                    (&self.direct, l.direct, true),
                    (&self.context, l.context, false),
                ] {
                    if let Some(p) = cfg {
                        let mask = supports
                            .iter()
                            .flat_map(|s| s.iter())
                            .map(|c| {
                                if p.heads.contains(&c.token.head) {
                                    1.0
                                } else {
                                    0.0
                                }
                            })
                            .collect::<Vec<f32>>();
                        if mask.contains(&1.0) {
                            let basis = if replace {
                                inputs.clone().narrow(1, 0, self.schema.candidate)
                            } else {
                                inputs.clone()
                            };
                            let y = (basis.matmul(mat.get(&w)) * prefix.clone())
                                .sum_dim(1)
                                .reshape([total])
                                * p.gain;
                            let m = vec_on(&mask, &dev);
                            if replace {
                                out = out * (m.clone() * (-1.0) + 1.0);
                            }
                            out = out + y * m;
                        }
                    }
                }
                out
            } else {
                scores
            };
            let raw = to_vec(scores)?;

            let mut offset = 0usize;
            let mut all_children = Vec::with_capacity(total);
            let mut flat_offsets = Vec::with_capacity(live_b);
            for (local_i, candidates) in supports.iter().enumerate() {
                flat_offsets.push(offset);
                let n = candidates.len();
                let parent_idx = live_parents[local_i];
                let parent = &active[parent_idx];
                let offsets = residual_rows.get(local_i).and_then(|&r| {
                    if r as usize == priors.len() {
                        return None;
                    }
                    let start = l.offsets.start + r as usize * l.offsets.cols;
                    Some(&self.params[start..start + l.offsets.cols])
                });
                let mut probs = raw[offset..offset + n]
                    .iter()
                    .zip(candidates.iter())
                    .map(|(&x, c)| {
                        let adjustment = offsets.map_or(0.0, |weights| {
                            f64::from(gain)
                                * weights
                                    .iter()
                                    .zip(&c.features)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum::<f64>()
                        });
                        (f64::from(x) + c.bias + adjustment) / temperature
                    })
                    .collect::<Vec<_>>();
                let mut best = 0usize;
                for j in 1..n {
                    if probs[j] > probs[best] {
                        best = j;
                    }
                }
                let max = probs[best];
                let mut sum = 0.0;
                for x in &mut probs {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                ensure(sum.is_finite() && sum > 0.0, "nonfinite logits")?;
                for x in &mut probs {
                    *x /= sum;
                    ensure(*x > 0.0, "categorical probability underflow")?;
                }
                for (j, cand) in candidates.iter().enumerate() {
                    let mut tokens = Vec::with_capacity(parent.tokens.len() + 1);
                    tokens.extend_from_slice(&parent.tokens);
                    tokens.push(cand.token);
                    let anchor_ids =
                        inherit_anchors(&parent.anchor_ids, anchors, depth, cand.token, j == best);
                    all_children.push(BeamChild {
                        parent: local_i,
                        cand_idx: j,
                        tokens,
                        log_prob: parent.log_prob + probs[j].ln(),
                        anchor_ids,
                    });
                }
                offset += n;
            }

            let kept = select_beam_children(all_children, beam_width, &mut exhaustive);
            if kept.is_empty() {
                break;
            }
            let next_b = kept.len();
            let mut parent_sel = Vec::with_capacity(next_b);
            let mut key_sel = Vec::with_capacity(next_b);
            let mut next_active = Vec::with_capacity(next_b);
            for child in kept {
                let flat_idx = flat_offsets[child.parent] + child.cand_idx;
                parent_sel.push(child.parent as i32);
                key_sel.push(flat_idx as i32);
                let orig_parent = &active[live_parents[child.parent]];
                let next_pos = if !encoded.positions.is_empty() {
                    let ptr = pointers_copy[flat_idx] as usize;
                    encoded.positions[ptr].or(orig_parent.prev_pos)
                } else {
                    None
                };
                next_active.push(ActiveNode {
                    tokens: child.tokens,
                    log_prob: child.log_prob,
                    anchor_ids: child.anchor_ids,
                    prev_pos: next_pos,
                });
            }
            let parent_hidden = live_hidden.select(0, indices_on(parent_sel, &dev));
            let chosen_keys = keys.select(0, indices_on(key_sel, &dev));
            hidden = if let Some(rel) = &l.relational {
                let rec_in = Tensor::cat(vec![parent_hidden.clone(), chosen_keys], 1);
                relational::layer_norm(
                    parent_hidden
                        + burn::tensor::activation::silu(relational::linear(
                            rec_in,
                            l.recurrence,
                            &w,
                        )),
                    rel.ln_rec,
                    &w,
                )
            } else {
                let g_rep = encoded
                    .global
                    .clone()
                    .select(0, indices_on(vec![0; next_b], &dev));
                (parent_hidden.matmul(l.recurrence.get(&w)) * 0.5 + g_rep + chosen_keys).tanh()
            };
            active = next_active;
        }

        finalize_beam(value, completed, exhaustive)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BranchProv {
        schema: Schema,
        rev: u64,
        keys: Vec<u64>,
    }
    impl Provider for BranchProv {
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
                        bias: 1.5,
                    },
                    Candidate {
                        token: Token {
                            head: 0,
                            value: Value::Flag(true),
                        },
                        features: vec![0.0, 1.0, -0.5],
                        bias: -1.2,
                    },
                ])),
                1 if prefix[0].value == Value::Flag(true) => Ok(Support::More(
                    (0..3)
                        .map(|c| Candidate {
                            token: Token {
                                head: 1,
                                value: Value::Category(c),
                            },
                            features: vec![c as f32 * 0.4, 0.1, 1.0],
                            bias: -0.3 * c as f64,
                        })
                        .collect(),
                )),
                2 if prefix[1].value != Value::Category(0) => Ok(Support::More(
                    self.keys
                        .iter()
                        .enumerate()
                        .map(|(i, &k)| Candidate {
                            token: Token {
                                head: 2,
                                value: Value::Entity(k),
                            },
                            features: vec![0.0, i as f32 * 0.2, -0.1],
                            bias: 0.1 * i as f64,
                        })
                        .collect(),
                )),
                _ => Ok(Support::Complete),
            }
        }
    }

    fn toy_state(s: &Schema) -> State {
        State {
            global: (0..s.global).map(|i| (i as f32 * 0.17).sin()).collect(),
            entities: (0..4)
                .map(|i| Entity {
                    key: 10 + i as u64 * 7,
                    kind: i % s.kinds,
                    features: (0..s.entity)
                        .map(|j| ((i * 5 + j) as f32 * 0.23).cos())
                        .collect(),
                })
                .collect(),
        }
    }

    #[test]
    fn beam_search_and_value_task_match_force_and_burn_across_encoders() -> Result<()> {
        let s = Schema {
            namespace: "beam.test".into(),
            version: 1,
            max_len: 4,
            heads: 4,
            kinds: 3,
            entity: 8,
            global: 6,
            candidate: 3,
        };
        let st = toy_state(&s);
        let prov = BranchProv {
            schema: s.clone(),
            rev: 9,
            keys: st.entities.iter().map(|e| e.key).collect(),
        };

        for enc in [Encoder::Pooled, Encoder::Attention, Encoder::Relational] {
            let mut m = Model::new(
                s.clone(),
                Network {
                    encoder: enc,
                    width: 16,
                    depth: usize::from(enc != Encoder::Relational),
                    attention: 16,
                    attn_heads: 4,
                    head: 16,
                    pool_by_kind: enc == Encoder::Relational,
                    ..Default::default()
                },
                77,
            )?;
            if enc == Encoder::Relational {
                m = m
                    .with_popart(3, 0.2, 1e-2, 77)?
                    .with_prior_heads(&[0, 2], 1.3)?
                    .with_context_heads(&[1, 2], 0.6)?;
                m.update_popart(1, &[4.0, 8.0])?;
            }
            // Exhaustive beam (1 + 1 + 2 * 4 = 10 total leaves).
            let full = m.beam_search(&st, &prov, 32, &[], 1.0, 1)?;
            assert!(full.exhaustive);
            assert_eq!(full.paths.len(), 10);
            assert!((full.covered_mass - 1.0).abs() < 1e-6);

            let v_direct = m.value_task(&st, 1)?;
            assert!((full.value - v_direct).abs() < 1e-5);

            for p in &full.paths {
                let forced = m.force(&st, &prov, &p.tokens)?;
                assert!((p.log_prob - forced.log_prob).abs() < 2e-5);
            }

            if enc == Encoder::Relational {
                let l = m.layout()?;
                assert!(m.uses_fast_rel(&l));
                let burn_full = m.beam_burn(&l, &st, &prov, 32, &[], 0.7, 1)?;
                let fast_full = m.beam_search(&st, &prov, 32, &[], 0.7, 1)?;
                assert_eq!(fast_full.paths.len(), burn_full.paths.len());
                assert!((fast_full.value - burn_full.value).abs() < 2e-5);
                for (fp, bp) in fast_full.paths.iter().zip(&burn_full.paths) {
                    assert_eq!(fp.tokens, bp.tokens);
                    assert!((fp.log_prob - bp.log_prob).abs() < 2e-5);
                }
            }

            // Narrow beam (width 1) with partial, complete, and illegal anchors.
            let rare_partial = vec![
                Token {
                    head: 0,
                    value: Value::Flag(true),
                },
                Token {
                    head: 1,
                    value: Value::Category(2),
                },
            ];
            let rare_complete = vec![
                Token {
                    head: 0,
                    value: Value::Flag(true),
                },
                Token {
                    head: 1,
                    value: Value::Category(1),
                },
                Token {
                    head: 2,
                    value: Value::Entity(st.entities[3].key),
                },
            ];
            let illegal_anchor = vec![Token {
                head: 0,
                value: Value::Category(999),
            }];
            let pruned = m.beam_search(
                &st,
                &prov,
                1,
                &[rare_partial.clone(), rare_complete.clone(), illegal_anchor],
                0.7,
                1,
            )?;
            assert!(!pruned.exhaustive);
            assert!(pruned.covered_mass < 1.0 && pruned.covered_mass > 0.0);
            assert!(pruned.paths.iter().any(|p| p.tokens == rare_complete));
            assert!(
                pruned
                    .paths
                    .iter()
                    .any(|p| p.tokens.starts_with(&rare_partial) && p.tokens.len() == 3)
            );
            // Match temperature-scaled probabilities against exhaustive beam at T = 0.7.
            let full_t = m.beam_search(&st, &prov, 32, &[], 0.7, 1)?;
            for p in &pruned.paths {
                let ref_p = full_t
                    .paths
                    .iter()
                    .find(|x| x.tokens == p.tokens)
                    .expect("present in exhaustive tree");
                assert!((p.log_prob - ref_p.log_prob).abs() < 2e-5);
            }

            // Verify `value_task_batch` matches `value_task` across states.
            let batch_vals = m.value_task_batch(&[&st, &st], 1)?;
            assert_eq!(batch_vals.len(), 2);
            assert!((batch_vals[0] - full.value).abs() < 1e-6);
            assert!((batch_vals[1] - full.value).abs() < 1e-6);

            // Verify `decode_tokens` matches `sample` / `sample_batch_with_temperature`
            // bit-for-bit on decoded tokens AND RNG state across greedy, T=1.0, and T=0.7.
            let mut rng_g1 = 12345u64;
            let mut rng_g2 = 12345u64;
            let t_g1 = m.sample(&st, &prov, &mut rng_g1, true)?.tokens();
            let t_g2 = m.decode_tokens(&st, &prov, &mut rng_g2, 1.0, true)?;
            assert_eq!(t_g1, t_g2);
            assert_eq!(rng_g1, rng_g2);

            for temp in [1.0, 0.7] {
                for seed in 0..8u64 {
                    let mut r1 = 900 + seed;
                    let mut r2 = 900 + seed;
                    let t1 = m
                        .sample_batch_with_temperature(
                            std::slice::from_ref(&st),
                            std::slice::from_ref(&prov),
                            std::slice::from_mut(&mut r1),
                            temp,
                        )?
                        .remove(0)
                        .tokens();
                    let t2 = m.decode_tokens(&st, &prov, &mut r2, temp, false)?;
                    assert_eq!(t1, t2, "decode_tokens mismatch at T={temp} seed={seed}");
                    assert_eq!(r1, r2, "decode_tokens RNG mismatch at T={temp} seed={seed}");
                }
            }
        }
        Ok(())
    }
}
