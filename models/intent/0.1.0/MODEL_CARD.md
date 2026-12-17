---
language:
  - pt
  - en
  - es
pipeline_tag: text-classification
tags:
  - rust
  - synthetic-data
  - intent-classification
  - edge
---

# CIATTO Nano Intent 0.1.0 — synthetic research classifier

A small offline text intent classifier taught with 54 newly written synthetic phrases in Portuguese, English and Spanish. It distinguishes `queue_status`, `open_manual` and `contact_support`; the runtime may abstain with `unknown`. It does not call tools, execute actions or require network access.

This is an independent public research model, not an export of the private CIATTO Lab models. It uses no private weights, code, data or logs. The learned artifact is a 1,733-byte versioned TSV with unique-token counts for each of three labels. The Rust runtime scores with additive smoothing, then abstains on insufficient evidence, competing intent-specific evidence, or a small lead over the next class. No external dependencies. The 1,733 bytes describe the weights artifact only, not the executable or the full repository.

## Run and reproduce

Run these commands in `models/intent/0.1.0` in [the Rust repository](https://github.com/ciatto/nano-ia). This is a custom TSV, **not** a Transformers or GGUF model. Hosted inference support is not assumed.

```sh
cargo run --offline --quiet -- predict 'qual a minha posição na fila de tarefas'
cargo run --offline --quiet -- predict 'mudar minha senha agora'
cargo run --offline --quiet -- eval
cargo test --offline
cargo run --offline --quiet -- train /tmp/nano-ia-retrained.tsv
cmp model/ciatto-nano-intent-0.1.0.tsv /tmp/nano-ia-retrained.tsv
```

Expected predictions in order: `queue_status`, `unknown`. SHA-256 of the released TSV: `b8acb1179b52cc7c39ebaae5497e74f10edb477abb28d9ffbc28086da9a9baaf`.

## Measured evaluation

Public synthetic holdout, 33 inputs distinct from the 54 training inputs after tokenization. No user messages were used. The suite is small and hand-authored, not an independent estimate of real-world performance.

| Language | Correct / total | Accepted and correct / accepted | Unknowns rejected |
|---|---:|---:|---:|
| PT | 11/11 | 6/6 | 5/5 |
| EN | 11/11 | 6/6 | 5/5 |
| ES | 11/11 | 6/6 | 5/5 |
| Total | 33/33 | 18/18 | 15/15 |

Coverage was 18/33 in this test mix. The model can fail on paraphrases, typos, negation, ambiguous mixtures and out-of-domain text that reuses learned words. Do not use these results to infer performance on user traffic or automate consequential actions. Keep this classifier advisory until tested with an independent, larger evaluation.
