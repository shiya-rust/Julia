# Instruction corpus sources and quality policy

## External seed

- Dataset: [Filipino instruction seed — ph-sft-ai-authored-v1](https://huggingface.co/datasets/jpaulpoliquit/ph-sft-ai-authored-v1)
- Dataset identifier: \`jpaulpoliquit/ph-sft-ai-authored-v1\`
- Declared license: Apache-2.0 (verify the dataset card before each redistribution)
- Languages: Filipino/Tagalog and English
- Publisher-reported size: 523 examples; the dataset card describes it as a seed, not a standalone production corpus.
- Provenance: publisher states that examples were AI-authored, then passed its heuristic quality and contamination filters. They are not human-authored answers and are not independently validated by Julia maintainers.
- Importer: \`scripts/import_instruction_corpus.py\`
- Output: \`data/instructions/imported/{train,validation,test}.jsonl\`

The importer keeps only rows with quality bucket \`A\`, contamination verdict \`clean\`, and judge score at least 0.85. It retains the original example ID, language, register, task type, quality score, source URL, and license. Duplicate user/assistant pairs are removed. Publisher-provided splits are preferred. If the source exposes only a train split, a deterministic SHA-256 90/5/5 split is created and recorded in \`import-report.json\`.

For reproducible release builds, pass \`--revision\` with an immutable Hugging Face commit SHA. The default \`main\` is convenient for development but is mutable and must not be treated as a pinned release.

## Julia-authored safety and agent-behavior examples

The existing \`train.jsonl\` and \`validation.jsonl\` files are Julia-specific synthetic examples. They cover tool permission boundaries, confirmation, prompt injection, memory hygiene, clarification, and honest action verification. They must remain labeled \`source: synthetic\`; they are not part of the external dataset and must not be represented as human-authored or externally sourced.

## Quality gates

1. Parse every JSONL row and validate the Julia instruction schema.
2. Require non-empty user and assistant messages, unique IDs, and a known split.
3. Reject exact duplicate prompt/answer pairs.
4. Enforce source provenance, license, language, quality score, and contamination metadata on imported rows.
5. Keep test examples out of training and validation.
6. Review samples manually before a public or production model release. Automated heuristic scores are only a filter, not proof of correctness.
7. Record the dataset revision and generated import report alongside each training run.

## Important limitation

This seed is small and AI-authored. It is useful for bootstrapping and validating the SFT data path, but it does not make a 1M-parameter model broadly capable. Julia still needs a larger, diverse, legally reviewed pretraining corpus and independent evaluation data before any quality claims.
