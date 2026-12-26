# Julia expanded pretraining corpus

The expansion importer streams the Wikimedia Wikipedia 2023-11-01 English
(`20231101.en`) and Filipino (`20231101.tl`) subsets and combines them with
the existing, already separated WikiText-2 train/validation/test files.

## Run

```bash
python -m pip install "datasets>=3,<5" "huggingface_hub>=0.25"
python scripts/expand_wikipedia_corpus.py
```

By default, the importer accepts up to 300,000 articles per language, ignores
very short entries, removes exact normalized duplicates, and assigns each
Wikipedia article deterministically to train/validation/test (90/5/5). Set
`--max-articles-per-language 0` to process every article in the selected
subsets; this is not recommended until the capped run has been checked.

Output:
- `data/expanded/julia-60m/train.txt`
- `data/expanded/julia-60m/validation.txt`
- `data/expanded/julia-60m/test.txt`
- `data/expanded/julia-60m/manifest.json`
- `data/expanded/julia-60m/provenance/*.jsonl` (article title, URL, ID,
  content hash, dataset revision, language, and license information)

The importer resolves the mutable dataset revision once and downloads using
that immutable revision. It does not upload corpus text to GitHub.

## Licensing and attribution

The Wikimedia dataset card identifies the source as Wikimedia dumps and lists
CC BY-SA 3.0 and GFDL. Preserve the generated per-article provenance records
and comply with the applicable attribution and share-alike terms. Review the
source dataset's current terms and applicable local law before redistribution
or commercial use. WikiText-2 is separately identified as CC BY-SA 3.0.

The existing Filipino/English instruction seed is a separate SFT source. Its
publisher describes it as AI-authored and heuristically scored; it must not be
treated as independently human-reviewed. Keep pretraining, instruction
fine-tuning, validation, and test sets separate.

## Important limitation

The current Julia tokenizer is word-level with byte fallback and a vocabulary
of 2,688. This corpus expansion improves text coverage, but it does not solve
tokenizer quality. Do not start long 60M pretraining until the tokenizer and
training pipeline have been upgraded and the corpus manifest/splits reviewed.
