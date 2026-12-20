# Julia AI — training data source catalogue

This is a link catalogue. Dataset files are hosted by their maintainers; do not commit large dataset downloads into this Git repository.

## Suggested first-stage sources

| Purpose | Source | Notes |
|---|---|---|
| General text pretraining | [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Very large (listed at about 54.8 TB). Not suitable for downloading wholesale on a small CPU machine. Review ODC-By v1.0 terms and source provenance. Use only a carefully selected, legally reviewed subset if approved. |
| Philippine languages | [PH Pretrain 03](https://huggingface.co/datasets/jpaulpoliquit/ph-pretrain-03) | Filipino/Tagalog-forward and includes other Philippine languages. Its card identifies mixed ODC-By and train-only Common Crawl terms; inspect per-record legal metadata and include only records permitted for the intended use. |
| Philippine languages (broader mix) | [PH Pretrain](https://huggingface.co/datasets/jpaulpoliquit/ph-pretrain) | The card describes a large multilingual Philippine corpus, but warns that the unified release is heavily Cebuano/Waray Wikipedia and includes templated content. Check the current release card, language balance, and terms before use. |
| Philippine English and Taglish | [PhEnText Detoxed](https://huggingface.co/datasets/NLPinas/ph_en_text_detoxed) | Dataset card lists Apache-2.0 and describes Philippine English/Taglish. Read the card and verify the source-material conditions before inclusion. |
| Assistant conversations / instruction examples | [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Dataset card lists Apache-2.0; multilingual human-written assistant conversation trees. Use as a later supervised instruction-tuning source, not as a substitute for broad next-token pretraining. |
| Mathematics | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Dataset card lists MIT. Small, focused grade-school multi-step math set. Better suited to evaluation and carefully designed later instruction training than broad pretraining. |
| Code | [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata) | Access requires accepting dataset terms. The Stack includes repositories with varied original licenses; preserve provenance and comply with original licenses and removal updates. Do not ingest indiscriminately. |

## Additional reference sources

- [Wikimedia dumps](https://dumps.wikimedia.org/) — public wiki dumps; review the applicable project licenses and attribution/share-alike obligations.
- [Stack Exchange data licensing](https://opendata.stackexchange.com/help/licensing) — user contributions have different CC BY-SA versions depending on date; preserve attribution and applicable share-alike terms.
- [The Pile dataset card](https://huggingface.co/datasets/EleutherAI/pile) — useful for studying dataset composition and data-card practices. Do not assume every component has the same license or is cleared for every intended use.

## Data acquisition rules

- Read the dataset card, license, terms, and source-specific restrictions before downloading.
- Prefer sources with explicit, compatible licenses and clear provenance.
- For mixed-license corpora, use only records whose individual metadata permits the planned use. Exclude unclear, restricted, train-only, or non-redistributable records unless the intended use is explicitly permitted.
- Retain original source URL, license identifier, dataset revision, source ID, collection timestamp, and content hash.
- Remove personal data and secrets; deduplicate exact and near-duplicate text.
- Keep evaluation questions out of training data.
- Do not train on user conversations or uploaded personal files unless the user has explicitly approved that exact use.
- Keep a dataset manifest in the repository; keep the actual corpus in separately controlled storage.

## Recommended order

1. Start with a small, reviewed text subset and a small test fixture.
2. Add Philippine-language material after checking record-level license metadata.
3. Add code and math sources only after their distinct terms and data quality are reviewed.
4. Add OASST1 for a separate supervised instruction-tuning phase after base pretraining.
5. Maintain a held-out validation/test set from sources or time periods not used in training.

This list is a curated starting catalogue, not a legal clearance. Re-check all terms at the time of use.
