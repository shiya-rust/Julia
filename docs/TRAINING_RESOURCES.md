# Julia-600M training resources

This is the working resource pack for the agreed from-scratch plan. Read the core Julia/GPU material first; acquire only small, reviewed dataset samples until the pipeline and licenses are verified.

## 1. Julia model and training stack

| Resource | Use |
|---|---|
| [Flux.jl documentation](https://fluxml.ai/Flux.jl/stable/) | Julia model composition, gradients, training loops, examples. Its examples include GPT-2 pretraining. |
| [Flux training API](https://fluxml.ai/Flux.jl/stable/reference/training/reference/) | Current training API and optimizer setup. |
| [Optimisers.jl documentation](https://fluxml.ai/Optimisers.jl/stable/) | Adam/AdamW and explicit optimizer state/update behavior. |
| [CUDA.jl documentation](https://cuda.juliagpu.org/stable/) | NVIDIA GPU arrays and Julia GPU programming. |
| [CUDA.jl introduction](https://cuda.juliagpu.org/stable/tutorials/introduction/) | First GPU programming exercises. |
| [CUDA.jl overview](https://cuda.juliagpu.org/stable/usage/overview/) | CuArray, custom kernels, and lower-level CUDA interfaces. |
| [JuliaGPU learning hub](https://juliagpu.org/learn/) | Workshops and GPU learning materials. |
| [Hugging Face Datasets streaming guide](https://huggingface.co/docs/datasets/main/en/stream) | Reference for streaming very large corpora without downloading everything. Use it only as a data-ingestion aid; the model and training loop remain Julia-first. |

**Recommended minimal Julia stack:** Flux.jl + CUDA.jl. Use Optimisers.jl directly if the training loop needs explicit optimizer-state control. Add packages only when a real requirement appears. Flux's own ecosystem already integrates with Optimisers.

## 2. Concepts to learn in order

1. Tensors, matrix multiplication, broadcasting, and Float32/Float16/BFloat16.
2. Automatic differentiation and gradient checking.
3. Embeddings, causal masks, scaled dot-product attention, and multi-head attention.
4. Transformer residual paths, normalization, and feed-forward/MLP blocks.
5. Next-token prediction and cross-entropy loss.
6. AdamW, learning-rate warmup/decay, gradient clipping, and weight decay.
7. Tokenization, packed sequences, padding, and train/validation/test separation.
8. GPU memory accounting, activation checkpointing, mixed precision, and throughput measurement.
9. Checkpointing/resume, experiment manifests, and held-out evaluation.

Do not start with a 600M training run. First make a tiny model overfit a tiny dataset, verify gradients and checkpoint reload, then scale the same tested implementation.

## 3. Dataset resources and intended use

| Dataset/source | Best role | Important conditions |
|---|---|---|
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Candidate English pretraining source | Dataset card lists ODC-By 1.0 and describes Common Crawl-derived web text. It is enormous (listed at 54.8 TB). Do not download wholesale. Review attribution obligations and source-material risks; a dataset license is not a blanket guarantee that every underlying page is unrestricted. |
| [Wikimedia dumps](https://dumps.wikimedia.org/) | Encyclopedic knowledge-style text | Review the license for each Wikimedia project and preserve attribution/share-alike obligations. |
| [Project Gutenberg](https://www.gutenberg.org/) | Small public-domain literature sample | Check the individual ebook's copyright/license and territorial restrictions. Do not assume every book on the site is public domain everywhere. |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Later instruction-tuning experiments | Dataset card lists Apache-2.0. Keep this separate from base next-token pretraining and inspect the card/version before use. |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Math evaluation and carefully selected later instruction tuning | Dataset card lists MIT. It is a small task dataset, not a broad language-pretraining corpus. |
| [PH Pretrain 03](https://huggingface.co/datasets/jpaulpoliquit/ph-pretrain-03) | Possible Filipino/Philippine-language material | Mixed source terms are reported. Include only records whose metadata permits the intended training use; exclude train-only or unclear records. |
| [PhEnText Detoxed](https://huggingface.co/datasets/NLPinas/ph_en_text_detoxed) | Possible Philippine English/Taglish evaluation or later tuning | Inspect the current card, data origins, license, and intended-use conditions before use. |
| [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) | Possible code data in a future code-focused phase | Has separate terms and Software Heritage/INRIA conditions for bulk use. Do not use until those conditions and original repository licenses are reviewed. |

Start with a modest, manually reviewed sample of clearly permitted text. Build a manifest before downloading a larger subset. The source catalogue in `docs/DATA_SOURCES.md` has additional provenance guidance.

## 4. Data preparation requirements

For every source, record:
- source URL, publisher, dataset name and exact revision;
- license and terms URL, including any record-level license metadata;
- source/document ID and collection date;
- content hash and preprocessing version;
- language and quality labels where available.

Then:
1. Remove malformed records, secrets, and unnecessary personal information.
2. Normalize Unicode and whitespace.
3. Deduplicate exact and near-duplicate documents.
4. Filter boilerplate, navigation, spam, and low-quality text.
5. Split by source/document into train, validation, and test before token chunking.
6. Keep evaluation data out of training.
7. Store corpus shards and checkpoints outside Git; commit only manifests and tiny fixtures.

Do not train on private chats or uploaded personal files unless the exact data and purpose have been explicitly approved.

## 5. Model roadmap and gates

| Stage | Approx. parameters | Required gate before moving on |
|---|---:|---|
| Tiny prototype | under 10M | Forward/backward works; tiny-set overfit; save/reload passes. |
| 600M | about 592M with proposed dimensions | Stable training, held-out validation, resumable checkpoint, measured GPU memory and throughput. |
| 1B | about 1.01B | Expansion method or independent training is validated; no regression in core tests. |
| 1.5B | about 1.52B | Same gates plus new hardware/budget review. |
| 2B | about 1.98B | Full evaluation and release review; compute and storage plan approved. |

The proposed shapes are recorded in `docs/MODEL_STRATEGY.md`. Growing the parameter count is not a simple config change. Weight expansion must be prototyped on tiny models and compared with training the larger model from scratch. If transfer is not reliable, use a separate larger-model run.

## 6. Evaluation pack

Maintain a fixed, held-out evaluation set with:
- language modeling loss/perplexity on clean, source-separated text;
- instruction-following checks after instruction tuning;
- English and Filipino/Taglish checks if those are training goals;
- basic math and reasoning tasks;
- coding tasks only after code data and licenses are reviewed;
- hallucination/uncertainty checks;
- prompt-injection and untrusted-document tests;
- privacy and memorization spot checks.

Track every run: config hash, code commit, dataset manifest hash, tokenizer version, random seed, step count, tokens seen, train/validation loss, tokens/sec, peak GPU/host memory, checkpoint hash, and notes.

## 7. What is not included yet

This resource pack is not a completed training implementation or a downloaded corpus. The repository still needs the Julia Transformer, tokenizer pipeline, data loader, training loop, checkpoint/resume implementation, and automated tests. Do not start a long or paid run until the tiny-model tests pass.
