# LLM From Scratch

This project is different from the attention mechanism repo on my GitHub. That one focused on isolated model architecture components — MultiHeadAttention, FeedForward, PositionalEncoding, EncoderLayer — with no data or training around them. This one is the full thing: building a complete LLM in raw PyTorch, from raw text to a trained model that generates text. Components first, full system second.

## Roadmap

- [x] Data loading and tokenization
- [x] Vocabulary and token IDs (special tokens, BPE)
- [x] Data sampling with sliding window
- [x] Token + positional embeddings
- [x] Causal multi-head attention
- [x] Full GPT architecture
- [x] Pretraining loop (train/val loss, loss plot, temperature + top-k sampling)
- [x] Loading OpenAI's pretrained GPT-2 weights
- [ ] Fine-tuning for classification (SMS spam) — in progress: data downloaded, balancing and train/val/test split being built
- [ ] Instruction fine-tuning
- [ ] Alignment (DPO/RLHF, beyond the book)

## Files

### Data and tokenization
- `corpus.py` — downloads "The Verdict" (~20k chars) once, exposes `raw_text` for every other file
- `vocabulary.py` — hand-built regex word-level tokenizer (`SimpleTokenizerV2`) with `<|unk|>` and `<|endoftext|>`, encode/decode both ways
- `tokenizer.py` — GPT-2 BPE tokenizer via tiktoken, shared by the rest of the project
- `bpetokenizer.py` — BPE demo of the input → next-token pairs the model learns from
- `loadfile.py` — character and token counts for the training text
- `dataset1.py` — `GPTDatasetV1` sliding window over token IDs + `create_dataloader_v1`, producing input/target pairs
- `embeddings.py` — token embeddings + learned positional embeddings, output shape `(batch, context, 256)`

### Attention
- `selfattention.py` — simple self-attention with trainable weights (`SelfAttention_v1`)
- `maskedattention.py` — single-head causal attention with a mask and dropout (`CausalAttention`)
- `MultiHeadAttentionWrapper.py` — efficient multi-head causal attention (`MultiHeadAttention`) with split heads and an output projection

### GPT architecture
- `gptconfig.py` — `GPT_CONFIG_124M` (768-dim, 12 heads, 12 layers, context 256)
- `gelu.py` — GELU activation (tanh approximation)
- `feedforward.py` — the 4× expand/contract feed-forward network
- `layernorm.py` — layer normalization with learnable scale and shift
- `exampledeepneuralnetwork.py` + `printgradients.py` — small network showing why shortcut connections stop gradients vanishing
- `transformerblock.py` — pre-norm transformer block: attention + feed-forward, each with a shortcut
- `gptmodel.py` — the full `GPTModel`: embeddings → transformer blocks → final norm → output head

### Generation and training
- `gpttextgeneration.py` — builds an untrained model in eval mode for generation demos
- `generatetext.py` — `generate_text_simple` with greedy, temperature and top-k sampling
- `texttotoken.py` — text ↔ token ID tensor helpers
- `traindata.py` — 90/10 train/val split of "The Verdict" into dataloaders
- `calculateloss.py` — cross-entropy loss per batch and averaged over a loader
- `trainmodel.py` — `train_model_simple` training loop with periodic evaluation and sample generation
- `plotloss.py` — trains and plots train/val loss against epochs and tokens seen

### Pretrained GPT-2 weights
- `gpt_download.py` — downloader for OpenAI's GPT-2 checkpoints (from Sebastian Raschka's repo, Apache 2.0)
- `download_and_load.py` — fetches the 124M model into `gpt2c/` (gitignored)
- `loadweights.py` — maps the TensorFlow checkpoint tensors onto `GPTModel`

### Classification fine-tuning (in progress)
- `datasetfinetuning.py` — downloads the UCI SMS Spam Collection into `sms_spam_collection/` and loads it with pandas
- `balanceddataset.py` — undersamples "ham" to match the "spam" count (still needs `import pandas as pd` and a loaded `df` before it runs)
- `randomsplit.py` — shuffles and splits the balanced data 70/10/20 into train/validation/test

## Why two tokenizers

Built the word-level one by hand first to hit its limits directly: vocabulary bloat (every word form is its own token) and unknown words needing `<|unk|>`. BPE solves both by splitting rare words into known pieces, so nothing is ever unknown. The hand-built one stays in the repo as the reason the second one exists.

Trade-off of the regex version: whitespace gets stripped, so the original text can't be rebuilt exactly. Fine for training.

## Why raw PyTorch

No Hugging Face abstractions. The point is understanding, not delivery speed. The model will be weak — that's fine, the model is the byproduct.

## Notes

- Variable names are verbose on purpose (`embedding_dim`, not `d_model`)
- Windows + PowerShell, venv via `uv`, CPU is enough until pretraining
- Loading GPT-2 weights needs `tensorflow`, `requests` and `tqdm` on top of `torch` and `tiktoken`; fine-tuning needs `pandas`
