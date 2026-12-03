# GPT-2 instruction tuning + custom decoding

Group project (Group 37) for **Natural Language Processing**, Faculty of Media,
Bauhaus-Universität Weimar, summer semester 2025 — programming assignment 2.

**Team:** Abenezer Belay, Amina Hussein, Farida Seif

## What we built

1. **Custom decoder from scratch** (`src/decoder.py`) on top of Hugging Face GPT-2 logits:
   greedy, temperature scaling, top-k, top-p (nucleus), ancestral sampling, and combinations.
2. **Instruction fine-tuning** of GPT-2 (`src/finetuning.py`) on the
   [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca) dataset with a custom
   PyTorch training loop (AdamW + linear schedule), three configurations:

   | Config | Epochs | Learning rate | Batch size |
   |---|---|---|---|
   | A | 2 | 5e-5 | 8 |
   | B | 2 | 1e-5 | 16 |
   | C | 2 | 2e-4 | 32 |

3. **Evaluation** (`src/our_runner.py`, `src/helper.py`): perplexity, repetition, lexical
   diversity and Jaccard similarity against reference answers, for every model × decoding strategy.

## Results

Held-out evaluation (`results/evaluation_results_*.txt`):

| Model | Perplexity | Repetition | Diversity | Jaccard |
|---|---|---|---|---|
| GPT-2 (pre-trained) | 15751.41 | 0.678 | 0.229 | 0.124 |
| Fine-tuned A | 1.504 | 0.218 | 0.541 | 0.169 |
| Fine-tuned B | 1.593 | 0.190 | 0.560 | 0.171 |
| Fine-tuned C | 1.353 | 0.204 | 0.553 | 0.164 |

Example — *"What are the three primary colors?"*

- Pre-trained GPT-2 (greedy): "1. Don't eat too much. 2. Don't drink too much. 3. Don't smoke. 4. Don't smoke…"
- Fine-tuned A (temp 1.0, k 40, p 0.8): "The three primary colors are red, blue, and yellow."

Fine-tuning makes the model answer the question in the right format and cuts repetition sharply,
but answers are often fluent and still factually wrong — see the full analysis in
[`report/nlp_ss25_programming2_group_37.pdf`](report/nlp_ss25_programming2_group_37.pdf)
and every model × strategy combination in [`results/master_results.csv`](results/master_results.csv).

## Layout

```
src/       decoder, fine-tuning, evaluation helpers, experiment runner
results/   metrics, per-strategy decoder outputs, full generated outputs, training log
report/    group report (PDF)
```

Built on a course-provided template; model checkpoints are not included.
