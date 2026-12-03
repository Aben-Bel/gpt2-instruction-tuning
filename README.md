# GPT-2 instruction tuning + custom decoding (NLP project 2, SoSe 2025)

Group project (Group 37) for an NLP course at Bauhaus-Universität Weimar, built on a course template.

- Fine-tunes GPT-2 (Hugging Face `transformers`) on the `tatsu-lab/alpaca` instruction dataset with a custom PyTorch training loop (AdamW + linear schedule).
- Implements a custom decoder from scratch: greedy, temperature scaling, top-k, top-p (nucleus) and ancestral sampling.

**Note:** only the code survived (recovered from an editor cache as a plain Python file); the original notebook outputs, results and checkpoints are not available.
