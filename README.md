# Attention Masking and Human Reading Times

Code for evaluating how masking attention to specific linguistic word categories in autoregressive Transformer language models affects human reading-time prediction on the Natural Stories corpus.

## Setup

**Python (3.10+)**

```bash
pip install -r requirements.txt
```

**Julia (1.10+)**

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Place the Natural Stories corpus (`words.tsv`, `naturalstories_RTS/processed_RTs.tsv`, `parses/ud/stories-aligned.conllx`) under `data/naturalstories/` and Brysbaert et al. (2014) concreteness norms at `data/brysbaert_concreteness.csv`.

## Repository Structure

```
.
├── src/
│   ├── data/          # Frequency lookup, linguistic feature extraction, RT preprocessing
│   └── models/        # 4D causal attention masking engine and model loader
├── scripts/           # Data preparation, surprisal extraction, Julia LMM evaluation, and plotting
├── figures/           # Generated paper figures (PDF and PNG)
├── requirements.txt   # Python dependencies
└── Project.toml       # Julia dependencies
```

## Usage

```bash
# 1. Prepare frequencies, linguistic features, and exploratory/held-out RT splits
python scripts/compute_frequencies.py
python scripts/extract_word_features.py
python scripts/prepare_data.py

# 2. Extract unmasked and category-masked surprisals across models
python scripts/extract_range_of_models.py --device cuda

# 3. Fit held-out Linear Mixed-Effects Models (MixedModels.jl)
python scripts/run_heldout_experiment.py

# 4. Optional follow-up analyses and figures
python scripts/run_compound_experiment.py
python scripts/analyze_ppl_dll_correlation.py
python scripts/generate_paper_figures.py
```

## License

MIT — see [LICENSE](LICENSE).
