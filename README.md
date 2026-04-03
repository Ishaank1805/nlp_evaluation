# Human vs. Automatic Evaluation in NLP
## English → Hindi Machine Translation

This project examines how well automatic MT metrics align with human judgment for English-to-Hindi translation. We translated 15 sentences from the WMT14 test set using 4 models, had 5 human evaluators rate the outputs, computed 5 automatic metrics, and analyzed the correlations between them.

---

### Task
Machine Translation (English → Hindi)

### Dataset
15 sentences randomly sampled from [WMT14 Hindi-English test set](https://huggingface.co/datasets/wmt14)

### Models
| Model | Parameters | Type |
|-------|-----------|------|
| OPUS-MT | 78M | Marian NMT, OPUS parallel data |
| NLLB-200 | 600M | Meta, 200-language multilingual |
| mBART-50 | 611M | Meta, 50-language denoising pre-training |
| M2M-100 | 418M | Meta, many-to-many 100 languages |

### Human Evaluation
- 5 evaluators, bilingual in English and Hindi
- 60 translations each (15 sentences × 4 models)
- Rated on: **Fluency**, **Adequacy**, **Terminology** (1-5 Likert scale)
- Inter-annotator agreement: Krippendorff's α = 0.89–0.91

### Automatic Metrics
BLEU, chrF, TER, METEOR, BERTScore (multilingual BERT)

---

## Project Structure

```
submission/
├── report.pdf                          # Final report
├── report.tex                          # LaTeX source
│
├── code/
│   ├── step1_generate_translations.py  # Translate using 4 models
│   ├── step2_automatic_metrics.py      # Compute BLEU, chrF, TER, METEOR, BERTScore
│   ├── step3_human_evaluation.py       # Generate/process annotation sheets
│   ├── step4_correlation_analysis.py   # Pearson & Spearman correlations + plots
│   └── run_pipeline.sh                 # Runs all steps in sequence
│
├── data/
│   ├── source_sentences.json           # 15 English sentences + Hindi references
│   └── translations.csv                # 60 model translations
│
├── human_eval/
│   ├── evaluator_1_annotations.xlsx
│   ├── evaluator_2_annotations.xlsx
│   ├── evaluator_3_annotations.xlsx
│   ├── evaluator_4_annotations.xlsx
│   └── evaluator_5_annotations.xlsx
│
└── results/
    ├── automatic_scores.csv            # Per-sentence metric scores
    ├── automatic_scores_by_model.csv   # Model-averaged metric scores
    ├── human_scores_raw.csv            # All 300 individual ratings
    ├── human_scores_by_model.csv       # Model-averaged human scores
    ├── human_scores_per_summary.csv    # Per-sentence averaged human scores
    ├── system_level_correlations.csv   # Pearson (system-level)
    ├── summary_level_correlations.csv  # Spearman (sentence-level)
    ├── correlation_heatmaps.png        # Heatmap visualization
    └── scatter_grid.png                # Scatter plot grid
```

---

## How to Reproduce

### Requirements
```
conda activate pyg
pip install transformers torch datasets sentencepiece sacrebleu bert-score nltk openpyxl pandas scipy matplotlib seaborn
```

### Run
```bash
# Full pipeline
chmod +x code/run_pipeline.sh
./code/run_pipeline.sh

# Or step by step
python code/step1_generate_translations.py      # ~3 min on GPU
python code/step2_automatic_metrics.py           # ~2 min
python code/step3_human_evaluation.py generate   # creates annotation sheets
# (distribute to evaluators, collect back)
python code/step3_human_evaluation.py process    # computes agreement + averages
python code/step4_correlation_analysis.py        # correlations + plots
```

### Compile Report
```bash
# place correlation_heatmaps.png and scatter_grid.png in results/
pdflatex report.tex
```

---

## Key Findings

- **All 5 metrics** correctly rank the 4 models (system-level Pearson r > 0.93)
- **BERTScore** best predicts fluency at sentence level (ρ = 0.700)
- **TER** best predicts adequacy (ρ = −0.638)
- **Terminology** is hardest for all metrics (ρ = 0.34–0.53)
- **chrF outperforms BLEU** for Hindi — character-level matching handles morphology better
- Large gap between system-level and sentence-level correlations — metrics rank models well but struggle with individual translations
