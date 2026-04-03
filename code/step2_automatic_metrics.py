"""
Step 2: Compute Automatic Evaluation Metrics for Machine Translation
=====================================================================
Requirements:
    pip install sacrebleu bert-score nltk pandas

Metrics:
  - BLEU (sacrebleu)
  - chrF (sacrebleu)
  - TER (sacrebleu)
  - METEOR (nltk)
  - BERTScore (bert-base-multilingual-cased)
"""

import json
import os

# ─── Model & Data Cache ───
CACHE_DIR = "/scratch/ishaan.karan"
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_DIR, "transformers")

import pandas as pd
import numpy as np
import sacrebleu
from bert_score import score as bert_score_fn
import nltk

nltk.download("wordnet", quiet=True, download_dir=os.path.join(CACHE_DIR, "nltk_data"))
nltk.download("omw-1.4", quiet=True, download_dir=os.path.join(CACHE_DIR, "nltk_data"))
nltk.download("punkt", quiet=True, download_dir=os.path.join(CACHE_DIR, "nltk_data"))
nltk.download("punkt_tab", quiet=True, download_dir=os.path.join(CACHE_DIR, "nltk_data"))
nltk.data.path.insert(0, os.path.join(CACHE_DIR, "nltk_data"))
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize

OUTPUT_DIR = "outputs"

# ─── 1. Load Data ───
print("Loading translations and references...")
with open(os.path.join(OUTPUT_DIR, "translations.json"), encoding="utf-8") as f:
    translations = json.load(f)

with open(os.path.join(OUTPUT_DIR, "source_sentences.json"), encoding="utf-8") as f:
    sources = json.load(f)

ref_lookup = {s["sentence_id"]: s["reference_hi"] for s in sources}

# ─── 2. Compute Sentence-Level BLEU ───
print("\nComputing BLEU scores...")
for item in translations:
    ref = ref_lookup[item["sentence_id"]]
    hyp = item["translation_hi"]
    bleu = sacrebleu.sentence_bleu(hyp, [ref])
    item["bleu"] = round(bleu.score, 2)
print(f"  BLEU computed for {len(translations)} translations.")

# ─── 3. Compute chrF ───
print("\nComputing chrF scores...")
for item in translations:
    ref = ref_lookup[item["sentence_id"]]
    hyp = item["translation_hi"]
    chrf = sacrebleu.sentence_chrf(hyp, [ref])
    item["chrf"] = round(chrf.score, 2)
print(f"  chrF computed for {len(translations)} translations.")

# ─── 4. Compute TER ───
print("\nComputing TER scores...")
for item in translations:
    ref = ref_lookup[item["sentence_id"]]
    hyp = item["translation_hi"]
    ter = sacrebleu.sentence_ter(hyp, [ref])
    item["ter"] = round(ter.score, 2)
print(f"  TER computed for {len(translations)} translations.")

# ─── 5. Compute METEOR ───
print("\nComputing METEOR scores...")
for item in translations:
    ref = ref_lookup[item["sentence_id"]]
    ref_tokens = word_tokenize(ref)
    hyp_tokens = word_tokenize(item["translation_hi"])
    item["meteor"] = round(meteor_score([ref_tokens], hyp_tokens), 4)
print(f"  METEOR computed for {len(translations)} translations.")

# ─── 6. Compute BERTScore ───
print("\nComputing BERTScore (multilingual, may take a few minutes)...")
candidates = [item["translation_hi"] for item in translations]
references = [ref_lookup[item["sentence_id"]] for item in translations]

P, R, F1 = bert_score_fn(
    candidates, references,
    lang="hi",
    model_type="bert-base-multilingual-cased",
    verbose=True, batch_size=16,
)

for i, item in enumerate(translations):
    item["bertscore_p"] = round(P[i].item(), 4)
    item["bertscore_r"] = round(R[i].item(), 4)
    item["bertscore_f1"] = round(F1[i].item(), 4)
print(f"  BERTScore computed for {len(translations)} translations.")

# ─── 7. Corpus-Level Scores ───
print("\n" + "=" * 60)
print("CORPUS-LEVEL SCORES BY MODEL")
print("=" * 60)

models = sorted(set(t["model"] for t in translations))
for m in models:
    mt = [t for t in translations if t["model"] == m]
    hyps = [t["translation_hi"] for t in mt]
    refs = [ref_lookup[t["sentence_id"]] for t in mt]
    print(f"\n  {m}:")
    print(f"    Corpus BLEU:  {sacrebleu.corpus_bleu(hyps, [refs]).score:.2f}")
    print(f"    Corpus chrF:  {sacrebleu.corpus_chrf(hyps, [refs]).score:.2f}")
    print(f"    Corpus TER:   {sacrebleu.corpus_ter(hyps, [refs]).score:.2f}")

# ─── 8. Save Results ───
df = pd.DataFrame(translations)
metrics = ["bleu", "chrf", "ter", "meteor", "bertscore_f1"]

df.to_csv(os.path.join(OUTPUT_DIR, "automatic_scores.csv"), index=False, encoding="utf-8")
agg = df.groupby("model")[metrics].mean().round(4)
agg.to_csv(os.path.join(OUTPUT_DIR, "automatic_scores_by_model.csv"))

print("\n" + "=" * 60)
print("MODEL-LEVEL AVERAGES (sentence-level)")
print("=" * 60)
print(agg.to_string())

with open(os.path.join(OUTPUT_DIR, "automatic_scores.json"), "w", encoding="utf-8") as f:
    json.dump(translations, f, indent=2, ensure_ascii=False)

print("\nDone! All automatic evaluation metrics computed.")
