"""
Step 1: Generate English → Hindi Translations from 4 Models
=============================================================
Requirements:
    pip install transformers torch datasets sentencepiece protobuf

Models:
  1. Helsinki-NLP/opus-mt-en-hi  (OPUS-MT)
  2. facebook/nllb-200-distilled-600M (NLLB)
  3. facebook/mbart-large-50-many-to-many-mmt (mBART-50)
  4. facebook/m2m100_418M (M2M-100)

Dataset: FLORES-200 devtest (English → Hindi) or WMT14 hi-en
"""

import os
import json
import csv
import random
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    MBartForConditionalGeneration,
    MBart50TokenizerFast,
    M2M100ForConditionalGeneration,
    M2M100Tokenizer,
)

# ─── Configuration ───
NUM_SENTENCES = 15
SEED = 42
MAX_INPUT_LENGTH = 256
MAX_OUTPUT_LENGTH = 256
BEAM_WIDTH = 5
OUTPUT_DIR = "outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Model & Dataset Cache ───
CACHE_DIR = "/scratch/ishaan.karan"
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_DIR, "transformers")
os.environ["HF_DATASETS_CACHE"] = os.path.join(CACHE_DIR, "datasets")

random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 1. Load Source Sentences ───
# Using a curated set of English sentences covering various domains.
# In practice, replace this with FLORES-200 devtest or WMT test set.
# To load FLORES: datasets.load_dataset("facebook/flores", "eng_Latn-hin_Deva", split="devtest")

print("=" * 60)
print("Loading source sentences...")
print("=" * 60)

try:
    from datasets import load_dataset
    ds = load_dataset("wmt14", "hi-en", split="test", cache_dir=os.path.join(CACHE_DIR, "datasets"))
    indices = random.sample(range(len(ds)), min(NUM_SENTENCES, len(ds)))
    source_data = []
    for i, idx in enumerate(indices):
        item = ds[idx]["translation"]
        source_data.append({
            "sentence_id": i,
            "source_en": item["en"],
            "reference_hi": item["hi"],
        })
    print(f"Loaded {len(source_data)} sentences from WMT14 hi-en test set.")
except Exception as e:
    print(f"Could not load WMT14 dataset: {e}")
    print("Falling back to built-in sample sentences...")

    # Fallback: curated English sentences with Hindi references
    SAMPLE_SENTENCES = [
        {"en": "The Prime Minister addressed the nation on Independence Day.", "hi": "\u092A\u094D\u0930\u0927\u093E\u0928\u092E\u0902\u0924\u094D\u0930\u0940 \u0928\u0947 \u0938\u094D\u0935\u0924\u0902\u0924\u094D\u0930\u0924\u093E \u0926\u093F\u0935\u0938 \u092A\u0930 \u0930\u093E\u0937\u094D\u091F\u094D\u0930 \u0915\u094B \u0938\u0902\u092C\u094B\u0927\u093F\u0924 \u0915\u093F\u092F\u093E\u0964"},
        {"en": "Scientists have discovered a new species of frog in the Western Ghats.", "hi": "\u0935\u0948\u091C\u094D\u091E\u093E\u0928\u093F\u0915\u094B\u0902 \u0928\u0947 \u092A\u0936\u094D\u091A\u093F\u092E\u0940 \u0918\u093E\u091F \u092E\u0947\u0902 \u092E\u0947\u0902\u0922\u0915 \u0915\u0940 \u090F\u0915 \u0928\u0908 \u092A\u094D\u0930\u091C\u093E\u0924\u093F \u0915\u0940 \u0916\u094B\u091C \u0915\u0940 \u0939\u0948\u0964"},
        {"en": "The stock market experienced significant volatility this week.", "hi": "\u0907\u0938 \u0938\u092A\u094D\u0924\u093E\u0939 \u0936\u0947\u092F\u0930 \u092C\u093E\u091C\u093E\u0930 \u092E\u0947\u0902 \u0915\u093E\u092B\u0940 \u0909\u0924\u093E\u0930-\u091A\u0922\u093C\u093E\u0935 \u0926\u0947\u0916\u093E \u0917\u092F\u093E\u0964"},
        {"en": "Doctors recommend at least thirty minutes of exercise every day.", "hi": "\u0921\u0949\u0915\u094D\u091F\u0930 \u0939\u0930 \u0926\u093F\u0928 \u0915\u092E \u0938\u0947 \u0915\u092E \u0924\u0940\u0938 \u092E\u093F\u0928\u091F \u0935\u094D\u092F\u093E\u092F\u093E\u092E \u0915\u0930\u0928\u0947 \u0915\u0940 \u0938\u0932\u093E\u0939 \u0926\u0947\u0924\u0947 \u0939\u0948\u0902\u0964"},
        {"en": "The new education policy focuses on skill development and critical thinking.", "hi": "\u0928\u0908 \u0936\u093F\u0915\u094D\u0937\u093E \u0928\u0940\u0924\u093F \u0915\u094C\u0936\u0932 \u0935\u093F\u0915\u093E\u0938 \u0914\u0930 \u0906\u0932\u094B\u091A\u0928\u093E\u0924\u094D\u092E\u0915 \u0938\u094B\u091A \u092A\u0930 \u0915\u0947\u0902\u0926\u094D\u0930\u093F\u0924 \u0939\u0948\u0964"},
        {"en": "Heavy rainfall caused flooding in several parts of the city.", "hi": "\u092D\u093E\u0930\u0940 \u092C\u093E\u0930\u093F\u0936 \u0938\u0947 \u0936\u0939\u0930 \u0915\u0947 \u0915\u0908 \u0939\u093F\u0938\u094D\u0938\u094B\u0902 \u092E\u0947\u0902 \u092C\u093E\u0922\u093C \u0906 \u0917\u0908\u0964"},
        {"en": "The train was delayed by two hours due to technical issues.", "hi": "\u0924\u0915\u0928\u0940\u0915\u0940 \u0938\u092E\u0938\u094D\u092F\u093E\u0913\u0902 \u0915\u0947 \u0915\u093E\u0930\u0923 \u091F\u094D\u0930\u0947\u0928 \u0926\u094B \u0918\u0902\u091F\u0947 \u0926\u0947\u0930\u0940 \u0938\u0947 \u091A\u0932\u0940\u0964"},
        {"en": "The festival of Diwali brings joy and happiness to millions of people.", "hi": "\u0926\u0940\u0935\u093E\u0932\u0940 \u0915\u093E \u0924\u094D\u092F\u094B\u0939\u093E\u0930 \u0932\u093E\u0916\u094B\u0902 \u0932\u094B\u0917\u094B\u0902 \u0915\u0947 \u0932\u093F\u090F \u0916\u0941\u0936\u0940 \u0914\u0930 \u0906\u0928\u0902\u0926 \u0932\u093E\u0924\u093E \u0939\u0948\u0964"},
        {"en": "Renewable energy sources are becoming increasingly important for sustainable development.", "hi": "\u0928\u0935\u0940\u0915\u0930\u0923\u0940\u092F \u090A\u0930\u094D\u091C\u093E \u0938\u094D\u0930\u094B\u0924 \u0938\u0924\u0924 \u0935\u093F\u0915\u093E\u0938 \u0915\u0947 \u0932\u093F\u090F \u0924\u0947\u091C\u0940 \u0938\u0947 \u092E\u0939\u0924\u094D\u0935\u092A\u0942\u0930\u094D\u0923 \u0939\u094B\u0924\u0947 \u091C\u093E \u0930\u0939\u0947 \u0939\u0948\u0902\u0964"},
        {"en": "The Supreme Court delivered a landmark judgment on privacy rights.", "hi": "\u0938\u0930\u094D\u0935\u094B\u091A\u094D\u091A \u0928\u094D\u092F\u093E\u092F\u093E\u0932\u092F \u0928\u0947 \u0928\u093F\u091C\u0924\u093E \u0915\u0947 \u0905\u0927\u093F\u0915\u093E\u0930 \u092A\u0930 \u090F\u0915 \u0910\u0924\u093F\u0939\u093E\u0938\u093F\u0915 \u092B\u0948\u0938\u0932\u093E \u0938\u0941\u0928\u093E\u092F\u093E\u0964"},
        {"en": "Yoga and meditation have been practiced in India for thousands of years.", "hi": "\u092D\u093E\u0930\u0924 \u092E\u0947\u0902 \u092F\u094B\u0917 \u0914\u0930 \u0927\u094D\u092F\u093E\u0928 \u0915\u093E \u0905\u092D\u094D\u092F\u093E\u0938 \u0939\u091C\u093E\u0930\u094B\u0902 \u0935\u0930\u094D\u0937\u094B\u0902 \u0938\u0947 \u0915\u093F\u092F\u093E \u091C\u093E\u0924\u093E \u0930\u0939\u093E \u0939\u0948\u0964"},
        {"en": "The children played happily in the park until sunset.", "hi": "\u092C\u091A\u094D\u091A\u0947 \u0938\u0942\u0930\u094D\u092F\u093E\u0938\u094D\u0924 \u0924\u0915 \u092A\u093E\u0930\u094D\u0915 \u092E\u0947\u0902 \u0916\u0941\u0936\u0940-\u0916\u0941\u0936\u0940 \u0916\u0947\u0932\u0924\u0947 \u0930\u0939\u0947\u0964"},
        {"en": "India is the world's largest producer of milk.", "hi": "\u092D\u093E\u0930\u0924 \u0926\u0941\u0928\u093F\u092F\u093E \u0915\u093E \u0938\u092C\u0938\u0947 \u092C\u0921\u093C\u093E \u0926\u0942\u0927 \u0909\u0924\u094D\u092A\u093E\u0926\u0915 \u0939\u0948\u0964"},
        {"en": "Artificial intelligence is transforming the healthcare industry.", "hi": "\u0915\u0943\u0924\u094D\u0930\u093F\u092E \u092C\u0941\u0926\u094D\u0927\u093F\u092E\u0924\u094D\u0924\u093E \u0938\u094D\u0935\u093E\u0938\u094D\u0925\u094D\u092F \u0938\u0947\u0935\u093E \u0909\u0926\u094D\u092F\u094B\u0917 \u0915\u094B \u092C\u0926\u0932 \u0930\u0939\u0940 \u0939\u0948\u0964"},
        {"en": "The farmer harvested wheat from his fields early in the morning.", "hi": "\u0915\u093F\u0938\u093E\u0928 \u0928\u0947 \u0938\u0941\u092C\u0939 \u0938\u0935\u0947\u0930\u0947 \u0905\u092A\u0928\u0947 \u0916\u0947\u0924\u094B\u0902 \u0938\u0947 \u0917\u0947\u0939\u0942\u0901 \u0915\u0940 \u092B\u0938\u0932 \u0915\u093E\u091F\u0940\u0964"},
        {"en": "Online education has become more accessible during the pandemic.", "hi": "\u092E\u0939\u093E\u092E\u093E\u0930\u0940 \u0915\u0947 \u0926\u094C\u0930\u093E\u0928 \u0911\u0928\u0932\u093E\u0907\u0928 \u0936\u093F\u0915\u094D\u0937\u093E \u0905\u0927\u093F\u0915 \u0938\u0941\u0932\u092D \u0939\u094B \u0917\u0908 \u0939\u0948\u0964"},
        {"en": "The river Ganges is considered sacred by millions of Hindus.", "hi": "\u0917\u0902\u0917\u093E \u0928\u0926\u0940 \u0915\u094B \u0915\u0930\u094B\u0921\u093C\u094B\u0902 \u0939\u093F\u0902\u0926\u0941\u0913\u0902 \u0926\u094D\u0935\u093E\u0930\u093E \u092A\u0935\u093F\u0924\u094D\u0930 \u092E\u093E\u0928\u093E \u091C\u093E\u0924\u093E \u0939\u0948\u0964"},
        {"en": "The government announced a new policy to promote electric vehicles.", "hi": "\u0938\u0930\u0915\u093E\u0930 \u0928\u0947 \u0907\u0932\u0947\u0915\u094D\u091F\u094D\u0930\u093F\u0915 \u0935\u093E\u0939\u0928\u094B\u0902 \u0915\u094B \u092C\u0922\u093C\u093E\u0935\u093E \u0926\u0947\u0928\u0947 \u0915\u0947 \u0932\u093F\u090F \u0928\u0908 \u0928\u0940\u0924\u093F \u0915\u0940 \u0918\u094B\u0937\u0923\u093E \u0915\u0940\u0964"},
        {"en": "Cricket is the most popular sport in India.", "hi": "\u0915\u094D\u0930\u093F\u0915\u0947\u091F \u092D\u093E\u0930\u0924 \u092E\u0947\u0902 \u0938\u092C\u0938\u0947 \u0932\u094B\u0915\u092A\u094D\u0930\u093F\u092F \u0916\u0947\u0932 \u0939\u0948\u0964"},
        {"en": "The museum exhibits rare artifacts from the Mughal era.", "hi": "\u0938\u0902\u0917\u094D\u0930\u0939\u093E\u0932\u092F \u092E\u0947\u0902 \u092E\u0941\u0917\u0932 \u0915\u093E\u0932 \u0915\u0940 \u0926\u0941\u0930\u094D\u0932\u092D \u0915\u0932\u093E\u0915\u0943\u0924\u093F\u092F\u093E\u0901 \u092A\u094D\u0930\u0926\u0930\u094D\u0936\u093F\u0924 \u0939\u0948\u0902\u0964"},
        {"en": "Space exploration requires significant investment and international cooperation.", "hi": "\u0905\u0902\u0924\u0930\u093F\u0915\u094D\u0937 \u0905\u0928\u094D\u0935\u0947\u0937\u0923 \u0915\u0947 \u0932\u093F\u090F \u092E\u0939\u0924\u094D\u0935\u092A\u0942\u0930\u094D\u0923 \u0928\u093F\u0935\u0947\u0936 \u0914\u0930 \u0905\u0902\u0924\u0930\u0930\u093E\u0937\u094D\u091F\u094D\u0930\u0940\u092F \u0938\u0939\u092F\u094B\u0917 \u0915\u0940 \u0906\u0935\u0936\u094D\u092F\u0915\u0924\u093E \u0939\u094B\u0924\u0940 \u0939\u0948\u0964"},
        {"en": "She received the national award for her contribution to literature.", "hi": "\u0909\u0928\u094D\u0939\u0947\u0902 \u0938\u093E\u0939\u093F\u0924\u094D\u092F \u092E\u0947\u0902 \u092F\u094B\u0917\u0926\u093E\u0928 \u0915\u0947 \u0932\u093F\u090F \u0930\u093E\u0937\u094D\u091F\u094D\u0930\u0940\u092F \u092A\u0941\u0930\u0938\u094D\u0915\u093E\u0930 \u092E\u093F\u0932\u093E\u0964"},
        {"en": "The bridge connecting the two cities was inaugurated last month.", "hi": "\u0926\u094B\u0928\u094B\u0902 \u0936\u0939\u0930\u094B\u0902 \u0915\u094B \u091C\u094B\u0921\u093C\u0928\u0947 \u0935\u093E\u0932\u0947 \u092A\u0941\u0932 \u0915\u093E \u0909\u0926\u094D\u0918\u093E\u091F\u0928 \u092A\u093F\u091B\u0932\u0947 \u092E\u0939\u0940\u0928\u0947 \u0939\u0941\u0906\u0964"},
        {"en": "Pollution levels in the capital have reached alarming levels.", "hi": "\u0930\u093E\u091C\u0927\u093E\u0928\u0940 \u092E\u0947\u0902 \u092A\u094D\u0930\u0926\u0942\u0937\u0923 \u0915\u093E \u0938\u094D\u0924\u0930 \u091A\u093F\u0902\u0924\u093E\u091C\u0928\u0915 \u0938\u094D\u0924\u0930 \u092A\u0930 \u092A\u0939\u0941\u0901\u091A \u0917\u092F\u093E \u0939\u0948\u0964"},
    ]
    source_data = []
    for i, s in enumerate(SAMPLE_SENTENCES[:NUM_SENTENCES]):
        source_data.append({"sentence_id": i, "source_en": s["en"], "reference_hi": s["hi"]})
    print(f"Using {len(source_data)} built-in sample sentences.")

with open(os.path.join(OUTPUT_DIR, "source_sentences.json"), "w", encoding="utf-8") as f:
    json.dump(source_data, f, indent=2, ensure_ascii=False)
print(f"Saved to {OUTPUT_DIR}/source_sentences.json\n")


# ─── 2. Define Models ───
MODELS = {
    "OPUS-MT": {
        "name": "Helsinki-NLP/opus-mt-en-hi",
        "type": "standard",
    },
    "NLLB": {
        "name": "facebook/nllb-200-distilled-600M",
        "type": "nllb",
        "tgt_lang": "hin_Deva",
    },
    "mBART-50": {
        "name": "facebook/mbart-large-50-many-to-many-mmt",
        "type": "mbart",
        "src_lang": "en_XX",
        "tgt_lang": "hi_IN",
    },
    "M2M-100": {
        "name": "facebook/m2m100_418M",
        "type": "m2m100",
        "src_lang": "en",
        "tgt_lang": "hi",
    },
}


# ─── 3. Generate Translations ───
all_translations = []

for model_key, config in MODELS.items():
    print("=" * 60)
    print(f"Loading {model_key}: {config['name']}")
    print("=" * 60)

    try:
        if config["type"] == "mbart":
            tokenizer = MBart50TokenizerFast.from_pretrained(config["name"], cache_dir=CACHE_DIR)
            tokenizer.src_lang = config["src_lang"]
            model = MBartForConditionalGeneration.from_pretrained(config["name"], cache_dir=CACHE_DIR).to(DEVICE)
        elif config["type"] == "m2m100":
            tokenizer = M2M100Tokenizer.from_pretrained(config["name"], cache_dir=CACHE_DIR)
            tokenizer.src_lang = config["src_lang"]
            model = M2M100ForConditionalGeneration.from_pretrained(config["name"], cache_dir=CACHE_DIR).to(DEVICE)
        else:
            tokenizer = AutoTokenizer.from_pretrained(config["name"], cache_dir=CACHE_DIR)
            model = AutoModelForSeq2SeqLM.from_pretrained(config["name"], cache_dir=CACHE_DIR).to(DEVICE)

        model.eval()

        for item in source_data:
            inputs = tokenizer(
                item["source_en"],
                return_tensors="pt",
                max_length=MAX_INPUT_LENGTH,
                truncation=True,
                padding=True,
            ).to(DEVICE)

            gen_kwargs = {
                "num_beams": BEAM_WIDTH,
                "max_length": MAX_OUTPUT_LENGTH,
                "early_stopping": True,
            }

            # Set forced target language token
            if config["type"] == "mbart":
                gen_kwargs["forced_bos_token_id"] = tokenizer.lang_code_to_id[config["tgt_lang"]]
            elif config["type"] == "nllb":
                gen_kwargs["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids(config["tgt_lang"])
            elif config["type"] == "m2m100":
                gen_kwargs["forced_bos_token_id"] = tokenizer.get_lang_id(config["tgt_lang"])

            with torch.no_grad():
                output_ids = model.generate(inputs["input_ids"], **gen_kwargs)

            translation = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            all_translations.append({
                "sentence_id": item["sentence_id"],
                "model": model_key,
                "source_en": item["source_en"],
                "translation_hi": translation,
            })
            print(f"  [{model_key}] Sentence {item['sentence_id']+1}/{len(source_data)} done")

        del model, tokenizer
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ERROR loading {model_key}: {e}")
        print(f"  Skipping {model_key}. You may need to install additional dependencies.")
        continue

# ─── 4. Save Translations ───
with open(os.path.join(OUTPUT_DIR, "translations.json"), "w", encoding="utf-8") as f:
    json.dump(all_translations, f, indent=2, ensure_ascii=False)

csv_path = os.path.join(OUTPUT_DIR, "translations.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["sentence_id", "model", "source_en", "translation_hi"])
    writer.writeheader()
    writer.writerows(all_translations)

print(f"\nAll translations saved to {OUTPUT_DIR}/translations.json and translations.csv")
print(f"Total translations: {len(all_translations)}")
