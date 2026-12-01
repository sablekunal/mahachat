"""Configuration, schema definitions, dialect rules, and baseline metrics."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"

for _dir in (RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Standardized Corpus Schema (FF_180 Stage 2 & Stage 4)
CORPUS_COLUMNS = [
    "id",
    "text",
    "raw_text",
    "region",
    "dialect",
    "sentence_type",
    "quality_score",
    "language_category",
    "dialect_preserved",
    "source_dataset",
    "task",
    "original_label",
]

# L3Cube-Pune MarathiNLP Dataset Registry (GitHub raw + HuggingFace)
L3CUBE_DATASETS = {
    "mahasent": {
        "github_raw": {
            "test": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_MR/MahaSent_MR_Test.csv",
            "train": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_MR/MahaSent_MR_Train.csv",
            "validation": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_MR/MahaSent_MR_Val.csv",
        },
        "hf_id": "l3cube-pune/MahaSent-MR",
        "task": "sentiment",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "neutral", 1: "positive", -1: "negative", "0": "neutral", "1": "positive", "-1": "negative"},
        "default_sentence_type": "social_opinion",
    },
    "mahanews": {
        "github_raw": {
            "test": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaNews/SHC/SHC_Test.csv",
            "train": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaNews/SHC/SHC_Train.csv",
            "validation": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaNews/SHC/SHC_Valid.csv",
        },
        "hf_id": "l3cube-pune/MahaNews",
        "task": "topic",
        "text_col": "text",
        "label_col": "label",
        "label_map": {},
        "default_sentence_type": "news",
    },
    "mahaemotions": {
        "hf_id": "l3cube-pune/MahaEmotions",
        "task": "emotion",
        "text_col": "text",
        "label_col": "label",
        "label_map": {},
        "default_sentence_type": "social_opinion",
    },
    "mahahate": {
        "hf_id": "l3cube-pune/MahaHate",
        "task": "hate",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "non_hate", 1: "hate", 2: "offensive", 3: "profane"},
        "default_sentence_type": "social_opinion",
    },
    "mahasum": {
        "hf_id": "l3cube-pune/MahaSum",
        "task": "summarization",
        "text_col": "article",
        "label_col": "summary",
        "label_map": {},
        "default_sentence_type": "news",
    },
}

# Dialect & Region Preservation Lexicon (Maharashtra regional variations)
DIALECT_MARKERS = {
    "Varhadi": {
        "region": "Vidarbha",
        "markers": ["काऊन", "ले", "राह्यलो", "राह्यली", "करून राह्यलो", "आहे का बे", "बय", "धोंडा", "म्हणे"],
    },
    "Malvani": {
        "region": "Konkan",
        "markers": ["काय रे", "माका", "तुका", "आसा", "गेलो होतो", "बरोबर आसा", "चला रे", "खय"],
    },
    "Ahirani": {
        "region": "Khandesh",
        "markers": ["काय रे भाऊ", "मना", "तुना", "शे", "ऱ्हायना", "जाईसन", "येईसन"],
    },
    "Marathwada": {
        "region": "Marathwada",
        "markers": ["काहून", "न्हाई", "लय", "बघावं", "येतंय का", "तेला"],
    },
    "Kolhapuri": {
        "region": "Western Maharashtra",
        "markers": ["लय भारी", "हाय", "व्हय", "न्हाय", "भाऊ", "राव"],
    },
}

# Regional & Colloquial Marathi Word Glossary (helps global LLMs understand non-standard Marathi words)
MARATHI_WORD_GLOSSARY = {
    "माका": {"standard": "मला", "meaning": "to me / me", "dialect": "Malvani"},
    "मका": {"standard": "मला", "meaning": "to me / me", "dialect": "Malvani"},
    "तुका": {"standard": "तुला", "meaning": "to you / you", "dialect": "Malvani"},
    "आसा": {"standard": "आहे", "meaning": "is / exists", "dialect": "Malvani"},
    "खय": {"standard": "कुठे", "meaning": "where", "dialect": "Malvani"},
    "जावचा": {"standard": "जायचे", "meaning": "to go / going", "dialect": "Malvani"},
    "जावचं": {"standard": "जायचे", "meaning": "to go / going", "dialect": "Malvani"},
    "येवचा": {"standard": "यायचे", "meaning": "to come", "dialect": "Malvani"},
    "करूचा": {"standard": "करायचे", "meaning": "to do", "dialect": "Malvani"},
    "खाऊचा": {"standard": "खायचे", "meaning": "to eat", "dialect": "Malvani"},
    "भेटतली": {"standard": "मिळेल", "meaning": "will be available / found", "dialect": "Malvani"},
    "पन": {"standard": "पण", "meaning": "but", "dialect": "Colloquial Marathi"},
    "गावाक": {"standard": "गावाला", "meaning": "to the village", "dialect": "Malvani"},
    "काऊन": {"standard": "का / कशासाठी", "meaning": "why", "dialect": "Varhadi"},
    "राह्यलो": {"standard": "करत आहे / राहिलो", "meaning": "doing / staying (masculine)", "dialect": "Varhadi"},
    "राह्यली": {"standard": "करत आहे / राहिली", "meaning": "doing / staying (feminine)", "dialect": "Varhadi"},
    "राह्यले": {"standard": "करत आहात / राहिलात", "meaning": "doing / staying (plural)", "dialect": "Varhadi"},
    "ले": {"standard": "ला / तिला / त्याला", "meaning": "to / dative suffix", "dialect": "Varhadi"},
    "बे": {"standard": "अरे", "meaning": "hey (informal)", "dialect": "Varhadi"},
    "धोंडा": {"standard": "दगड", "meaning": "stone / rock", "dialect": "Varhadi"},
    "मना": {"standard": "माझा / माझी", "meaning": "my / mine", "dialect": "Ahirani"},
    "तुना": {"standard": "तुझा / तुझी", "meaning": "your / yours", "dialect": "Ahirani"},
    "शे": {"standard": "आहे", "meaning": "is", "dialect": "Ahirani"},
    "शेत": {"standard": "आहेत", "meaning": "are", "dialect": "Ahirani"},
    "ऱ्हायना": {"standard": "राहिला / करत आहे", "meaning": "staying / doing", "dialect": "Ahirani"},
    "लागना": {"standard": "लागला", "meaning": "started / began", "dialect": "Ahirani"},
    "जाईसन": {"standard": "जाऊन", "meaning": "having gone", "dialect": "Ahirani"},
    "येईसन": {"standard": "येऊन", "meaning": "having come", "dialect": "Ahirani"},
    "लय": {"standard": "खूप / फार", "meaning": "very / a lot", "dialect": "Marathwada / Kolhapuri"},
    "न्हाई": {"standard": "नाही", "meaning": "no / not", "dialect": "Marathwada"},
    "न्हाय": {"standard": "नाही", "meaning": "no / not", "dialect": "Kolhapuri"},
    "व्हय": {"standard": "होय", "meaning": "yes", "dialect": "Kolhapuri"},
    "हाय": {"standard": "आहे", "meaning": "is / are", "dialect": "Kolhapuri"},
    "काहून": {"standard": "का", "meaning": "why", "dialect": "Marathwada"},
    "बेत": {"standard": "योजना / प्रकार", "meaning": "plan / treat / arrangement", "dialect": "Colloquial Marathi"},
    "झकास": {"standard": "उत्तम / छान", "meaning": "awesome / great", "dialect": "Colloquial Marathi"},
    "भन्नाट": {"standard": "अप्रतिम", "meaning": "mind-blowing / amazing", "dialect": "Colloquial Marathi"},
}

# Baseline Corpus Reference Stats (FF_180 Stage 5)
BENCHMARK_BASELINES = {
    "AI4Bharat IndicNLP (Marathi)": {
        "articles": 2_310_000,
        "sentences": 34_000_000,
        "tokens": 551_000_000,
        "dialect_annotated": False,
        "standardized_cleaning": "Basic web-scrape dedup",
    },
    "L3Cube-MahaCorpus": {
        "articles": 752_000,
        "sentences": 15_800_000,
        "tokens": 212_000_000,
        "dialect_annotated": False,
        "standardized_cleaning": "Task-specific",
    },
}

# LLM Settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "nvidia").lower()
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
