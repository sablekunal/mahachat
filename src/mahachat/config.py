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

# Wrapper Corpus Levels (A = Raw, B = Filtered, C = Hate + L3Cube, D = Twitter/Social + Filtered + L3Cube)
CORPUS_LEVELS = {
    "A": {
        "label": "Level A — Raw Data (Unfiltered Survey DB)",
        "description": "1: Raw unfiltered survey responses (696 rows, includes gibberish & Romanized text)",
        "path": RAW_DATA_DIR / "corpus_level_a_raw.csv",
    },
    "B": {
        "label": "Level B — Filtered & Dialect-Naturalized Data",
        "description": "2: Cleaned & dialect-naturalized survey responses (670 valid rows)",
        "path": PROCESSED_DATA_DIR / "corpus_level_b_filtered.csv",
    },
    "C": {
        "label": "Level C — L3Cube + Hate Speech",
        "description": "3: L3Cube MahaSent-MR, MahaNews, MahaHate & HateEval-Mr (1,966 rows)",
        "path": PROCESSED_DATA_DIR / "corpus_level_c_l3cube_hate.csv",
    },
    "D": {
        "label": "Level D — Full Corpus (Twitter/Social + Filtered + L3Cube)",
        "description": "4 + 2: Filtered survey data + Twitter/Social (MahaSent_ST, MahaSent_All) + L3Cube + Hate Speech (3,634 rows)",
        "path": PROCESSED_DATA_DIR / "marathi_modified_corpus.csv",
    },
}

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
    "mahasent_st": {
        "github_raw": {
            "test": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_ST/MahaSent_ST_Test.csv",
            "train": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_ST/MahaSent_ST_Train.csv",
            "validation": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_ST/MahaSent_ST_Val.csv",
        },
        "hf_id": "l3cube-pune/MarathiSentiment",
        "task": "sentiment",
        "text_col": "marathi_text",
        "label_col": "label",
        "label_map": {0: "neutral", 1: "positive", -1: "negative", "0": "neutral", "1": "positive", "-1": "negative"},
        "default_sentence_type": "social_opinion",
    },
    "mahasent_all": {
        "github_raw": {
            "test": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_All/MahaSent_All_Test.csv",
            "train": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_All/MahaSent_All_Train.csv",
            "validation": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaSent-MD/MahaSent_All/MahaSent_All_Val.csv",
        },
        "hf_id": "l3cube-pune/MahaSent-All",
        "task": "sentiment",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "neutral", 1: "positive", -1: "negative", "0": "neutral", "1": "positive", "-1": "negative"},
        "default_sentence_type": "social_opinion",
    },
    "hateeval": {
        "github_raw": {
            "test": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/HateEval/HateEval-Mr.csv",
        },
        "hf_id": "l3cube-pune/HateEval-Mr",
        "task": "hate",
        "text_col": "tweet",
        "label_col": "label",
        "label_map": {0: "non_hate", 1: "hate", "0": "non_hate", "1": "hate"},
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
        "github_raw": {
            "test": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaHate/4-class/hate_test.xlsx",
            "train": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaHate/4-class/hate_train.xlsx",
            "validation": "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/main/L3Cube-MahaHate/4-class/hate_valid.xlsx",
        },
        "hf_id": "l3cube-pune/MahaHate",
        "task": "hate",
        "text_col": "text",
        "label_col": "label",
        "label_map": {
            0: "non_hate",
            1: "hate",
            2: "offensive",
            3: "profane",
            "NOT": "non_hate",
            "HATE": "hate",
            "OFFN": "offensive",
            "PRFN": "profane",
        },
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
    "sdml": {
        "url": "https://sdml.ac.in/csv/narrations.csv",
        "hf_id": "sdml.ac.in/narrations",
        "task": "dialect_narration",
        "text_col": "text",
        "label_col": "district",
        "label_map": {},
        "default_sentence_type": "declarative",
    },
}

# Survey of Dialects of the Marathi Language (sdml.ac.in) District -> (Region, Dialect)
SDML_NARRATIONS_URL = "https://sdml.ac.in/csv/narrations.csv"
SDML_DISTRICT_TO_DIALECT = {
    # Vidarbha -> Varhadi
    "Akola": ("Vidarbha", "Varhadi"),
    "Amravati": ("Vidarbha", "Varhadi"),
    "Buldhana": ("Vidarbha", "Varhadi"),
    "Washim": ("Vidarbha", "Varhadi"),
    "Yavatmal": ("Vidarbha", "Varhadi"),
    "Nagpur": ("Vidarbha", "Varhadi"),
    "Wardha": ("Vidarbha", "Varhadi"),
    "Bhandara": ("Vidarbha", "Varhadi"),
    "Gondia": ("Vidarbha", "Varhadi"),
    "Chandrapur": ("Vidarbha", "Varhadi"),
    "Gadchiroli": ("Vidarbha", "Varhadi"),
    # Konkan -> Malvani (and Konkan coastal Marathi)
    "Sindhudurg": ("Konkan", "Malvani"),
    "Ratnagiri": ("Konkan", "Malvani"),
    "Raigad": ("Konkan", "Malvani"),
    "Palghar": ("Konkan", "Malvani"),
    "Thane": ("Konkan", "Malvani"),
    # Khandesh -> Ahirani
    "Dhule": ("Khandesh", "Ahirani"),
    "Jalgaon": ("Khandesh", "Ahirani"),
    "Nandurbar": ("Khandesh", "Ahirani"),
    "Nashik": ("Khandesh", "Ahirani"),
    # Marathwada -> Marathwada
    "Aurangabad": ("Marathwada", "Marathwada"),
    "Beed": ("Marathwada", "Marathwada"),
    "Hingoli": ("Marathwada", "Marathwada"),
    "Jalna": ("Marathwada", "Marathwada"),
    "Latur": ("Marathwada", "Marathwada"),
    "Nanded": ("Marathwada", "Marathwada"),
    "Osmanabad": ("Marathwada", "Marathwada"),
    "Parbhani": ("Marathwada", "Marathwada"),
    # Western Maharashtra -> Kolhapuri
    "Kolhapur": ("Western Maharashtra", "Kolhapuri"),
    "Sangli": ("Western Maharashtra", "Kolhapuri"),
    "Satara": ("Western Maharashtra", "Kolhapuri"),
    "Solapur": ("Western Maharashtra", "Kolhapuri"),
    "Pune": ("Western Maharashtra", "Kolhapuri"),
    "Ahmednagar": ("Western Maharashtra", "Kolhapuri"),
}

# Dialect & Region Preservation Lexicon (Maharashtra regional variations)
# Uses exact word/phrase tokens (matched with Devanagari word boundaries, never raw substrings).
DIALECT_MARKERS = {
    "Varhadi": {
        "region": "Vidarbha",
        "markers": [
            "काऊन", "राह्यलो", "राह्यली", "राह्यले", "करून राह्यलो", "करून राह्यली",
            "येऊन राह्यलो", "जाऊन राह्यलो", "मले", "तुले", "त्याले", "तिले",
            "याले", "आम्हाले", "तुम्हाले", "कोणाले", "घराले", "आहे का बे",
            "का बे", "बे", "बय", "धोंडा", "व्हतं",
        ],
    },
    "Malvani": {
        "region": "Konkan",
        "markers": [
            "माका", "मका", "तुका", "आसा", "खय", "जावचा", "जावचं",
            "येवचा", "येवचं", "करूचा", "करूचं", "खाऊचा", "खाऊचं",
            "भेटतली", "बोलतलो", "गेलोलो", "गावाक", "बरोबर आसा", "न्हय",
        ],
    },
    "Ahirani": {
        "region": "Khandesh",
        "markers": [
            "काय रे भाऊ", "मना", "तुना", "आम्हना", "तुम्हना", "शे",
            "ऱ्हायना", "लागना", "व्हयना", "जाईसन", "येईसन",
            "करीसन", "खाईसन", "बघीसन", "म्हनीसन",
        ],
    },
    "Marathwada": {
        "region": "Marathwada",
        "markers": [
            "काहून", "न्हाई", "तेला", "बघावं", "येतंय का", "जातंय का", "करतंय का",
        ],
    },
    "Kolhapuri": {
        "region": "Western Maharashtra",
        "markers": [
            "लय भारी", "हाय", "व्हय", "न्हाय", "नाद खुळा",
        ],
    },
}

# Weighted Dialect Classification Rules (threshold >= 2.0 required to assign a regional dialect)
DIALECT_RULES = {
    "Varhadi": {
        "region": "Vidarbha",
        "strong": [
            "काऊन", "राह्यलो", "राह्यली", "राह्यले", "करून राह्यलो", "करून राह्यली",
            "येऊन राह्यलो", "जाऊन राह्यलो", "मले", "तुले", "त्याले", "तिले",
            "याले", "आम्हाले", "तुम्हाले", "कोणाले", "घराले", "आहे का बे", "का बे", "धोंडा",
        ],
        "medium": ["बे", "बय", "बावा", "व्हतं", "म्हन्ते"],
        "weak": ["म्हणे"],
    },
    "Malvani": {
        "region": "Konkan",
        "strong": [
            "माका", "मका", "तुका", "आसा", "खय", "जावचा", "जावचं",
            "येवचा", "येवचं", "करूचा", "करूचं", "खाऊचा", "खाऊचं",
            "भेटतली", "बोलतलो", "गेलोलो", "गावाक", "बरोबर आसा",
        ],
        "medium": ["न्हय"],
        "weak": ["काय रे", "चला रे"],
    },
    "Ahirani": {
        "region": "Khandesh",
        "strong": [
            "काय रे भाऊ", "मना", "तुना", "आम्हना", "तुम्हना", "शे",
            "ऱ्हायना", "लागना", "व्हयना", "जाईसन", "येईसन",
            "करीसन", "खाईसन", "बघीसन", "म्हनीसन",
        ],
        "medium": [],
        "weak": ["शेत"],
    },
    "Marathwada": {
        "region": "Marathwada",
        "strong": ["काहून", "न्हाई", "तेला", "येतंय का", "जातंय का", "करतंय का"],
        "medium": ["बघावं"],
        "weak": ["लय"],
    },
    "Kolhapuri": {
        "region": "Western Maharashtra",
        "strong": ["लय भारी", "व्हय", "न्हाय", "नाद खुळा"],
        "medium": ["लय"],
        "weak": ["भाऊ", "राव"],
    },
}

# English loanwords commonly preceded by "हाय" ("High ...") in Standard Marathi news
HIGH_LOANWORD_FOLLOWERS = {
    "स्पीड", "कोर्ट", "प्रोफाईल", "अलर्ट", "व्होल्टेज", "टेक",
    "लेव्हल", "क्वालिटी", "स्कूल", "वे", "कमांड", "रिझोल्यूशन", "पॉवर",
}

DIALECT_SCORE_THRESHOLD = 2.0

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
    "मले": {"standard": "मला", "meaning": "to me / me", "dialect": "Varhadi"},
    "तुले": {"standard": "तुला", "meaning": "to you / you", "dialect": "Varhadi"},
    "त्याले": {"standard": "त्याला", "meaning": "to him", "dialect": "Varhadi"},
    "तिले": {"standard": "तिला", "meaning": "to her", "dialect": "Varhadi"},
    "आम्हाले": {"standard": "आम्हाला", "meaning": "to us", "dialect": "Varhadi"},
    "तुम्हाले": {"standard": "तुम्हाला", "meaning": "to you (plural)", "dialect": "Varhadi"},
    "कोणाले": {"standard": "कोणाला", "meaning": "to whom", "dialect": "Varhadi"},
    "बे": {"standard": "अरे", "meaning": "hey (informal)", "dialect": "Varhadi"},
    "धोंडा": {"standard": "दगड", "meaning": "stone / rock", "dialect": "Varhadi"},
    "मना": {"standard": "माझा / माझी", "meaning": "my / mine", "dialect": "Ahirani"},
    "तुना": {"standard": "तुझा / तुझी", "meaning": "your / yours", "dialect": "Ahirani"},
    "शे": {"standard": "आहे", "meaning": "is", "dialect": "Ahirani"},
    "शेत": {"standard": "आहेत", "meaning": "are", "dialect": "Ahirani"},
    "ऱ्हायना": {"standard": "राहिला / करत आहे", "meaning": "staying / doing", "dialect": "Ahirani"},
    "लागना": {"standard": "लागला", "meaning": "started / began", "dialect": "Ahirani"},
    "व्हयना": {"standard": "झाला / होत आहे", "meaning": "happened / becoming", "dialect": "Ahirani"},
    "जाईसन": {"standard": "जाऊन", "meaning": "having gone", "dialect": "Ahirani"},
    "येईसन": {"standard": "येऊन", "meaning": "having come", "dialect": "Ahirani"},
    "करीसन": {"standard": "करून", "meaning": "having done", "dialect": "Ahirani"},
    "न्हय": {"standard": "नाही", "meaning": "no / not", "dialect": "Malvani"},
    "लय": {"standard": "खूप / फार", "meaning": "very / a lot", "dialect": "Marathwada / Kolhapuri"},
    "न्हाई": {"standard": "नाही", "meaning": "no / not", "dialect": "Marathwada"},
    "न्हाय": {"standard": "नाही", "meaning": "no / not", "dialect": "Kolhapuri"},
    "व्हय": {"standard": "होय", "meaning": "yes", "dialect": "Kolhapuri"},
    "हाय": {"standard": "आहे", "meaning": "is / are", "dialect": "Kolhapuri"},
    "काहून": {"standard": "का", "meaning": "why", "dialect": "Marathwada"},
    "बेत": {"standard": "योजना / प्रकार", "meaning": "plan / treat / arrangement", "dialect": "Colloquial Marathi"},
    "झकास": {"standard": "उत्तम / छान", "meaning": "awesome / great", "dialect": "Colloquial Marathi"},
    "भन्नाट": {"standard": "अप्रतिम", "meaning": "mind-blowing / amazing", "dialect": "Colloquial Marathi"},
    "आस्तय": {"standard": "असतं", "meaning": "is / happens / exists", "dialect": "Marathwada"},
    "हुतं": {"standard": "होतं", "meaning": "was", "dialect": "Marathwada"},
    "व्हतं": {"standard": "होतं", "meaning": "was", "dialect": "Varhadi"},
    "व्होस": {"standard": "होतो / होतोस", "meaning": "becomes / happens", "dialect": "Ahirani"},
    "सांगस": {"standard": "सांगतो", "meaning": "tells / says", "dialect": "Ahirani"},
    "येक": {"standard": "एक", "meaning": "one", "dialect": "Colloquial Marathi"},
    "आसं": {"standard": "असं", "meaning": "like this / so", "dialect": "Marathwada"},
    "नाय": {"standard": "नाही", "meaning": "no / not", "dialect": "Colloquial Marathi"},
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
