from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPO_ID = "talkmap/telecom-conversation-corpus"
RAW_FILES = ("telecom_200k.csv", "telecom_corpus_supplimental.csv")
RAW_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{name}"
SEED = 42
