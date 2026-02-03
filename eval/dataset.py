"""Load labeled or synthetic Q&A pairs for evaluation."""

import json
from pathlib import Path
from typing import Any, List

# Default paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DATA_DIR = PROJECT_ROOT / "eval" / "data"
LABELED_QA_PATH = EVAL_DATA_DIR / "labeled_qa.json"
SYNTHETIC_QA_PATH = EVAL_DATA_DIR / "synthetic_qa.json"


def load_labeled_qa(path: Path | None = None) -> List[dict[str, Any]]:
    """
    Load labeled Q&A from JSON. Each item: question, ground_truth, optional relevant_text or relevant_chunk_ids.
    relevant_text: substring that should appear in at least one retrieved chunk (for recall).
    """
    p = path or LABELED_QA_PATH
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "examples" in data:
        return data["examples"]
    return []


def load_synthetic_qa(path: Path | None = None) -> List[dict[str, Any]]:
    """Load synthetic Q&A (e.g. generated from chunks). Same shape as labeled: question, ground_truth, optional relevant_text."""
    p = path or SYNTHETIC_QA_PATH
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "examples" in data:
        return data["examples"]
    return []


def get_eval_set(
    labeled_path: Path | None = None,
    synthetic_path: Path | None = None,
) -> List[dict[str, Any]]:
    """Return eval examples: prefer labeled, fallback to synthetic, else empty."""
    examples = load_labeled_qa(labeled_path)
    if not examples:
        examples = load_synthetic_qa(synthetic_path)
    return examples


def save_labeled_qa(examples: List[dict[str, Any]], path: Path | None = None) -> None:
    """Save labeled Q&A to JSON (e.g. after creating a small test set)."""
    p = path or LABELED_QA_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
