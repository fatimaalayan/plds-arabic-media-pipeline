"""Task 1.1: Arabic sentiment classification and NER using CAMeLBERT models.

Reads cleaned comments from data/comments.csv, runs CAMeLBERT-DA sentiment
and CAMeLBERT-Mix NER in batches, saves outputs/text_results.csv with entities
as JSON lists, and generates sentiment/entity summary figures.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline,
)

logger = logging.getLogger(__name__)

DEFAULT_INPUT_PATH = Path("data/comments.csv")
DEFAULT_OUTPUT_PATH = Path("outputs/text_results.csv")
DEFAULT_FIGURES_DIR = Path("outputs/figures")
DEFAULT_SENTIMENT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
DEFAULT_NER_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"

DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
WHITESPACE_RE = re.compile(r"\s+")

ENTITY_TYPE_MAP = {
    "PERS": "PER",
    "PER": "PER",
    "PERSON": "PER",
    "LOC": "LOC",
    "LOCATION": "LOC",
    "ORG": "ORG",
    "ORGANIZATION": "ORG",
    "MISC": "MISC",
}


@dataclass(frozen=True)
class TextPipelineConfig:
    """Configuration for the Arabic text analysis pipeline."""

    input_path: Path = DEFAULT_INPUT_PATH
    output_path: Path = DEFAULT_OUTPUT_PATH
    figures_dir: Path = DEFAULT_FIGURES_DIR
    sentiment_model: str = DEFAULT_SENTIMENT_MODEL
    ner_model: str = DEFAULT_NER_MODEL
    batch_size: int = 16
    max_length_sentiment: int = 128
    max_length_ner: int = 512
    limit: int | None = None


def preprocess_for_model(text: str) -> str:
    """Apply light cleaning before feeding text to the models."""
    text = DIACRITICS_RE.sub("", str(text))
    return WHITESPACE_RE.sub(" ", text).strip()


class ArabicTextAnalyzer:
    """Runs CAMeLBERT sentiment and NER models on cleaned comments."""

    def __init__(self, config: TextPipelineConfig) -> None:
        self.config = config
        self.device = 0 if torch.cuda.is_available() else -1

        logger.info("Loading sentiment model '%s'...", config.sentiment_model)
        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(
            config.sentiment_model
        )
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(
            config.sentiment_model
        )
        self.sentiment_id2label = dict(self.sentiment_model.config.id2label)
        logger.info("Sentiment labels: %s", self.sentiment_id2label)

        self.sentiment_pipe = pipeline(
            "text-classification",
            model=self.sentiment_model,
            tokenizer=self.sentiment_tokenizer,
            device=self.device,
            truncation=True,
            max_length=config.max_length_sentiment,
        )

        logger.info("Loading NER model '%s'...", config.ner_model)
        self.ner_tokenizer = AutoTokenizer.from_pretrained(config.ner_model)
        self.ner_tokenizer.model_max_length = config.max_length_ner
        self.ner_model = AutoModelForTokenClassification.from_pretrained(
            config.ner_model
        )
        self.ner_id2label = dict(self.ner_model.config.id2label)
        logger.info(
            "NER label sample: %s", list(self.ner_id2label.items())[:10]
        )

        self.ner_pipe = pipeline(
            "token-classification",
            model=self.ner_model,
            tokenizer=self.ner_tokenizer,
            device=self.device,
            aggregation_strategy="first",
        )

    @staticmethod
    def _normalize_sentiment_label(raw_label: str) -> str:
        """Map model label text to positive / negative / neutral."""
        label = str(raw_label).lower().strip()
        if "pos" in label or label == "label_2":
            return "positive"
        if "neg" in label or label == "label_0":
            return "negative"
        if "neu" in label or label == "label_1":
            return "neutral"
        return "neutral"

    @staticmethod
    def _normalize_entity_type(raw_type: str) -> str:
        """Map NER tag to PER, LOC, ORG or MISC."""
        tag = str(raw_type).upper()
        for prefix in ("B-", "I-", "E-", "S-"):
            if tag.startswith(prefix):
                tag = tag[len(prefix) :]
        return ENTITY_TYPE_MAP.get(tag, tag)

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run sentiment and NER over all comments in batches."""
        texts_original = df["text"].fillna("").astype(str).tolist()
        texts_model = [preprocess_for_model(t) for t in texts_original]

        sentiments: list[str] = []
        sentiment_scores: list[float] = []
        entities_list: list[list[dict[str, Any]]] = []

        logger.info(
            "Running sentiment + NER on %d comments (batch_size=%d)...",
            len(texts_original),
            self.config.batch_size,
        )

        for start in range(0, len(texts_model), self.config.batch_size):
            batch = [
                t if t else " "
                for t in texts_model[start : start + self.config.batch_size]
            ]

            sent_results = self.sentiment_pipe(batch)
            for res in sent_results:
                item = res[0] if isinstance(res, list) else res
                sentiments.append(
                    self._normalize_sentiment_label(str(item.get("label", "")))
                )
                sentiment_scores.append(float(item.get("score", 0.0)))

            ner_results = self.ner_pipe(batch)
            for ents in ner_results:
                cleaned_ents: list[dict[str, Any]] = []
                for ent in ents:
                    word = str(ent.get("word", "")).strip()
                    raw_group = ent.get(
                        "entity_group", ent.get("entity", "")
                    )
                    etype = self._normalize_entity_type(str(raw_group))
                    score = float(ent.get("score", 0.0))
                    if word and etype in {"PER", "LOC", "ORG", "MISC"}:
                        cleaned_ents.append(
                            {
                                "text": word,
                                "type": etype,
                                "score": round(score, 4),
                            }
                        )
                entities_list.append(cleaned_ents)

            logger.info(
                "Processed %d / %d comments...",
                min(start + self.config.batch_size, len(texts_model)),
                len(texts_model),
            )

        output = df[["comment_id"]].copy()
        output["text"] = texts_original
        output["sentiment"] = sentiments
        output["sentiment_score"] = [round(s, 4) for s in sentiment_scores]
        output["entities"] = [
            json.dumps(ents, ensure_ascii=False) for ents in entities_list
        ]
        return output

    def generate_figures(self, result_df: pd.DataFrame) -> None:
        """Save sentiment distribution and top-10 entity tables/figures."""
        self.config.figures_dir.mkdir(parents=True, exist_ok=True)

        counts = result_df["sentiment"].value_counts()
        logger.info("Sentiment distribution:\n%s", counts.to_string())

        plt.figure(figsize=(6, 4))
        colors = {
            "positive": "#4caf50",
            "negative": "#f44336",
            "neutral": "#9e9e9e",
        }
        bar_colors = [colors.get(idx, "#607d8b") for idx in counts.index]
        counts.plot(kind="bar", color=bar_colors)
        plt.title("Sentiment Distribution")
        plt.xlabel("Sentiment")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(
            self.config.figures_dir / "sentiment_distribution.png", dpi=150
        )
        plt.close()

        by_type: dict[str, Counter[str]] = defaultdict(Counter)
        for raw_entities in result_df["entities"]:
            for ent in json.loads(raw_entities):
                by_type[ent["type"]][ent["text"].lower()] += 1

        rows: list[dict[str, Any]] = []
        for etype, counter in by_type.items():
            for word, freq in counter.most_common(10):
                rows.append({"entity_type": etype, "entity": word, "count": freq})
        freq_df = pd.DataFrame(rows)
        freq_df.to_csv(
            self.config.figures_dir / "top_10_entities_per_type.csv",
            index=False,
            encoding="utf-8-sig",
        )
        logger.info(
            "Top-10 entities per type saved to '%s'.",
            self.config.figures_dir / "top_10_entities_per_type.csv",
        )

        for etype, counter in by_type.items():
            top = counter.most_common(10)
            if not top:
                continue
            labels = [w for w, _ in top]
            values = [c for _, c in top]
            plt.figure(figsize=(7, 4))
            plt.barh(labels[::-1], values[::-1], color="#3f51b5")
            plt.title(f"Top 10 {etype} entities")
            plt.xlabel("Frequency")
            plt.tight_layout()
            plt.savefig(
                self.config.figures_dir / f"top_entities_{etype}.png", dpi=150
            )
            plt.close()

    def run(self) -> Path:
        """Execute load -> analyze -> save pipeline."""
        df = pd.read_csv(self.config.input_path, encoding="utf-8-sig")
        if self.config.limit is not None:
            df = df.head(self.config.limit).copy()
        logger.info(
            "Loaded %d cleaned comments from '%s'.",
            len(df),
            self.config.input_path,
        )

        result_df = self.analyze(df)
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(
            self.config.output_path, index=False, encoding="utf-8-sig"
        )
        logger.info(
            "Saved %d rows to '%s'.",
            len(result_df),
            self.config.output_path,
        )

        self.generate_figures(result_df)
        return self.config.output_path


def configure_logging(level: str = "INFO") -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run CAMeLBERT sentiment and NER on cleaned comments."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--sentiment-model", default=DEFAULT_SENTIMENT_MODEL)
    parser.add_argument("--ner-model", default=DEFAULT_NER_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit of rows for a quick test run.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    configure_logging(args.log_level)
    config = TextPipelineConfig(
        input_path=args.input,
        output_path=args.output,
        figures_dir=args.figures_dir,
        sentiment_model=args.sentiment_model,
        ner_model=args.ner_model,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    try:
        ArabicTextAnalyzer(config).run()
    except Exception:
        logger.exception("Arabic text pipeline failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())