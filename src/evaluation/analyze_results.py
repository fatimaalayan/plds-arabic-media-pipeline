"""Task 9: Analyse and visualise project results with Pandas and Matplotlib.

Reads available outputs (text, bonus, vision, speech), computes summary
statistics, saves a consolidated CSV, and generates figures. Missing
modalities are skipped gracefully with a warning.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_TEXT_RESULTS = Path("outputs/text_results.csv")
DEFAULT_CHALLENGER_RESULTS = Path("outputs/text_results_arabert_challenger.csv")
DEFAULT_BONUS_DISAGREEMENTS = Path("outputs/bonus_disagreements.csv")
DEFAULT_IMAGE_OBJECTS = Path("outputs/image_objects.json")
DEFAULT_TRANSCRIPTS_CSV = Path("outputs/transcripts.csv")
DEFAULT_TRANSCRIPTS_DIR = Path("outputs/transcripts")
DEFAULT_FIGURES_DIR = Path("outputs/figures")
DEFAULT_SUMMARY_CSV = Path("outputs/figures/summary_statistics.csv")


@dataclass(frozen=True)
class AnalysisConfig:
    """Paths and options for the evaluation module."""

    text_results: Path = DEFAULT_TEXT_RESULTS
    challenger_results: Path = DEFAULT_CHALLENGER_RESULTS
    bonus_disagreements: Path = DEFAULT_BONUS_DISAGREEMENTS
    image_objects: Path = DEFAULT_IMAGE_OBJECTS
    transcripts_csv: Path = DEFAULT_TRANSCRIPTS_CSV
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR
    figures_dir: Path = DEFAULT_FIGURES_DIR
    summary_csv: Path = DEFAULT_SUMMARY_CSV


class ResultsAnalyzer:
    """Computes statistics and charts for all available project outputs."""

    def __init__(self, config: AnalysisConfig) -> None:
        self.config = config
        self.summary_rows: list[dict[str, Any]] = []
        self.config.figures_dir.mkdir(parents=True, exist_ok=True)

    def _add_summary(self, section: str, metric: str, value: Any) -> None:
        self.summary_rows.append(
            {"section": section, "metric": metric, "value": value}
        )

    # ------------------------------------------------------------------ TEXT
    def analyze_text(self) -> None:
        path = self.config.text_results
        if not path.exists():
            logger.warning("Text results not found at '%s'. Skipping text.", path)
            return

        df = pd.read_csv(path, encoding="utf-8-sig")
        logger.info("Loaded %d text rows from '%s'.", len(df), path)

        self._add_summary("text", "total_comments", len(df))

        # Sentiment distribution
        counts = df["sentiment"].value_counts()
        for label, count in counts.items():
            self._add_summary("text", f"sentiment_{label}_count", int(count))
            self._add_summary(
                "text",
                f"sentiment_{label}_pct",
                round(float(count) / len(df) * 100, 2),
            )

        # Average confidence per sentiment
        avg_conf = df.groupby("sentiment")["sentiment_score"].mean().round(4)
        for label, val in avg_conf.items():
            self._add_summary("text", f"avg_confidence_{label}", float(val))

        # Chart: avg confidence per sentiment
        plt.figure(figsize=(6, 4))
        avg_conf.plot(kind="bar", color="#3f51b5")
        plt.title("Average Sentiment Confidence")
        plt.ylabel("Confidence")
        plt.tight_layout()
        plt.savefig(
            self.config.figures_dir / "text_avg_sentiment_confidence.png", dpi=150
        )
        plt.close()

        # Entities
        entity_type_counter: Counter[str] = Counter()
        per_type_words: dict[str, Counter[str]] = defaultdict(Counter)

        for raw in df["entities"].fillna("[]"):
            try:
                ents = json.loads(raw)
            except Exception:
                continue
            for ent in ents:
                etype = str(ent.get("type", "UNKNOWN")).upper()
                word = str(ent.get("text", "")).strip().lower()
                if not word:
                    continue
                entity_type_counter[etype] += 1
                per_type_words[etype][word] += 1

        for etype, total in entity_type_counter.items():
            self._add_summary("text", f"entities_{etype}_total", int(total))

        # Chart: entity type distribution
        if entity_type_counter:
            plt.figure(figsize=(6, 4))
            pd.Series(entity_type_counter).sort_values(ascending=False).plot(
                kind="bar", color="#009688"
            )
            plt.title("Entity Type Distribution")
            plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(
                self.config.figures_dir / "text_entity_type_distribution.png",
                dpi=150,
            )
            plt.close()

        # Top 10 entities per type CSV
        rows: list[dict[str, Any]] = []
        for etype, counter in per_type_words.items():
            for word, freq in counter.most_common(10):
                rows.append({"entity_type": etype, "entity": word, "count": freq})
        if rows:
            pd.DataFrame(rows).to_csv(
                self.config.figures_dir / "text_top_10_entities_per_type.csv",
                index=False,
                encoding="utf-8-sig",
            )

    # ----------------------------------------------------------------- BONUS
    def analyze_bonus(self) -> None:
        if not (
            self.config.challenger_results.exists()
            and self.config.bonus_disagreements.exists()
            and self.config.text_results.exists()
        ):
            logger.warning(
                "Bonus comparison files not found. Skipping bonus section."
            )
            return

        df_primary = pd.read_csv(self.config.text_results, encoding="utf-8-sig")
        disagreements = pd.read_csv(
            self.config.bonus_disagreements, encoding="utf-8-sig"
        )

        total = len(df_primary)
        dis_count = len(disagreements)
        agree_pct = round((total - dis_count) / total * 100, 2)

        self._add_summary("bonus", "agreement_pct", agree_pct)
        self._add_summary("bonus", "disagreements_count", dis_count)

    # ----------------------------------------------------------------- VISION
    def analyze_vision(self) -> None:
        path = self.config.image_objects
        if not path.exists():
            logger.warning(
                "Vision outputs not found at '%s'. Skipping vision.", path
            )
            return

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        logger.info("Loaded vision results for %d image(s).", len(data))
        self._add_summary("vision", "total_images", len(data))

        label_counter: Counter[str] = Counter()
        color_counter: Counter[str] = Counter()
        size_counter: Counter[str] = Counter()
        position_counter: Counter[str] = Counter()
        objects_per_image: list[int] = []

        for item in data:
            objs = item.get("objects", [])
            objects_per_image.append(len(objs))
            for obj in objs:
                label_counter[str(obj.get("label", "unknown"))] += 1
                color_counter[str(obj.get("color", "unknown"))] += 1
                size_counter[str(obj.get("size", "unknown"))] += 1
                position_counter[str(obj.get("position", "unknown"))] += 1

        total_objs = sum(objects_per_image)
        self._add_summary("vision", "total_objects", total_objs)
        self._add_summary(
            "vision",
            "avg_objects_per_image",
            round(total_objs / len(data), 2) if data else 0,
        )

        for name, counter in (
            ("color", color_counter),
            ("size", size_counter),
            ("position", position_counter),
            ("label", label_counter),
        ):
            if not counter:
                continue
            plt.figure(figsize=(6, 4))
            pd.Series(counter).sort_values(ascending=False).plot(
                kind="bar", color="#795548"
            )
            plt.title(f"Vision: {name} distribution")
            plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(
                self.config.figures_dir / f"vision_{name}_distribution.png",
                dpi=150,
            )
            plt.close()

    # ----------------------------------------------------------------- SPEECH
    def analyze_speech(self) -> None:
        path = self.config.transcripts_csv
        if not path.exists():
            logger.warning(
                "Transcripts CSV not found at '%s'. Skipping speech.", path
            )
            return

        df = pd.read_csv(path, encoding="utf-8-sig")
        logger.info("Loaded speech metadata for %d track(s).", len(df))
        self._add_summary("speech", "total_tracks", len(df))
        self._add_summary(
            "speech", "total_duration_s", round(float(df["duration_s"].sum()), 2)
        )
        self._add_summary(
            "speech", "avg_duration_s", round(float(df["duration_s"].mean()), 2)
        )

        # Transcript word/char counts if .txt files exist
        word_counts: list[int] = []
        char_counts: list[int] = []
        for _, row in df.iterrows():
            tid = str(row.get("track_id", ""))
            txt_path = self.config.transcripts_dir / f"{tid}.txt"
            if txt_path.exists():
                text = txt_path.read_text(encoding="utf-8")
                word_counts.append(len(text.split()))
                char_counts.append(len(text))

        if word_counts:
            self._add_summary(
                "speech",
                "avg_words_per_transcript",
                round(sum(word_counts) / len(word_counts), 1),
            )
            self._add_summary(
                "speech",
                "avg_chars_per_transcript",
                round(sum(char_counts) / len(char_counts), 1),
            )

        # Chart: durations per track
        plt.figure(figsize=(6, 4))
        plt.bar(df["track_id"].astype(str), df["duration_s"])
        plt.title("Speech: Audio Track Durations")
        plt.ylabel("Duration (s)")
        plt.tight_layout()
        plt.savefig(self.config.figures_dir / "speech_durations.png", dpi=150)
        plt.close()

    def run(self) -> Path:
        self.analyze_text()
        self.analyze_bonus()
        self.analyze_vision()
        self.analyze_speech()

        summary_df = pd.DataFrame(self.summary_rows)
        summary_df.to_csv(
            self.config.summary_csv, index=False, encoding="utf-8-sig"
        )
        logger.info(
            "Summary statistics saved to '%s' (%d rows).",
            self.config.summary_csv,
            len(summary_df),
        )
        return self.config.summary_csv


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse and visualise project results (text, bonus, vision, speech)."
    )
    parser.add_argument("--text-results", type=Path, default=DEFAULT_TEXT_RESULTS)
    parser.add_argument(
        "--challenger-results", type=Path, default=DEFAULT_CHALLENGER_RESULTS
    )
    parser.add_argument(
        "--bonus-disagreements", type=Path, default=DEFAULT_BONUS_DISAGREEMENTS
    )
    parser.add_argument(
        "--image-objects", type=Path, default=DEFAULT_IMAGE_OBJECTS
    )
    parser.add_argument(
        "--transcripts-csv", type=Path, default=DEFAULT_TRANSCRIPTS_CSV
    )
    parser.add_argument(
        "--transcripts-dir", type=Path, default=DEFAULT_TRANSCRIPTS_DIR
    )
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    config = AnalysisConfig(
        text_results=args.text_results,
        challenger_results=args.challenger_results,
        bonus_disagreements=args.bonus_disagreements,
        image_objects=args.image_objects,
        transcripts_csv=args.transcripts_csv,
        transcripts_dir=args.transcripts_dir,
        figures_dir=args.figures_dir,
        summary_csv=args.summary_csv,
    )
    try:
        ResultsAnalyzer(config).run()
    except Exception:
        logger.exception("Evaluation analysis failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())