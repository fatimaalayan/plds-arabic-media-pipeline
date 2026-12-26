"""Merge, clean, normalise, and anonymise raw YouTube comments.

Reads all raw CSV batches from data/raw/, removes duplicates and non-Arabic or
emoji-only rows, removes URLs, applies light Arabic normalisation, anonymises
authors deterministically (user_001, ...), and writes data/comments.csv.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
MULTI_SPACE_RE = re.compile(r"\s+")

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUTPUT_PATH = Path("data/comments.csv")
REQUIRED_COLUMNS = ("comment_id", "author", "comment_text")


@dataclass(frozen=True)
class CleanConfig:
    """Configuration for the comment cleaning pipeline."""

    raw_dir: Path = DEFAULT_RAW_DIR
    output_path: Path = DEFAULT_OUTPUT_PATH
    min_arabic_chars: int = 2


@dataclass(frozen=True)
class CleanStats:
    """Summary statistics reported after cleaning."""

    raw_rows: int
    after_id_dedupe: int
    after_text_filter: int
    after_text_dedupe: int


def normalize_arabic(text: str) -> str:
    """Apply light Arabic normalisation and remove URLs/diacritics."""
    text = URL_RE.sub(" ", text)
    text = DIACRITICS_RE.sub("", text)
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return MULTI_SPACE_RE.sub(" ", text).strip()


def arabic_char_count(text: str) -> int:
    """Count Arabic letters in a string."""
    return len(ARABIC_RE.findall(text))


def is_usable_text(text: Any, min_arabic_chars: int = 2) -> bool:
    """Return True if text is non-empty and contains enough Arabic letters.

    This implicitly rejects empty, emoji-only, punctuation-only, and URL-only
    comments after normalisation.
    """
    if not isinstance(text, str):
        return False
    cleaned = normalize_arabic(text)
    if not cleaned:
        return False
    return arabic_char_count(cleaned) >= min_arabic_chars


class CommentCleaner:
    """Loads raw CSV batches, cleans comments, and exports final CSV."""

    def __init__(self, config: CleanConfig) -> None:
        self.config = config

    def load_raw(self) -> pd.DataFrame:
        """Read and concatenate all CSV files in the raw directory."""
        files = sorted(self.config.raw_dir.glob("*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No raw CSV files found in '{self.config.raw_dir}'."
            )

        frames: list[pd.DataFrame] = []
        for path in files:
            df = pd.read_csv(path, encoding="utf-8-sig")
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(
                    f"CSV '{path}' is missing required columns: {missing}"
                )
            df["source_file"] = path.name
            frames.append(df)
            logger.info("Loaded %d rows from '%s'.", len(df), path)

        merged = pd.concat(frames, ignore_index=True)
        logger.info("Total raw rows before cleaning: %d.", len(merged))
        return merged

    @staticmethod
    def _extract_post_id(row: pd.Series) -> str:
        """Derive a post/video identifier from video_id or video_url."""
        vid = row.get("video_id")
        if isinstance(vid, str) and vid.strip() and vid.strip().lower() != "nan":
            return vid.strip()

        url = str(row.get("video_url") or "")
        match = re.search(r"(?:shorts/|watch\?v=)([A-Za-z0-9_-]{6,})", url)
        if match:
            return match.group(1)
        return "unknown_post"

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleanStats]:
        """Deduplicate, filter Arabic text, normalise, and anonymise authors."""
        working = df.copy()
        raw_rows = len(working)

        # Drop rows without comment_id and deduplicate by comment_id
        working = working.dropna(subset=["comment_id"])
        working["comment_id"] = working["comment_id"].astype(str).str.strip()
        working = working[working["comment_id"] != ""]
        working = working.drop_duplicates(subset=["comment_id"], keep="first")
        after_id_dedupe = len(working)

        # Clean and filter comment text
        working["text"] = (
            working["comment_text"].fillna("").astype(str).map(normalize_arabic)
        )
        working = working[
            working["text"].map(
                lambda t: is_usable_text(t, self.config.min_arabic_chars)
            )
        ].copy()
        after_text_filter = len(working)

        # Drop exact duplicate cleaned texts
        working = working.drop_duplicates(subset=["text"], keep="first")
        after_text_dedupe = len(working)

        # Deterministic anonymisation by sorted comment_id
        working = working.sort_values("comment_id").reset_index(drop=True)
        authors = working["author"].fillna("unknown").astype(str).unique()
        author_map = {
            author: f"user_{idx:03d}"
            for idx, author in enumerate(authors, start=1)
        }
        working["user_id"] = (
            working["author"].fillna("unknown").astype(str).map(author_map)
        )

        # Build project schema
        working["post_id"] = working.apply(self._extract_post_id, axis=1)
        working["date"] = (
            working.get("published_time", pd.Series("", index=working.index))
            .fillna("")
            .astype(str)
        )
        working["likes"] = (
            pd.to_numeric(
                working.get("likes", pd.Series(0, index=working.index)),
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

        final = working[
            ["comment_id", "post_id", "date", "likes", "text", "user_id"]
        ].reset_index(drop=True)

        stats = CleanStats(
            raw_rows=raw_rows,
            after_id_dedupe=after_id_dedupe,
            after_text_filter=after_text_filter,
            after_text_dedupe=after_text_dedupe,
        )
        logger.info(
            "Cleaning stats | raw=%d | after_id_dedupe=%d | "
            "after_arabic_filter=%d | after_text_dedupe=%d",
            stats.raw_rows,
            stats.after_id_dedupe,
            stats.after_text_filter,
            stats.after_text_dedupe,
        )
        return final, stats

    def run(self) -> Path:
        """Execute load -> clean -> save pipeline."""
        raw_df = self.load_raw()
        clean_df, _ = self.clean(raw_df)
        if clean_df.empty:
            raise RuntimeError("Cleaning produced 0 usable comments.")
        if clean_df["comment_id"].duplicated().any():
            raise RuntimeError("Duplicate comment_id values remain.")
        if clean_df["user_id"].str.startswith("user_").all() is False:
            raise RuntimeError("Anonymisation check failed.")

        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(self.config.output_path, index=False, encoding="utf-8-sig")
        logger.info(
            "Saved %d cleaned comment(s) to '%s'.",
            len(clean_df),
            self.config.output_path,
        )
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
        description="Merge, clean, and anonymise raw YouTube comments."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw CSV batches.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for cleaned comments CSV.",
    )
    parser.add_argument(
        "--min-arabic-chars",
        type=int,
        default=2,
        help="Minimum number of Arabic letters required per comment.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console logging verbosity.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    configure_logging(args.log_level)
    config = CleanConfig(
        raw_dir=args.raw_dir,
        output_path=args.output,
        min_arabic_chars=args.min_arabic_chars,
    )
    try:
        CommentCleaner(config).run()
    except Exception:
        logger.exception("Comment cleaning failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())