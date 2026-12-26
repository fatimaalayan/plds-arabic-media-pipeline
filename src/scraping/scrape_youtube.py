"""YouTube Shorts/video comment scraper using the Apify API.

Reads configuration from environment variables and CLI arguments, fetches
comments for one or more YouTube URLs, and writes raw records to a UTF-8-SIG
encoded CSV file for downstream cleaning and multimodal analysis.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from apify_client import ApifyClient
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_URLS: tuple[str, ...] = (
    "https://youtube.com/shorts/ad5_zfgCeW0?si=T-i3kpA9yMrthNuK",
)
DEFAULT_OUTPUT_PATH = Path("data/joe_hattab_raw.csv")
DEFAULT_ACTOR_ID = "streamers/youtube-comments-scraper"


@dataclass(frozen=True)
class ScraperConfig:
    """Configuration for the YouTube comment scraper.

    Attributes:
        apify_token: Apify API token loaded from the environment.
        actor_id: Apify Actor ID to execute.
        urls: Tuple of YouTube video or Shorts URLs to scrape.
        max_comments: Maximum number of comments requested per video.
        output_path: Destination CSV path for raw scraped data.
        timeout_secs: Optional actor execution timeout in seconds.
    """

    apify_token: str = field(repr=False)
    actor_id: str
    urls: tuple[str, ...]
    max_comments: int
    output_path: Path
    timeout_secs: int | None = None

    def __post_init__(self) -> None:
        if not self.apify_token.strip():
            raise ValueError("APIFY_TOKEN must be a non-empty string.")
        if not self.actor_id.strip():
            raise ValueError("actor_id must be a non-empty string.")
        if not self.urls:
            raise ValueError("At least one YouTube URL must be provided.")
        if self.max_comments <= 0:
            raise ValueError("max_comments must be a positive integer.")


class YouTubeCommentScraper:
    """Fetches YouTube comments via Apify and exports them to CSV."""

    def __init__(self, config: ScraperConfig) -> None:
        """Initialize the scraper with a validated configuration.

        Args:
            config: Immutable scraper configuration instance.
        """
        self.config = config
        self.client = ApifyClient(config.apify_token)

    def _build_run_input(self) -> dict[str, Any]:
        """Build the payload passed to the Apify Actor.

        Returns:
            Dictionary payload matching the actor input schema.
        """
        return {
            "startUrls": [{"url": url} for url in self.config.urls],
            "maxComments": self.config.max_comments,
        }

    @staticmethod
    def _extract_field(obj: Any, key: str) -> Any:
        """Read a field from a dict, SDK/Pydantic object, or snake_case fallback."""
        if obj is None:
            return None

        snake_key = "".join(
            f"_{ch.lower()}" if ch.isupper() else ch for ch in key
        ).lstrip("_")
        candidates = (key, snake_key) if snake_key != key else (key,)

        if isinstance(obj, dict):
            for candidate in candidates:
                if candidate in obj and obj[candidate] is not None:
                    return obj[candidate]
            return None

        for candidate in candidates:
            value = getattr(obj, candidate, None)
            if value is not None:
                return value

        model_dump = getattr(obj, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            if isinstance(dumped, dict):
                for candidate in candidates:
                    if candidate in dumped and dumped[candidate] is not None:
                        return dumped[candidate]

        return None

    @staticmethod
    def _to_dict(item: Any) -> dict[str, Any]:
        """Convert a dataset item (dict or Pydantic model) into a plain dict."""
        if isinstance(item, dict):
            return item
        model_dump = getattr(item, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            if isinstance(dumped, dict):
                return dumped
        return dict(item)

    def fetch_comments(self) -> list[dict[str, Any]]:
        """Run the Apify Actor and collect all items from its default dataset.

        Returns:
            List of raw item dictionaries returned by the dataset.

        Raises:
            RuntimeError: If the actor run does not return a dataset ID.
        """
        run_input = self._build_run_input()
        logger.info(
            "Starting Apify actor '%s' for %d URL(s) (max_comments=%d).",
            self.config.actor_id,
            len(self.config.urls),
            self.config.max_comments,
        )

        call_kwargs: dict[str, Any] = {"run_input": run_input}
        if self.config.timeout_secs is not None:
            call_kwargs["timeout_secs"] = self.config.timeout_secs

        run = self.client.actor(self.config.actor_id).call(**call_kwargs)
        dataset_id = self._extract_field(run, "defaultDatasetId")
        if not run or not dataset_id:
            raise RuntimeError(
                f"Apify actor '{self.config.actor_id}' failed to return a defaultDatasetId."
            )

        logger.info("Fetching items from dataset '%s'.", dataset_id)
        items = [
            self._to_dict(item)
            for item in self.client.dataset(str(dataset_id)).iterate_items()
        ]
        logger.info("Retrieved %d raw comment record(s).", len(items))
        return items

    @staticmethod
    def _first_non_null(raw: dict[str, Any], keys: tuple[str, ...]) -> Any:
        """Return the first non-None value found across candidate keys.

        Args:
            raw: Raw dictionary item from Apify dataset.
            keys: Ordered tuple of candidate field names.

        Returns:
            First non-None value, or None if none exist.
        """
        for key in keys:
            value = raw.get(key)
            if value is not None:
                return value
        return None

    @classmethod
    def _normalize_record(cls, raw: dict[str, Any], scraped_at: str) -> dict[str, Any]:
        """Map common Apify YouTube comment fields into a consistent schema.

        Args:
            raw: Raw dictionary item from Apify dataset.
            scraped_at: ISO-8601 UTC timestamp for the scrape batch.

        Returns:
            Flat dictionary with standardized column names.
        """
        return {
            "comment_id": cls._first_non_null(raw, ("cid", "id", "commentId")),
            "video_id": cls._first_non_null(raw, ("videoId",)),
            "video_url": cls._first_non_null(raw, ("pageUrl", "videoUrl", "url")),
            "video_title": cls._first_non_null(raw, ("title", "videoTitle")),
            "author": cls._first_non_null(raw, ("author", "authorName")),
            "comment_text": cls._first_non_null(raw, ("comment", "text")),
            "published_time": cls._first_non_null(
                raw, ("publishedTimeText", "publishedAt")
            ),
            "likes": cls._first_non_null(raw, ("voteCount", "likes")),
            "reply_count": cls._first_non_null(raw, ("replyCount",)),
            "scraped_at": scraped_at,
        }

    def save_to_csv(self, records: list[dict[str, Any]]) -> Path:
        """Normalize and write records to the configured CSV file.

        Args:
            records: Raw dataset items returned by Apify.

        Returns:
            Path to the written CSV file.
        """
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        scraped_at = datetime.now(timezone.utc).isoformat()
        normalized = [self._normalize_record(item, scraped_at) for item in records]
        columns = [
            "comment_id",
            "video_id",
            "video_url",
            "video_title",
            "author",
            "comment_text",
            "published_time",
            "likes",
            "reply_count",
            "scraped_at",
        ]
        df = pd.DataFrame(normalized, columns=columns)
        df.to_csv(self.config.output_path, index=False, encoding="utf-8-sig")
        logger.info(
            "Saved %d row(s) to '%s' (encoding=utf-8-sig).",
            len(df),
            self.config.output_path,
        )
        return self.config.output_path

    def run(self) -> Path:
        """Execute the full fetch-and-save pipeline.

        Returns:
            Path to the generated CSV file.
        """
        records = self.fetch_comments()
        return self.save_to_csv(records)


def configure_logging(level: str = "INFO") -> None:
    """Configure structured console logging.

    Args:
        level: Logging level name (e.g., INFO, DEBUG, WARNING).
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(
        description="Scrape YouTube Shorts/video comments via Apify to CSV."
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        default=list(DEFAULT_URLS),
        help="One or more YouTube video or Shorts URLs.",
    )
    parser.add_argument(
        "--actor-id",
        default=None,
        help="Apify Actor ID (overrides APIFY_YOUTUBE_ACTOR_ID env var).",
    )
    parser.add_argument(
        "--max-comments",
        type=int,
        default=200,
        help="Maximum number of comments to request per video.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV file path (default: data/joe_hattab_raw.csv).",
    )
    parser.add_argument(
        "--timeout-secs",
        type=int,
        default=None,
        help="Optional Apify actor timeout in seconds.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console logging verbosity.",
    )
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> ScraperConfig:
    """Build a validated ScraperConfig from .env, environment, and CLI args.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Validated ScraperConfig instance.

    Raises:
        EnvironmentError: If APIFY_TOKEN is missing from the environment.
    """
    load_dotenv()
    token = os.getenv("APIFY_TOKEN", "").strip()
    if not token:
        raise EnvironmentError(
            "Missing APIFY_TOKEN. Set it in your local .env file or environment."
        )

    actor_id = (
        args.actor_id
        or os.getenv("APIFY_YOUTUBE_ACTOR_ID", "").strip()
        or DEFAULT_ACTOR_ID
    )
    return ScraperConfig(
        apify_token=token,
        actor_id=actor_id,
        urls=tuple(dict.fromkeys(url.strip() for url in args.urls if url.strip())),
        max_comments=args.max_comments,
        output_path=args.output,
        timeout_secs=args.timeout_secs,
    )


def main() -> int:
    """CLI entrypoint for the YouTube comment scraper.

    Returns:
        Process exit code (0 on success, 1 on failure).
    """
    args = parse_args()
    configure_logging(args.log_level)

    try:
        config = load_config(args)
        scraper = YouTubeCommentScraper(config)
        scraper.run()
    except Exception:
        logger.exception("YouTube comment scraping failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())