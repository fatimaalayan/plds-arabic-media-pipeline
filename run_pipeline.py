"""Simple CLI entrypoint to run Project 1 pipeline stages."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

STAGES = {
    "clean": ["python", "src/scraping/merge_clean.py"],
    "text": ["python", "src/text/arabert_pipeline.py"],
    "vision": ["python", "src/vision/yolo_pipeline.py"],
    "speech": ["python", "src/speech/whisper_pipeline.py"],
    "evaluation": ["python", "src/evaluation/analyze_results.py"],
}


def run_stage(name: str) -> int:
    logger.info("Running stage: %s", name)
    return subprocess.run(STAGES[name]).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Project 1 pipeline stages.")
    parser.add_argument(
        "--stage",
        choices=list(STAGES) + ["all"],
        default="all",
        help="Which stage to run, or 'all'.",
    )
    args = parser.parse_args()

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for stage in stages:
        if run_stage(stage) != 0:
            logger.error("Stage '%s' failed.", stage)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())