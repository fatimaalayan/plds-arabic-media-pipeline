# PLDS Arabic Media Pipeline — Project 1

**Course:** Programming Languages for Data Science (2026–2027)  
**Instructor:** Dr. Hussein Hazimeh  
**University:** Lebanese University  
**Project:** Project 1 — Specialised Models Pipeline (Text, Vision & Speech)  
**Platform:** YouTube  
**Topic:** Joe Hattab, an Arabic/Lebanese public figure (travel and documentary content). The topic was approved by the instructor.

## Overview

This is our code for Project 1. We use a separate model for each type of data:

- **Text:** Arabic BERT-family models for sentiment analysis and Named Entity Recognition (NER)
- **Images:** YOLO for object detection, with Python classes for extracting attributes
- **Speech:** Whisper for Arabic speech-to-text

## Tasks

| Task | Description | Status |
|---|---|---|
| 1.1 | Text: Arabic sentiment analysis and NER with CAMeLBERT | Done — `src/text/arabert_pipeline.py` |
| 1.2 | Vision: object detection and attribute extraction | In progress (10 images collected) |
| 1.3 | Speech: Arabic speech-to-text | Audio prep Done (5 WAV tracks) — Whisper transcription in progress |

**Bonus:** We compare CAMeLBERT-DA with an AraBERT sentiment challenger model.

## Repository Structure

```text
plds-arabic-media-pipeline/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- data/
|   |-- comments.csv          # 648 cleaned, anonymized Arabic comments
|   |-- raw/                  # raw Apify CSVs (local only, gitignored)
|   |-- images/               # 10 images for YOLO (local only, gitignored)
|   `-- audio/                # 5 Arabic audio tracks (local only, gitignored)
|-- src/
|   |-- scraping/
|   |   |-- scrape_youtube.py
|   |   `-- merge_clean.py
|   |-- text/
|   |   `-- arabert_pipeline.py
|   `-- ...
`-- outputs/
    |-- text_results.csv
    |-- text_results_arabert_challenger.csv
    |-- bonus_disagreements.csv
    `-- figures/
```

## Team & Roles

**Fatima Alayan**

- Set up the project and repository (`.gitignore`, `.env.example`, `requirements.txt`)
- Collected the data with Apify (`src/scraping/scrape_youtube.py`)
- Cleaned, normalized, deduplicated and anonymized the Arabic comments (`src/scraping/merge_clean.py`)
- Built the Task 1.1 sentiment and NER pipeline with CAMeLBERT (`src/text/arabert_pipeline.py`)
- Did the bonus comparison between CAMeLBERT-DA and the AraBERT challenger
- Prepared the 5 Arabic audio tracks for Task 1.3 (downloaded with `yt-dlp`, converted with `ffmpeg` to 16 kHz mono WAV)

**Amar Khattab**

- Worked with Fatima on the project workflow and documentation
- Collected and prepared the 10-image dataset for the vision task (`data/images/`)

## 1. Data Acquisition & Cleaning (Apify)

Comments were collected in Python using `apify-client` and the `streamers/youtube-comments-scraper` actor.

- **Videos / Shorts scraped (7):** `ad5_zfgCeW0`, `xyN1bmmNWBM`, `0KpeDhGL-HE`, `FYlU99NzkjQ`, `gaBOhioWsqU`, `rT17w0nRkn8`, `lDp9V9Y2TAI`
- **Raw comments:** 1,750
- **Arabic comments (≥ 2 Arabic characters):** 657
- **Final cleaned and anonymized dataset:** 648 comments (`data/comments.csv`)

**Processing steps (`src/scraping/merge_clean.py`):**

- Deduplication by `comment_id` and by exact cleaned text
- Removal of empty comments, URLs, and emoji/punctuation-only entries
- Light Arabic normalization (removing diacritics and normalizing common letter variants)
- Username anonymization (`user_001`, `user_002`, ...)
- Output schema: `comment_id, post_id, date, likes, text, user_id` (UTF-8-SIG)

## 2. Task 1.1 — Text Modelling (CAMeLBERT)

- **Sentiment model:** `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
- **NER model:** `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` (PER, LOC, ORG, MISC)
- **Parameters:** `batch_size=16`, `max_length=128` (sentiment), `max_length=512` (NER), truncation enabled, NER aggregation set to `first`.

**Sentiment results (648 comments):**

- Positive: 346 (avg confidence 0.898)
- Negative: 176 (avg confidence 0.829)
- Neutral: 126 (avg confidence 0.731)

**Observed limitations:** 22 comments contain Latin script/Arabizi, and short or sarcastic comments tend to have lower confidence scores.

**Saved outputs:**

- `outputs/text_results.csv` (`comment_id, text, sentiment, sentiment_score, entities`)
- `outputs/figures/sentiment_distribution.png`
- `outputs/figures/top_10_entities_per_type.csv`
- `outputs/figures/top_entities_{PER,LOC,ORG,MISC}.png`

## 3. Bonus — Sentiment Model Comparison

To evaluate an alternative specialized model on the same dataset:

- **Primary model:** `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
- **Challenger model:** `randsalem/arabic-sentiment-compass-arabert`
- **Agreement rate:** 71.91% (466 / 648), **Disagreements:** 182
- **Distributions:**
  - CAMeLBERT-DA: 346 positive / 176 negative / 126 neutral
  - AraBERT challenger: 434 positive / 125 negative / 89 neutral

**Saved outputs:**

- `outputs/text_results_arabert_challenger.csv`
- `outputs/bonus_disagreements.csv`
- `outputs/figures/bonus_sentiment_comparison.png`

**Colab notebook:** https://colab.research.google.com/drive/1A_-R_aEfbpiAIX-JlabZ5tBKRXb4_hEx?usp=sharing

## 4. Tasks 1.2 & 1.3 — Vision & Speech

- **Task 1.2 (Images / YOLO):** 10 images collected in `data/images/` (each with at least 3 distinct objects). Detection with YOLO, 3 attributes (`color`, `size`, `position`), and Python classes (`DetectedObject` + dynamically generated subclasses via `type()`) are being integrated into `src/vision/`.
- **Task 1.3 (Speech / Whisper):**
  - **Audio preparation (Done):** 5 Arabic audio tracks saved in `data/audio/` as 16 kHz mono WAV (`track_01.wav` to `track_05.wav`). Sources: 4 YouTube Shorts (`ad5_zfgCeW0`, `xyN1bmmNWBM`, `FYlU99NzkjQ`, `0KpeDhGL-HE`) + a 2-minute segment (starting at `00:01:00`) from the long video `lDp9V9Y2TAI`.
  - **Track durations:** `65.2s`, `78.5s`, `109.1s`, `82.4s`, `120.0s` (all within the 30s–5min requirement).
  - **Whisper transcription:** `src/speech/` integration and transcription outputs (`outputs/transcripts/*.txt` and `outputs/transcripts.csv`) in progress on Google Colab.

## Setup & Running

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a local `.env` file based on `.env.example` and add your `APIFY_TOKEN`. Never commit `.env` to Git.

**Main commands:**

```bash
# Scrape comments from YouTube via Apify
python src/scraping/scrape_youtube.py --urls "VIDEO_URL" --max-comments 250 --output data/raw/batch.csv

# Merge, clean, normalize, and anonymize comments
python src/scraping/merge_clean.py

# Run CAMeLBERT sentiment and NER pipeline
python src/text/arabert_pipeline.py
```

**Execution & Workflow note (VS Code vs Google Colab):**

- **Local (VS Code / PowerShell):** downloading YouTube comments/audio and preprocessing media (`yt-dlp` with Deno + `curl_cffi` impersonation, `ffmpeg` conversion to 16 kHz mono WAV) was performed locally because local/residential connections avoid cloud IP bot checks.
- **Google Colab (T4 GPU):** heavy fixed pretrained model inference (CAMeLBERT, and next Whisper/YOLO) was executed on Google Colab using the exact same `.py` modules from this repository, and the generated outputs were added back to the project.

## Model Versions & Reproducibility

- Text models: `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`, `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner`
- Challenger model: `randsalem/arabic-sentiment-compass-arabert`
- Fixed preprocessing, batch size, truncation length, and deterministic anonymization mapping by sorted `comment_id`
- Audio preprocessing: 16 kHz mono WAV, 5 tracks (30s–5min)

## AI Assistance / Acknowledgments

We used AI assistants (Claude and ChatGPT) for model comparison research, code drafting and documentation review. The pipeline architecture, data collection, execution, validation, and interpretation of results were carried out by the team, and every member can explain the code and outputs. Only public YouTube content was collected, and all usernames were anonymized.
