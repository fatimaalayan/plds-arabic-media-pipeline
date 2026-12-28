# PLDS Arabic Media Pipeline — Project 1

**Course:** Programming Languages for Data Science (2026–2027)  
**Instructor:** Dr. Hussein Hazimeh  
**University:** Lebanese University  
**Project:** Project 1 — Specialised Models Pipeline (Text, Vision & Speech)  
**Platform:** YouTube  
**Topic:** Joe Hattab — Arabic/Lebanese public figure (travel and documentary content). The topic was approved by the instructor.

## What this project does

We built a small pipeline that collects Arabic YouTube content and runs a specialised model on each modality:

- **Text:** Arabic BERT-family models for sentiment analysis and Named Entity Recognition (NER)
- **Images:** YOLO object detection, with three attributes per object and Python classes
- **Speech:** Whisper Arabic speech-to-text

## Repo layout

```text
plds-arabic-media-pipeline/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- run_pipeline.py
|-- data/
|   |-- comments.csv          # 648 cleaned, anonymised Arabic comments
|   |-- raw/                  # raw Apify CSVs (local only)
|   |-- images/               # 10 images (local only)
|   `-- audio/                # 5 Arabic audio tracks, 16 kHz mono WAV (local only)
|-- src/
|   |-- scraping/
|   |   |-- scrape_youtube.py
|   |   `-- merge_clean.py
|   |-- text/
|   |   `-- arabert_pipeline.py
|   |-- vision/
|   |   `-- yolo_pipeline.py
|   |-- speech/
|   |   `-- whisper_pipeline.py
|   `-- evaluation/
|       `-- analyze_results.py
`-- outputs/
    |-- text_results.csv
    |-- text_results_arabert_challenger.csv
    |-- bonus_disagreements.csv
    |-- image_objects.json
    |-- annotated/
    |-- transcripts.csv
    |-- transcripts/
    `-- figures/
```

## Team and roles

**Fatima Alayan**
- Set up the repo, `.gitignore`, `.env.example`, `requirements.txt`
- Scraped comments with Apify (`src/scraping/scrape_youtube.py`)
- Cleaned, normalised, deduplicated and anonymised comments (`src/scraping/merge_clean.py`)
- Built Task 1.1 CAMeLBERT sentiment + NER pipeline (`src/text/arabert_pipeline.py`)
- Ran the bonus comparison (CAMeLBERT-DA vs AraBERT challenger)
- Prepared the 5 Arabic audio tracks (yt-dlp + ffmpeg, 16 kHz mono WAV)
- Finalised the vision CLI pipeline, Task 9 analysis and Task 10 integration/report

**Amar Khattab**
- Collected and prepared the 10 images (`data/images/`)
- Worked on the initial image cleaning and YOLO experiments (`imagecleaning.ipynb`, `Copy_of_yolomodel.ipynb`)
- Helped with project workflow and documentation

## 1. Data collection and cleaning

Comments were collected with the Apify actor `streamers/youtube-comments-scraper` using `apify-client`.

- Videos/Shorts scraped (7): `ad5_zfgCeW0`, `xyN1bmmNWBM`, `0KpeDhGL-HE`, `FYlU99NzkjQ`, `gaBOhioWsqU`, `rT17w0nRkn8`, `lDp9V9Y2TAI`
- Raw comments: 1,750
- Arabic comments (>= 2 Arabic chars): 657
- Final cleaned + anonymised: **648** (`data/comments.csv`)

Cleaning steps (`src/scraping/merge_clean.py`):
- drop duplicates by `comment_id` and by exact cleaned text
- remove empty comments, URLs, emoji-only / punctuation-only
- light Arabic normalisation (diacritics removal, common letter variants)
- anonymise usernames to `user_001`, `user_002`, ...
- final columns: `comment_id, post_id, date, likes, text, user_id`

Images: 10 frames from Joe Hattab videos.
Audio: 4 Shorts + a 2-minute segment from `lDp9V9Y2TAI`, converted to 16 kHz mono WAV (`track_01..05.wav`).

## 2. Task 1.1 — Text (CAMeLBERT)

- Sentiment model: `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
- NER model: `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` (PER, LOC, ORG, MISC)
- Parameters: `batch_size=16`, `max_length=128` (sentiment), `max_length=512` (NER), truncation, NER aggregation `first`

Sentiment on 648 comments:
- Positive: 346 (avg confidence 0.898)
- Negative: 176 (avg confidence 0.829)
- Neutral: 126 (avg confidence 0.731)

Limitations: 22 comments contain Latin script/Arabizi; short or sarcastic comments often get lower confidence.

Outputs:
- `outputs/text_results.csv`
- `outputs/figures/sentiment_distribution.png`
- `outputs/figures/top_10_entities_per_type.csv`
- `outputs/figures/top_entities_{PER,LOC,ORG,MISC}.png`

## 3. Bonus — CAMeLBERT vs AraBERT challenger

- Primary: `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
- Challenger: `randsalem/arabic-sentiment-compass-arabert`
- Agreement rate: 71.91% (466 / 648), disagreements: 182
- Distributions:
  - CAMeLBERT-DA: 346 positive / 176 negative / 126 neutral
  - AraBERT challenger: 434 positive / 125 negative / 89 neutral

Outputs:
- `outputs/text_results_arabert_challenger.csv`
- `outputs/bonus_disagreements.csv`
- `outputs/figures/bonus_sentiment_comparison.png`

Colab notebook (bonus): https://colab.research.google.com/drive/1A_-R_aEfbpiAIX-JlabZ5tBKRXb4_hEx?usp=sharing

## 4. Task 1.2 — Vision (YOLO)

- Model: YOLOv8 nano (`yolov8n.pt`)
- Up to 3 objects per image (instructor allowed 1 object per image if needed)
- For each object: `color` (dominant color of bbox), `size` (small / medium / large by box area ratio), `position` (left / center / right)
- `confidence` and `bbox` are kept but are not counted among the three attributes
- Each detection is an instance of `DetectedObject`; subclasses are generated dynamically with `type()` (bonus)

Outputs:
- `outputs/image_objects.json`
- `outputs/annotated/`

## 5. Task 1.3 — Speech (Whisper)

- 5 tracks, 16 kHz mono WAV
- Model: `faster-whisper` (`large-v3-turbo`), `language="ar"`, `vad_filter=True`
- Outputs:
  - `outputs/transcripts/track_01.txt` ... `track_05.txt`
  - `outputs/transcripts.csv` with columns `track_id, duration_s, detected_language, model_size, processing_time_s`

Note: audio is mainly Lebanese Arabic with some English code-switching; transcripts may include Latin tokens or transliterations.

## 6. Task 9 — Analysis and charts

`src/evaluation/analyze_results.py` uses Pandas and Matplotlib to build:
- `outputs/figures/summary_statistics.csv`
- charts for sentiment, entity types, vision attributes and speech durations

## Setup and run

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` from `.env.example` and add `APIFY_TOKEN` (never commit `.env`).

Main commands:

```bash
python src/scraping/scrape_youtube.py --urls "VIDEO_URL" --max-comments 250 --output data/raw/batch.csv
python src/scraping/merge_clean.py
python src/text/arabert_pipeline.py
python src/vision/yolo_pipeline.py --images-dir data/images --conf 0.15
python src/speech/whisper_pipeline.py
python src/evaluation/analyze_results.py
python run_pipeline.py --stage all
```

Workflow note: downloading and preprocessing media was more reliable locally (VS Code + PowerShell with `yt-dlp`, Deno runtime and `ffmpeg`), while running heavy fixed models (CAMeLBERT, Whisper, YOLO) was much faster on Google Colab (T4 GPU) using the same `.py` modules from this repo.

## AI assistance

AI assistants (Claude and ChatGPT) were used to help with model comparison research, drafting some code, and reviewing documentation. The data collection, execution, validation and interpretation of results were done by the team, and each member can explain their part of the code.

Only public YouTube content was used, and usernames were anonymised.