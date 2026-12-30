# PLDS Arabic Media Pipeline — Project 1

**Course:** Programming Languages for Data Science (2026–2027)  
**Instructor:** Dr. Hussein Hazimeh  
**University:** Lebanese University  
**Project:** Project 1 — Specialised Models Pipeline (Text, Vision & Speech)  
**Platform:** YouTube  
**Topic:** Arabic/Lebanese Travel, Culture & Public Figures on YouTube (centered on Joe Hattab's travel/documentary content and related Arabic travel/culture visuals). The topic was approved by the instructor.

---

## What this project does

We built a small pipeline that collects Arabic YouTube content and runs a specialised model on each modality:

- **Text:** Arabic BERT-family models for sentiment analysis and Named Entity Recognition (NER)
- **Images:** YOLO object detection with three computed attributes per object and Python classes
- **Speech:** Whisper Arabic speech-to-text on 16 kHz mono audio

All main pipeline stages are Python `.py` modules run from the command line. We also added a small evaluation step (Pandas + Matplotlib) that summarises results and generates charts, plus a bonus comparison between two Arabic sentiment models.

---

## Repository layout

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
|-- outputs/
|   |-- text_results.csv
|   |-- text_results_arabert_challenger.csv
|   |-- bonus_disagreements.csv
|   |-- image_objects.json
|   |-- annotated/            # 10 annotated JPGs
|   |-- transcripts.csv
|   |-- transcripts/          # track_01.txt ... track_05.txt
|   `-- figures/              # charts + summary_statistics.csv
`-- report/
    `-- report.md
```

---

## Team and roles

**Fatima Alayan**
- Set up the repo, `.gitignore`, `.env.example`, `requirements.txt`
- Scraped comments with Apify (`src/scraping/scrape_youtube.py`)
- Cleaned, normalised, deduplicated and anonymised comments (`src/scraping/merge_clean.py`)
- Built the Task 1.1 CAMeLBERT sentiment + NER pipeline (`src/text/arabert_pipeline.py`)
- Ran the bonus comparison (CAMeLBERT-DA vs AraBERT challenger)
- Prepared the 5 Arabic audio tracks (`yt-dlp` + `ffmpeg` → 16 kHz mono WAV)
- Built the Task 9 evaluation module and Task 10 integration (`analyze_results.py`, `run_pipeline.py`, report)
- Finalised the vision CLI pipeline and managed the repo / Notion workspace

**Amar Khattab**
- Collected and prepared the 10-image dataset (`data/images/`)
- Worked on initial image cleaning and YOLO experiments (`imagecleaning.ipynb`, `Copy_of_yolomodel.ipynb`)
- Ran Whisper transcription and generated the annotated images
- Helped with project workflow and documentation

---

## 1. Data acquisition and cleaning

### Text (Apify)

Comments were collected with the Apify actor `streamers/youtube-comments-scraper` using the Python `apify-client`.

- **Videos / Shorts scraped (7):** `ad5_zfgCeW0`, `xyN1bmmNWBM`, `0KpeDhGL-HE`, `FYlU99NzkjQ`, `gaBOhioWsqU`, `rT17w0nRkn8`, `lDp9V9Y2TAI`
- **Raw comments:** 1,750
- **Arabic comments (≥ 2 Arabic characters):** 657
- **Final cleaned + anonymised:** **648** (`data/comments.csv`)

Cleaning steps (`src/scraping/merge_clean.py`):
- Drop duplicates by `comment_id` and by exact cleaned text
- Remove empty comments, URLs, emoji-only / punctuation-only rows
- Light Arabic normalisation (diacritics removal, common letter variants: `أ/إ/آ → ا`, `ى → ي`, `ة → ه`)
- Anonymise usernames to `user_001`, `user_002`, ...
- Final schema: `comment_id, post_id, date, likes, text, user_id`

### Images

10 images collected in `data/images/` (JPEG, RGB, 360×640, 0 corrupted). The instructor confirmed that 1 detected object per image is acceptable when fewer than 3 objects are visible; the pipeline still keeps up to 3 objects per image when available.

### Audio

5 Arabic audio tracks prepared in `data/audio/` as **16 kHz mono WAV** (`track_01.wav` … `track_05.wav`):

- `track_01.wav` — 60.0 s (segment from `lDp9V9Y2TAI`)
- `track_02.wav` — 60.0 s (segment from `lDp9V9Y2TAI`)
- `track_03.wav` — 75.0 s (segment from `lDp9V9Y2TAI`, replaced after hallucination on an earlier clip)
- `track_04.wav` — 82.41 s (Short)
- `track_05.wav` — 120.0 s (Short)

Language: mainly Lebanese Arabic with occasional English code-switching (loanwords / brand names).

---

## 2. Task 1.1 — Text (CAMeLBERT)

- **Sentiment model:** `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
- **NER model:** `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` (PER, LOC, ORG, MISC)
- **Parameters:** `batch_size=16`, `max_length=128` (sentiment), `max_length=512` (NER), `truncation=True`, NER `aggregation_strategy="first"`

**Sentiment results (648 comments):**

| Sentiment | Count | Avg. confidence |
|---|---:|---:|
| Positive | 346 | 0.898 |
| Negative | 176 | 0.829 |
| Neutral  | 126 | 0.731 |

**NER totals:** LOC 319, MISC 161, PER 67, ORG 11.

**Limitations:** 22 comments contain Latin script/Arabizi; short or sarcastic comments tend to get lower confidence.

**Outputs:**
- `outputs/text_results.csv`
- `outputs/figures/sentiment_distribution.png`
- `outputs/figures/top_10_entities_per_type.csv`
- `outputs/figures/top_entities_{PER,LOC,ORG,MISC}.png`

---

## 3. Bonus — CAMeLBERT vs AraBERT challenger

We compared `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` against `randsalem/arabic-sentiment-compass-arabert` on the same 648 comments:

- **Agreement rate:** 71.91% (466 / 648), **Disagreements:** 182
- **Distributions:**
  - CAMeLBERT-DA: 346 positive / 176 negative / 126 neutral
  - AraBERT challenger: 434 positive / 125 negative / 89 neutral

Disagreements mainly involved short, sarcastic, or dialectal/Arabizi comments.

**Outputs:**
- `outputs/text_results_arabert_challenger.csv`
- `outputs/bonus_disagreements.csv`
- `outputs/figures/bonus_sentiment_comparison.png`

**Colab notebook (bonus):** https://colab.research.google.com/drive/1A_-R_aEfbpiAIX-JlabZ5tBKRXb4_hEx?usp=sharing

---

## 4. Task 1.2 — Vision (YOLO)

- **Model:** YOLOv8 nano (`yolov8n.pt`, Ultralytics)
- Up to **3 objects per image** (conf threshold 0.15)
- For every detected object we compute **3 attributes in Python**:
  - `color` — dominant RGB inside the bounding box, mapped to a colour name using a small reference palette
  - `size` — `small / medium / large` based on the bbox area ratio relative to the image area
  - `position` — `left / center / right` based on the bbox horizontal centre
- `confidence` and `bbox` are kept for each object but are **not** counted among the three attributes.
- **OOP design:** each detection is an instance of the base dataclass `DetectedObject` (`__repr__` + `to_dict()`). Per-label subclasses (`Person`, `Boat`, `Bench`, …) are generated dynamically via `type()` — which also covers the bonus requirement.

**Outputs:**
- `outputs/image_objects.json`
- `outputs/annotated/` (10 annotated JPGs)

---

## 5. Task 1.3 — Speech (Whisper)

- **Model:** `faster-whisper` with `large-v3-turbo`, `language="ar"`, `beam_size=5`, `vad_filter=True`, `condition_on_previous_text=False`
- Run on Google Colab (T4 GPU, or CPU fallback with `int8` for small segments)
- Since the audio is mainly Lebanese Arabic with some English words, transcripts may include Latin tokens or transliterations.

**Outputs:**
- `outputs/transcripts/track_01.txt` … `track_05.txt`
- `outputs/transcripts.csv` — columns: `track_id, duration_s, detected_language, model_size, processing_time_s`

---

## 6. Task 9 — Analysis and visualisation

`src/evaluation/analyze_results.py` uses **Pandas + Matplotlib** to build a consolidated summary and charts:

- `outputs/figures/summary_statistics.csv` (text, bonus, vision and speech metrics)
- Charts for sentiment, entity types, vision attributes (color / size / position / label), and speech durations

Missing modalities are skipped with a warning, so the script works even if a modality has not been produced yet.

---

## 7. Task 10 — Integration

`run_pipeline.py` is a small CLI wrapper around the stages:

```bash
python run_pipeline.py --stage clean
python run_pipeline.py --stage text
python run_pipeline.py --stage vision
python run_pipeline.py --stage speech
python run_pipeline.py --stage evaluation
python run_pipeline.py --stage all
```

---

## Setup and run

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a local `.env` file based on `.env.example` and add `APIFY_TOKEN` (never commit `.env`).

**Main commands:**

```bash
# 1) Scrape comments from YouTube via Apify
python src/scraping/scrape_youtube.py --urls "VIDEO_URL" --max-comments 250 --output data/raw/batch.csv

# 2) Merge, clean, normalise, and anonymise
python src/scraping/merge_clean.py

# 3) CAMeLBERT sentiment + NER
python src/text/arabert_pipeline.py

# 4) YOLO detection on the 10 images
python src/vision/yolo_pipeline.py --images-dir data/images --conf 0.15

# 5) Whisper transcription on the 5 audio tracks
python src/speech/whisper_pipeline.py

# 6) Evaluation + charts
python src/evaluation/analyze_results.py

# 7) Run everything via the wrapper
python run_pipeline.py --stage all
```

**Workflow note (VS Code vs Google Colab):**
- Downloading YouTube comments/audio and media preprocessing was more reliable **locally** (VS Code + PowerShell with `yt-dlp`, Deno runtime and `ffmpeg`) because YouTube sometimes blocks cloud IPs with bot checks.
- Running heavy fixed models (CAMeLBERT, YOLO, Whisper) was much faster on **Google Colab (T4 GPU)** using the exact same `.py` modules from this repo.

---

## Limitations

- **Informal text:** comments are short, noisy, and sometimes sarcastic; 22 contain Latin script/Arabizi which lowers confidence.
- **NER domain shift:** the NER model was trained mainly on MSA news, so dialectal names/places may be missed.
- **Vision limits:** some images have very few visible objects; one image had zero detections at the default threshold (0.15).
- **Bilingual audio:** audio is mainly Lebanese Arabic with English code-switching; forcing `language="ar"` can produce transliterations or leave Latin words as-is.
- **Dataset size:** 648 comments, 10 images, 5 audio tracks — enough for a course project, not for generalisable benchmarks.

---

## Reproducibility

- Python 3.12, dependencies in `requirements.txt`
- Model IDs and parameters are listed in this README and in the Notion Model Log
- Deterministic steps (sorting by `comment_id`, fixed thresholds, fixed anonymisation mapping)
- API keys stored in `.env` (never committed)
- Only public YouTube content used; usernames anonymised

---

## AI assistance

AI assistants (Claude and ChatGPT) were used to help with model comparison research (CAMeLBERT vs AraBERT), drafting some code, and reviewing documentation. The data collection, execution, validation and interpretation of results were done by the team, and each member can explain their part of the code.

---

## References

- CAMeL-Lab BERT models: https://huggingface.co/CAMeL-Lab
- AraBERT sentiment challenger: https://huggingface.co/randsalem/arabic-sentiment-compass-arabert
- Ultralytics YOLOv8: https://docs.ultralytics.com
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- Apify YouTube Comments Scraper: https://apify.com/streamers/youtube-comments-scraper
