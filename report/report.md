# Project 1 — Specialised Models Pipeline: Arabic YouTube Data Analysis

**Course:** Programming Languages for Data Science (2026–2027)  
**Instructor:** Dr. Hussein Hazimeh  
**University:** Lebanese University  
**Team:** Fatima Alayan, Amar Khattab  
**Project:** Project 1 — Specialised Models Pipeline (Text, Vision & Speech)  
**Platform:** YouTube  
**Topic:** Arabic/Lebanese Travel, Culture & Public Figures on YouTube (centered on Joe Hattab's travel/documentary content and related Arabic travel/cultural visuals)  
**Repository:** https://github.com/fatimaalayan/plds-arabic-media-pipeline

---

## 1. Introduction

This report documents our work on Project 1, where each type of social media data is processed by a specialised pre-trained model rather than one general-purpose system. We chose YouTube as our platform and focused on Arabic/Lebanese travel, culture, and public-figure content, mainly built around Joe Hattab's videos along with related Arabic travel/culture visuals for the image task. The platform and topic were approved by the instructor.

The project covers three modalities:
- **Text:** Arabic sentiment classification and Named Entity Recognition (NER) on YouTube comments.
- **Images:** YOLO object detection with three computed attributes per detected object and Python object-oriented classes.
- **Speech:** Arabic speech-to-text transcription using Whisper on 16 kHz mono audio tracks.

In addition, we performed a bonus comparison between two Arabic sentiment models and built an evaluation module using Pandas and Matplotlib to consolidate statistics and visualise the results. All main pipeline stages are implemented as Python `.py` modules runnable from the command line.

---

## 2. Data Acquisition and Cleaning

### 2.1 Text data (YouTube comments)

Comments were collected from Python using the `apify-client` library and the Apify actor `streamers/youtube-comments-scraper`.

- **Videos/Shorts scraped (7):** `ad5_zfgCeW0`, `xyN1bmmNWBM`, `0KpeDhGL-HE`, `FYlU99NzkjQ`, `gaBOhioWsqU`, `rT17w0nRkn8`, `lDp9V9Y2TAI`
- **Raw comments:** 1,750
- **Arabic comments (≥ 2 Arabic characters):** 657
- **Final cleaned and anonymised dataset:** 648 comments (`data/comments.csv`)

Cleaning was handled by `src/scraping/merge_clean.py` with the following steps:
- Deduplication by `comment_id` and by exact cleaned text.
- Removal of empty comments, URLs, and emoji/punctuation-only entries.
- Light Arabic normalisation: removing diacritics/tatweel and unifying common letter variants (`أ/إ/آ -> ا`, `ى -> ي`, `ة -> ه`).
- Deterministic username anonymisation (`user_001`, `user_002`, ...).
- Output schema: `comment_id, post_id, date, likes, text, user_id` (UTF-8-SIG).

### 2.2 Image data

Ten images were collected and prepared in `data/images/` (each JPEG, RGB, 360×640, verified with PIL; zero corrupted files). The images come from Arabic travel/culture and public-figure content on YouTube. The instructor confirmed that a single detected object per image is acceptable when fewer than three objects are visible, though the pipeline still keeps up to three objects per image whenever available.

### 2.3 Audio data

Five Arabic audio tracks were prepared in `data/audio/` as **16 kHz mono WAV** (`track_01.wav` to `track_05.wav`), using `yt-dlp` and `ffmpeg`:
- Sources: 4 YouTube Shorts plus a 2-minute segment (starting at `00:01:00`) extracted from the long video `lDp9V9Y2TAI`.
- Durations: `65.2s`, `78.5s`, `109.1s`, `82.4s`, `120.0s` — all within the required 30 s–5 min range.
- Language: mainly Lebanese Arabic with occasional English code-switching (loanwords/brand names), which is typical of Lebanese YouTube content.

---

## 3. Method and Architecture

The pipeline is split by modality:

### 3.1 Text modelling (Task 1.1)

- **Sentiment model:** `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
  - Dialect-pretrained Arabic BERT base, fine-tuned on Arabic tweet/dialect datasets; well suited to informal YouTube comments.
- **NER model:** `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner`
  - Covers MSA, dialectal and classical Arabic; predicts `PER`, `LOC`, `ORG`, `MISC`. We avoided the dialect-only NER variant because it scored clearly lower on ANERcorp (74.1 vs 80.8 F1).
- **Inference settings:** `batch_size=16`, `max_length=128` for sentiment, `max_length=512` for NER, truncation enabled, NER `aggregation_strategy="first"`. Diacritics/tatweel were removed before feeding text to the models.

### 3.2 Vision modelling (Task 1.2)

- **Model:** YOLOv8 nano (`yolov8n.pt`, Ultralytics).
- **Processing:** For each image, YOLO predicts objects; we keep up to 3 detections per image sorted by confidence (with `conf=0.15`).
- **Three attributes per object:** computed in Python inside `src/vision/yolo_pipeline.py`:
  1. `color`: dominant color of the bounding-box crop, mapped to a readable color name using a small RGB reference palette.
  2. `size`: `small` / `medium` / `large` based on the bounding-box area ratio relative to the image area (<5%, 5–15%, ≥15%).
  3. `position`: `left` / `center` / `right` based on the horizontal centre of the box.
- `confidence` and `bbox` are stored for each object but are not counted among the three required attributes.
- **OOP design:** Each detection is an instance of the base dataclass `DetectedObject` (with `__repr__` and `to_dict()`). Per-label subclasses (e.g., `Person`, `Boat`, `Bench`) are generated dynamically using `type()` — which also fulfils the bonus requirement.

### 3.3 Speech modelling (Task 1.3)

- **Model:** Whisper via `faster-whisper` (`large-v3-turbo`), run on Google Colab T4 GPU with `language="ar"`, `beam_size=5`, `vad_filter=True`, `condition_on_previous_text=False`.
- **Outputs:** one UTF-8 transcript file per track (`outputs/transcripts/<track_id>.txt`) and a metadata CSV (`outputs/transcripts.csv`) with columns `track_id, duration_s, detected_language, model_size, processing_time_s`.

### 3.4 Evaluation and analysis (Task 9)

`src/evaluation/analyze_results.py` reads the available outputs (text, bonus, vision, speech), computes consolidated statistics, and saves:
- `outputs/figures/summary_statistics.csv`
- Additional charts for sentiment confidence, entity-type distribution, vision attribute distributions, and audio durations.

Missing modalities are skipped gracefully with warnings, making the module modular and reproducible as new outputs arrive.

### 3.5 Practical workflow insight (VS Code vs. Google Colab)

A practical lesson from this project was the split between local and cloud execution:
- **Local (VS Code + PowerShell):** downloading YouTube comments/audio and media preprocessing was much more reliable locally using `yt-dlp` (with Deno JS runtime, `--remote-components ejs:github`, and Chrome impersonation) and `ffmpeg`. Cloud IPs (like Colab) often triggered YouTube bot checks.
- **Google Colab (T4 GPU):** running heavy fixed pre-trained models (CAMeLBERT, YOLO, Whisper) was far faster and more stable on Colab using the exact same `.py` modules from the repository.

---

## 4. Implementation

All core components are implemented as Python `.py` modules with type hints, logging, dataclasses, and `argparse` CLIs:

- `src/scraping/scrape_youtube.py` — Apify YouTube comment scraper.
- `src/scraping/merge_clean.py` — merging, cleaning, normalisation, anonymisation.
- `src/text/arabert_pipeline.py` — CAMeLBERT sentiment + NER pipeline.
- `src/vision/yolo_pipeline.py` — YOLO detection, 3 attributes, dynamic classes, JSON + annotated export.
- `src/speech/whisper_pipeline.py` — faster-whisper pipeline for 16 kHz mono WAV files.
- `src/evaluation/analyze_results.py` — Pandas/Matplotlib evaluation and figures.
- `run_pipeline.py` — CLI wrapper to run stages (`clean`, `text`, `vision`, `speech`, `evaluation`, or `all`).

---

## 5. Results

### 5.1 Text (648 comments)

| Sentiment | Count | Percentage | Avg. confidence |
|---|---:|---:|---:|
| Positive | 346 | 53.40% | 0.898 |
| Negative | 176 | 27.16% | 0.829 |
| Neutral | 126 | 19.44% | 0.731 |

**NER entity totals:** LOC: 319, MISC: 161, PER: 67, ORG: 11.

**Outputs:**
- `outputs/text_results.csv`
- `outputs/figures/sentiment_distribution.png`
- `outputs/figures/top_10_entities_per_type.csv`
- `outputs/figures/top_entities_{PER,LOC,ORG,MISC}.png`

### 5.2 Bonus comparison (CAMeLBERT-DA vs. AraBERT challenger)

We compared `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` against `randsalem/arabic-sentiment-compass-arabert` on the same 648 comments:
- **Agreement rate:** 71.91% (466/648)
- **Disagreements:** 182
- **Distributions:**
  - CAMeLBERT-DA: 346 positive / 176 negative / 126 neutral
  - AraBERT challenger: 434 positive / 125 negative / 89 neutral

The challenger model was noticeably more positive and produced fewer neutral labels. Disagreement examples mainly involved short, sarcastic, or dialectal/Arabizi comments. Outputs:
- `outputs/text_results_arabert_challenger.csv`
- `outputs/bonus_disagreements.csv`
- `outputs/figures/bonus_sentiment_comparison.png`

### 5.3 Vision (YOLO)

- 10 images processed (`outputs/image_objects.json`), up to 3 objects per image (some images had 1–2 or 0 detections depending on threshold).
- Objects include labels such as `person`, `boat`, `bench`, `vase`, `potted plant`, with computed attributes `color`, `size`, `position`.
- Annotated images saved in `outputs/annotated/`.
- Figures generated by Task 9: `vision_color_distribution.png`, `vision_size_distribution.png`, `vision_position_distribution.png`, `vision_label_distribution.png`.

### 5.4 Speech (Whisper)

- 5 tracks (65.2 s, 78.5 s, 109.1 s, 82.4 s, 120.0 s), 16 kHz mono WAV.
- Transcribed with `faster-whisper` (`large-v3-turbo`) on Colab T4 GPU, `language="ar"`, `vad_filter=True`.
- Outputs: `outputs/transcripts/track_01.txt` … `track_05.txt` and `outputs/transcripts.csv` with columns `track_id, duration_s, detected_language, model_size, processing_time_s`.
- Because the audio mixes Lebanese Arabic with occasional English words, transcripts naturally contain some Latin-script tokens/transliterations.

### 5.5 Analysis and charts (Task 9)

- `outputs/figures/summary_statistics.csv` consolidates text, bonus, vision and speech metrics.
- Additional charts saved in `outputs/figures/`.

---

## 6. Limitations

- **Informal text:** Comments are short, noisy, and sometimes sarcastic; 22 comments contain Latin script/Arabizi, which reduces sentiment confidence.
- **NER domain shift:** The NER model was trained mainly on MSA news, so dialectal names/places may be missed.
- **Vision detection limits:** Some images have few visible objects; one image had zero detections at the default threshold (0.15). The instructor allowed 1 object per image where needed, but object count still varies.
- **Bilingual audio:** Audio is mainly Lebanese Arabic with English code-switching; forcing `language="ar"` can produce transliterations or leave Latin words as-is.
- **Dataset size:** 648 comments, 10 images, and 5 audio tracks are enough for a course project but small for generalisable benchmarks.

---

## 7. Team Contributions

- **Fatima Alayan:**
  - Repository setup (`.gitignore`, `.env.example`, `requirements.txt`, Git workflow).
  - Apify comment scraping (`src/scraping/scrape_youtube.py`) and cleaning/anonymisation (`src/scraping/merge_clean.py`).
  - Task 1.1 CAMeLBERT sentiment + NER pipeline and outputs.
  - Bonus comparison between CAMeLBERT-DA and AraBERT challenger.
  - Audio download and preprocessing (5 tracks to 16 kHz mono WAV).
  - Finalising the vision CLI pipeline (`src/vision/yolo_pipeline.py`), Task 9 evaluation module (`src/evaluation/analyze_results.py`), `run_pipeline.py`, and Task 10 integration/report/Notion documentation.
- **Amar Khattab:**
  - Collected and prepared the 10-image dataset (`data/images/`).
  - Performed initial image cleaning and YOLO experiments (`imagecleaning.ipynb`, `Copy_of_yolomodel.ipynb`).
  - Assisted with workflow, documentation, and audio/Whisper follow-up tasks.

---

## 8. Reproducibility

- Python 3.12, dependencies in `requirements.txt`.
- Main commands:
  - `python src/scraping/scrape_youtube.py ...`
  - `python src/scraping/merge_clean.py`
  - `python src/text/arabert_pipeline.py`
  - `python src/vision/yolo_pipeline.py --images-dir data/images --conf 0.15`
  - `python src/speech/whisper_pipeline.py`
  - `python src/evaluation/analyze_results.py`
  - `python run_pipeline.py --stage all`
- API keys stored in `.env` (never committed). Model IDs and parameters recorded in `README.md` and Notion Model Log.
- Deterministic steps (sorting by `comment_id`, fixed thresholds, fixed anonymisation mapping).

---

## 9. Acknowledgments and AI Assistance

- Instructor approval for the YouTube platform and Arabic/Lebanese travel, culture & public-figure topic was confirmed on 2026-12-26.
- AI assistants (Claude and ChatGPT) were used for model comparison research (CAMeLBERT vs AraBERT), drafting boilerplate code, and reviewing documentation.
- The pipeline architecture, data collection, execution, validation, and interpretation of results were carried out by the team, and every member can explain the code and outputs.
- Only public YouTube content was collected; all usernames were anonymised.