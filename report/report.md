# Project 1 — Specialised Models Pipeline

**Course:** Programming Languages for Data Science (2026–2027)  
**Instructor:** Dr. Hussein Hazimeh  
**Team:** Fatima Alayan, Amar Khattab  
**Topic:** YouTube — Joe Hattab (Arabic/Lebanese content)

## 1. Introduction

For this project we built a small pipeline that collects Arabic YouTube data and runs a specialised model on each type of media. We picked Joe Hattab's channel because the comments and speech are mostly Arabic with some English words mixed in, which is close to real Lebanese social media content. The instructor approved the platform and topic.

The project has three parts: text (sentiment and named entities), images (object detection and three attributes per object), and speech (Whisper transcription). At the end we added an analysis step that summarises results and produces charts.

## 2. Data collection

Comments were scraped with the Apify actor `streamers/youtube-comments-scraper` using the Python `apify-client`. We scraped 7 videos/shorts and got 1,750 raw comments. Filtering for comments with at least two Arabic letters left 657 comments. After removing duplicates, empty rows, URLs and emoji-only comments we kept 648 comments in `data/comments.csv`.

Cleaning (`src/scraping/merge_clean.py`) also applies light Arabic normalisation and replaces usernames with `user_001`, `user_002`, etc. so the dataset is anonymised.

For vision, 10 images were collected from the same channel. For speech, we prepared 5 audio tracks (4 shorts plus a 2-minute segment from a longer video) and converted them to 16 kHz mono WAV.

## 3. Method and architecture

Text:
- Sentiment: `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`
- NER: `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner`
- `batch_size=16`, truncation enabled, max length 128 for sentiment and 512 for NER.

Vision:
- YOLOv8 nano (`yolov8n.pt`)
- For each detected object we compute three attributes in Python: dominant colour inside the bbox, size category (small / medium / large) from the box area ratio, and horizontal position (left / center / right).
- Each detection is stored as a Python object (`DetectedObject`), and subclasses are generated dynamically with `type()`.

Speech:
- `faster-whisper` with `large-v3-turbo`, `language="ar"`, `vad_filter=True`, on Google Colab T4 GPU.

Practical note: downloading comments/audio and preprocessing media was more reliable locally (VS Code + PowerShell with `yt-dlp`, Deno and `ffmpeg`) because YouTube sometimes blocks cloud IPs. Running the heavy fixed models (CAMeLBERT, YOLO, Whisper) was much faster on Colab T4. We used the same `.py` modules in both cases.

## 4. Implementation

All main steps are `.py` modules that can be run from the CLI:

- `src/scraping/scrape_youtube.py`
- `src/scraping/merge_clean.py`
- `src/text/arabert_pipeline.py`
- `src/vision/yolo_pipeline.py`
- `src/speech/whisper_pipeline.py`
- `src/evaluation/analyze_results.py`
- `run_pipeline.py` (CLI wrapper)

The modules follow the same style: small classes/dataclasses, logging, type hints and simple `argparse` flags.

## 5. Results

Text (648 comments):
- Positive: 346 (avg confidence 0.898)
- Negative: 176 (avg confidence 0.829)
- Neutral: 126 (avg confidence 0.731)

Bonus comparison (CAMeLBERT-DA vs `randsalem/arabic-sentiment-compass-arabert`):
- Agreement: 71.91% (466 / 648)
- Disagreements: 182
- CAMeLBERT was less positive than the challenger (346 vs 434) and more neutral (126 vs 89).

Vision:
- 10 images processed, up to 3 objects per image (some images had fewer detections).
- Main labels and colour/size/position distributions are in `outputs/figures/vision_*.png` and `outputs/figures/summary_statistics.csv`.

Speech:
- 5 tracks: 65.2s, 78.5s, 109.1s, 82.4s, 120.0s.
- Transcripts are in `outputs/transcripts/`, metadata in `outputs/transcripts.csv`.
- Language setting was fixed to Arabic (`language="ar"`). Since the audio is mainly Lebanese Arabic with some English words, some tokens appear in Latin script or as transliterations.

Analysis:
- `outputs/figures/summary_statistics.csv` plus charts for sentiment, entity types, vision attributes and audio durations.

## 6. Limitations

- Comments are short and informal; 22 comments contain Latin script/Arabizi, and sarcasm is hard for the sentiment model.
- NER was trained mostly on MSA news, so dialectal names might be missed.
- Some images have few detected objects, and one image had zero detections at the default confidence threshold.
- Audio is mixed Arabic/English; Whisper forced to Arabic may keep some English words in Latin script.
- The dataset is small (648 comments, 10 images, 5 audio clips), so the results are indicative.

## 7. Team contributions

- **Fatima Alayan:** repo setup, scraping, cleaning/anonymisation, Task 1.1 (CAMeLBERT sentiment + NER), bonus comparison, audio download/preparation, final vision pipeline, Task 9 analysis/charts, Task 10 integration and report.
- **Amar Khattab:** collected the 10 images, ran initial image cleaning and YOLO experiments (`imagecleaning.ipynb`, `Copy_of_yolomodel.ipynb`), contributed to workflow and documentation.

## 8. Reproducibility

Model IDs and parameters are in `README.md` and the Notion Model Log. Commands are in `README.md` and `run_pipeline.py`. Random steps are deterministic (sorting by `comment_id`, fixed thresholds). API keys stay in `.env` and are not committed.

## 9. AI assistance

AI assistants (Claude and ChatGPT) were used for model comparison research, drafting some code and reviewing documentation. Data collection, execution and interpretation were done by the team, and each member can explain their part of the code.