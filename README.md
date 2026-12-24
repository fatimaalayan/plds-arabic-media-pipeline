# PLDS Arabic Media Pipeline

> **Status:** In Progress — Lebanese University, *Programming Languages for Data Science (2026–2027)*  
> **Instructor:** Dr. Hussein Hazimeh  
> **Track:** Project 1 — Specialised Models Pipeline

A modular Python pipeline that scrapes public Arabic/Lebanese social media data via Apify and analyses three modalities—text, images, and speech—using specialised pre-trained models, OOP/dataclasses, and reproducible CLI outputs.

---

## Team
* **Fatima Alayan**
* **Qamar Khattab**

*(All team members contribute code via Git and track progress in the shared Notion workspace.)*

---

## Pipeline Overview

1. **Data Acquisition (`Apify`)**
   * Programmatic scraping using `apify-client`.
   * Target minimums: **500+ comments** (`data/comments.csv`), **10+ images** with at least 3 distinct objects each (`data/images/`), and **5+ Arabic audio tracks** of 30s–5min (`data/audio/`).
   * Text cleaning (empty/duplicate rows, URLs, emoji-only comments, Arabic normalisation) and username anonymisation (`user_001`, ...).
2. **Text Analysis (`AraBERT`)**
   * Sentiment classification (`positive` / `negative` / `neutral` with confidence scores) and Arabic Named Entity Recognition (`PER`, `LOC`, `ORG`).
   * Saves results to `outputs/text_results.csv`, plots sentiment distribution, and lists the top 10 frequent entities per type.
3. **Image Analysis (`YOLO` + Python OOP)**
   * Detects 3 objects per image and computes 3 attributes in Python (`color`, `size`, `position`) alongside confidence and bounding box.
   * Models detections as subclasses of a `@dataclass` base class `DetectedObject` with `__repr__` and `to_dict()`.
   * Exports `outputs/image_objects.json` and annotated images to `outputs/annotated/`.
4. **Speech-to-Text (`Whisper`)**
   * Converts audio to 16 kHz mono and transcribes Arabic speech into UTF-8 files (`outputs/transcripts/<track_id>.txt`).
   * Logs metadata (`track_id`, `duration_s`, `detected_language`, `model_size`, `processing_time_s`) to `outputs/transcripts.csv`.

---

## Project Structure

```text
plds-arabic-media-pipeline/
├── README.md
├── requirements.txt
├── .env.example
├── run_pipeline.py
├── data/
│   ├── comments.csv
│   ├── images/
│   └── audio/
├── src/
│   ├── scraping/
│   ├── text/
│   ├── vision/
│   └── speech/
├── outputs/
│   ├── text_results.csv
│   ├── image_objects.json
│   ├── annotated/
│   ├── transcripts/
│   ├── tables/
│   └── figures/
└── report/
```

---

## Setup & Requirements

* **Python:** `>= 3.10`
* **Secrets:** Never commit API keys to Git. Copy `.env.example` to `.env` and add your `APIFY_TOKEN` locally.

```bash
git clone [https://github.com/fatimaalayan/plds-arabic-media-pipeline.git](https://github.com/fatimaalayan/plds-arabic-media-pipeline.git)
cd plds-arabic-media-pipeline
pip install -r requirements.txt
cp .env.example .env
```

*(CLI commands, model versions, and fixed seeds will be updated here as each module is completed.)*

---

## Integrity & AI Assistance

* Public content only; platform terms respected; usernames anonymised.
* **AI Tools Disclosure:** AI assistants are used as learning and documentation aids during development. All submitted code is reviewed, tested, and understood by both team members.
