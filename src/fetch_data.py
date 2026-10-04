"""
Script to fetch public mental health text datasets autonomously.
Leverages the standard Reddit Suicide Detection benchmark corpus (jquiros/suicide)
and affective social corpora (dair-ai/emotion) for rich, authentic multi-tier text data.
"""

import logging
from pathlib import Path
import pandas as pd
from datasets import load_dataset

from src.config import DATA_RAW_DIR, RANDOM_SEED

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def fetch_all_data() -> Path:
    """Extracts and formats authentic raw text posts for mental health severity detection."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_output_path = DATA_RAW_DIR / "raw_corpus.csv"

    records = []
    
    # 1. Load from jquiros/suicide (standard Reddit SuicideWatch + r/teenagers / depression dump)
    logger.info("Loading Reddit Suicide Detection benchmark dataset (jquiros/suicide)...")
    try:
        # Sample 4,000 posts from suicide class and 4,000 from non-suicide
        ds_suicide = load_dataset("jquiros/suicide", split="train[:12000]")
        suicide_count = 0
        non_suicide_count = 0
        
        for row in ds_suicide:
            text = row.get("text", "")
            label = row.get("class", "")
            if text and len(text.split()) >= 15:
                if label == "suicide" and suicide_count < 3000:
                    records.append({
                        "text": text,
                        "source": "reddit_suicidewatch",
                        "original_label": "suicide"
                    })
                    suicide_count += 1
                elif label == "non-suicide" and non_suicide_count < 3000:
                    records.append({
                        "text": text,
                        "source": "reddit_community",
                        "original_label": "non-suicide"
                    })
                    non_suicide_count += 1
                    
        logger.info(f"Retrieved {suicide_count} suicide posts and {non_suicide_count} community posts from jquiros/suicide.")
    except Exception as e:
        logger.error(f"Error loading jquiros/suicide: {e}")

    # 2. Load from dair-ai/emotion for clean affective grounding across neutral/mild/stress
    logger.info("Loading affective social corpus (dair-ai/emotion)...")
    try:
        ds_emotion = load_dataset("dair-ai/emotion", split="train[:5000]")
        emotion_labels = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}
        emo_count = 0
        for row in ds_emotion:
            text = row.get("text", "")
            label_id = row.get("label", -1)
            emo_name = emotion_labels.get(label_id, "unknown")
            if text and len(text.split()) >= 12:
                records.append({
                    "text": text,
                    "source": f"emotion_{emo_name}",
                    "original_label": emo_name
                })
                emo_count += 1
        logger.info(f"Retrieved {emo_count} affective grounding texts.")
    except Exception as e:
        logger.warning(f"Error loading dair-ai/emotion: {e}")

    # 3. Create DataFrame and deduplicate
    df = pd.DataFrame(records)
    logger.info(f"Total raw posts collected: {len(df)}")
    df.drop_duplicates(subset=["text"], inplace=True)
    logger.info(f"Total after initial deduplication: {len(df)}")

    df.to_csv(raw_output_path, index=False)
    logger.info(f"Raw corpus successfully saved to: {raw_output_path}")
    return raw_output_path


if __name__ == "__main__":
    fetch_all_data()
