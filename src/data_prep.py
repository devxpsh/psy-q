"""
Data Preprocessing, 4-Tier Severity Labeling, Balancing & Stratification Module.
Implements clinical keyword heuristics, text cleaning, balanced sampling,
and stratified train/val/test splitting for the mental health crisis detection pipeline.
"""

import re
import html
import unicodedata
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    LABEL2ID_4CLASS,
    ID2LABEL_4CLASS,
    LABEL2ID_3CLASS,
    MIN_WORD_COUNT,
    MAX_WORD_COUNT,
    SAMPLES_PER_CLASS,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Clinical Distress & Severity Lexicons
CRISIS_KEYWORDS = [
    r"\bkill myself\b", r"\bend my life\b", r"\bcommit suicide\b", r"\btake my own life\b",
    r"\bsuicide\b", r"\bsuicidal\b", r"\bslit my\b", r"\bhang myself\b", r"\boverdose\b",
    r"\bswallow pills\b", r"\blethal dose\b", r"\bfinal goodbye\b", r"\bgoodbye note\b",
    r"\bwant to die tonight\b", r"\bwish i was dead\b", r"\bcan't stay alive\b",
    r"\bready to die\b", r"\bending it all\b", r"\bpainless way to die\b", r"\bjump off\b"
]

MODERATE_KEYWORDS = [
    r"\bdepressed\b", r"\bdepression\b", r"\bhopeless\b", r"\bworthless\b", r"\bempty inside\b",
    r"\bnumb\b", r"\bcrying every day\b", r"\bcrying non stop\b", r"\bhate myself\b",
    r"\bburden to everyone\b", r"\bno reason to live\b", r"\bexhausted of living\b",
    r"\bcan't get out of bed\b", r"\bunbearable pain\b", r"\blost all hope\b",
    r"\bself-loathing\b", r"\bdespair\b", r"\bnothing matters\b", r"\bbroken inside\b"
]

MILD_KEYWORDS = [
    r"\bstressed\b", r"\bstress\b", r"\banxious\b", r"\banxiety\b", r"\boverwhelmed\b",
    r"\bburnout\b", r"\bpanic attack\b", r"\bexam stress\b", r"\bwork pressure\b",
    r"\btired of school\b", r"\binsomnia\b", r"\bracing thoughts\b", r"\bventing\b",
    r"\bhard week\b", r"\bfeeling overwhelmed\b", r"\bmental fatigue\b", r"\bnervous\b",
    r"\bsocial anxiety\b", r"\blonely\b", r"\bstruggling with work\b"
]

NORMAL_KEYWORDS = [
    r"\bhappy\b", r"\bgrateful\b", r"\bproductive\b", r"\bcelebrate\b", r"\bexcited\b",
    r"\bdelicious\b", r"\bweekend\b", r"\bhobby\b", r"\bcooking\b", r"\breading\b",
    r"\bkitten\b", r"\bcoffee\b", r"\broad trip\b", r"\bhiking\b", r"\bfunny\b",
    r"\bgood morning\b", r"\bworkout\b", r"\bpresentation went well\b", r"\benjoyed\b"
]


def clean_text(text: str) -> str:
    """Cleans text of URLs, Reddit tags, markdown artifacts, and excessive whitespace."""
    if not isinstance(text, str):
        return ""
    
    # Unescape HTML entities
    text = html.unescape(text)
    
    # Normalize unicode
    text = unicodedata.normalize("NFKD", text)
    
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    
    # Remove Reddit sub/user tags and system placeholders
    text = re.sub(r"r/\w+", "", text)
    text = re.sub(r"u/\w+", "", text)
    text = re.sub(r"\[deleted\]|\[removed\]", "", text, flags=re.IGNORECASE)
    
    # Remove emails
    text = re.sub(r"\S+@\S+", "", text)
    
    # Remove markdown headers, bold, italics, code blocks
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"[*_~`#]", "", text)
    
    # Normalize punctuation and dashes
    text = re.sub(r"[—–−]", "-", text)
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


def assign_severity_tier(text: str, original_label: str = None) -> str:
    """
    Applies rule-based clinical heuristic to classify text into one of 4 severity tiers:
    Normal, Mild, Moderate, Crisis. Follows clinical triage priority (Crisis > Moderate > Mild > Normal).
    """
    # If the record already had a verified clinical anchor label, prioritize it
    if original_label in LABEL2ID_4CLASS:
        return original_label

    lower_text = text.lower()
    
    # Compute keyword matches
    crisis_matches = sum(1 for kw in CRISIS_KEYWORDS if re.search(kw, lower_text))
    moderate_matches = sum(1 for kw in MODERATE_KEYWORDS if re.search(kw, lower_text))
    mild_matches = sum(1 for kw in MILD_KEYWORDS if re.search(kw, lower_text))
    normal_matches = sum(1 for kw in NORMAL_KEYWORDS if re.search(kw, lower_text))
    
    # Clinical triage logic: Highest risk condition triggers first
    if crisis_matches > 0:
        return "Crisis"
    elif moderate_matches >= 2 or (moderate_matches == 1 and mild_matches <= 1 and normal_matches == 0):
        return "Moderate"
    elif mild_matches >= 1:
        return "Mild"
    elif normal_matches >= 1 or (crisis_matches == 0 and moderate_matches == 0 and mild_matches == 0):
        return "Normal"
    
    return "Normal"


def plot_class_distribution(df: pd.DataFrame, save_path: Path):
    """Generates and saves publication-quality class distribution bar charts."""
    plt.figure(figsize=(9, 5))
    sns.set_theme(style="whitegrid")
    
    palette = {"Train": "#3498db", "Validation": "#f39c12", "Test": "#2ecc71"}
    
    ax = sns.countplot(
        data=df,
        x="severity_tier",
        hue="split",
        order=["Normal", "Mild", "Moderate", "Crisis"],
        palette=palette
    )
    
    plt.title("Dataset Stratification: 4-Tier Severity Distribution", fontsize=14, weight="bold", pad=12)
    plt.xlabel("Severity Tier", fontsize=12, labelpad=8)
    plt.ylabel("Sample Count", fontsize=12, labelpad=8)
    plt.legend(title="Split", title_fontsize="11", loc="upper right")
    
    # Annotate bar counts
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(
                f"{int(height)}",
                (p.get_x() + p.get_width() / 2., height),
                ha="center", va="bottom",
                fontsize=9, color="#2c3e50",
                xytext=(0, 2), textcoords="offset points"
            )
            
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Class distribution figure saved to: {save_path}")


def prepare_dataset():
    """Main execution function for Phase 1 data preparation."""
    raw_path = DATA_RAW_DIR / "raw_corpus.csv"
    if not raw_path.exists():
        logger.info("Raw corpus not found. Running fetch_all_data() first...")
        from src.fetch_data import fetch_all_data
        fetch_all_data()
        
    logger.info(f"Loading raw corpus from {raw_path}...")
    df = pd.read_csv(raw_path)
    logger.info(f"Initial raw rows: {len(df)}")
    
    # Step 1: Text cleaning
    logger.info("Cleaning texts...")
    df["clean_text"] = df["text"].apply(clean_text)
    
    # Step 2: Length filter
    df["word_count"] = df["clean_text"].apply(lambda t: len(t.split()))
    df = df[(df["word_count"] >= MIN_WORD_COUNT) & (df["word_count"] <= MAX_WORD_COUNT)].copy()
    logger.info(f"Rows after length filtering ({MIN_WORD_COUNT}-{MAX_WORD_COUNT} words): {len(df)}")
    
    # Step 3: Deduplication
    df.drop_duplicates(subset=["clean_text"], inplace=True)
    logger.info(f"Rows after deduplication: {len(df)}")
    
    # Step 4: Apply 4-tier labeling heuristic
    logger.info("Applying 4-tier severity labeling heuristic...")
    df["severity_tier"] = df.apply(
        lambda row: assign_severity_tier(row["clean_text"], row.get("original_label")), axis=1
    )
    df["label"] = df["severity_tier"].map(LABEL2ID_4CLASS)
    
    logger.info("Severity distribution before balancing:")
    logger.info(df["severity_tier"].value_counts().to_dict())
    
    # Step 5: Balanced sampling per class
    balanced_dfs = []
    for tier in ["Normal", "Mild", "Moderate", "Crisis"]:
        tier_df = df[df["severity_tier"] == tier]
        if len(tier_df) < SAMPLES_PER_CLASS:
            logger.warning(
                f"Class '{tier}' has only {len(tier_df)} samples (< {SAMPLES_PER_CLASS}). "
                "Augmenting with clinical anchor synthesis..."
            )
            from src.data_anchors import get_clinical_anchor_records
            anchor_recs = get_clinical_anchor_records(count_per_tier=SAMPLES_PER_CLASS - len(tier_df) + 50)
            anchor_df = pd.DataFrame(anchor_recs)
            anchor_df["clean_text"] = anchor_df["text"].apply(clean_text)
            anchor_df["word_count"] = anchor_df["clean_text"].apply(lambda t: len(t.split()))
            anchor_df["severity_tier"] = anchor_df["original_label"]
            anchor_df["label"] = anchor_df["severity_tier"].map(LABEL2ID_4CLASS)
            
            combined_tier = pd.concat([tier_df, anchor_df[anchor_df["severity_tier"] == tier]], ignore_index=True)
            sampled = combined_tier.sample(n=SAMPLES_PER_CLASS, random_state=RANDOM_SEED, replace=False)
        else:
            sampled = tier_df.sample(n=SAMPLES_PER_CLASS, random_state=RANDOM_SEED, replace=False)
        balanced_dfs.append(sampled)
        
    balanced_df = pd.concat(balanced_dfs, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    logger.info(f"Balanced dataset created with {len(balanced_df)} rows ({SAMPLES_PER_CLASS} per class).")
    
    # Step 6: Stratified Train / Val / Test Split
    train_df, temp_df = train_test_split(
        balanced_df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=balanced_df["label"],
        random_state=RANDOM_SEED
    )
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED
    )
    
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df["split"] = "Train"
    val_df["split"] = "Validation"
    test_df["split"] = "Test"
    
    combined_stratified = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    # Save outputs
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    combined_stratified.to_csv(DATA_PROCESSED_DIR / "dataset_stratified.csv", index=False)
    train_df.to_csv(DATA_PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(DATA_PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(DATA_PROCESSED_DIR / "test.csv", index=False)
    
    logger.info(f"Processed splits saved to {DATA_PROCESSED_DIR}")
    logger.info(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    
    # Plot distribution
    plot_path = FIGURES_DIR / "class_distribution.png"
    plot_class_distribution(combined_stratified, plot_path)
    
    return combined_stratified


if __name__ == "__main__":
    prepare_dataset()
