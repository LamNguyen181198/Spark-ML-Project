"""
Pulls live posts (reusing ingest_social_to_kafka.py's Bluesky fetcher), runs
them through the trained pipeline model, and writes everything to a CSV with
an empty manual_label column. Fill that column in by hand, then run this
script's --score mode to get real precision/recall/false-positive numbers on
your actual target domain, instead of trusting Sentiment140's own test split.

Usage:
  # Step 1: capture posts + model predictions into a CSV
  python capture_and_label.py --query "bitcoin" --limit 100 --out review.csv

  # Step 2: open review.csv in Excel/Sheets, fill in manual_label with
  #         "positive" or "negative" for each row based on your own judgment

  # Step 3: score the model against your labels
  python capture_and_label.py --score review.csv
"""

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

from ingest_social_to_kafka import fetch_bluesky
from text_clean import clean_text

import pandas as pd

MODEL_PATH = "./trained_model/spark_pipeline"


def _resolve_python_executable() -> str:
    """Choose a valid Python executable for Spark workers.

    On Windows, if PYSPARK_PYTHON isn't set explicitly, Spark can end up
    invoking the Microsoft Store 'python' redirect stub instead of the real
    interpreter -- that stub does nothing, so the worker never connects back
    and Spark hangs then times out. Pin it explicitly instead.
    """
    candidates = [
        sys.executable,
        os.environ.get("PYSPARK_PYTHON"),
        shutil.which("python"),
        shutil.which("py"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(Path(candidate).resolve())
    return "python"


_python_exec = _resolve_python_executable()
os.environ["PYSPARK_PYTHON"] = _python_exec
os.environ["PYSPARK_DRIVER_PYTHON"] = _python_exec


def capture(query: str, limit: int, out_path: str, english_only: bool, exclude_video_ads: bool):
    posts = list(fetch_bluesky(
        query=query, limit=limit,
        english_only=english_only, exclude_video_ads=exclude_video_ads,
    ))
    if not posts:
        print(f"ERROR: No posts returned for query '{query}'. No CSV was written.")
        print("Try a broader query, a different topic, or check --no-english-only / --include-video-ads.")
        sys.exit(1)

    texts = pd.Series([p["text"] for p in posts])
    cleaned = clean_text(texts)

    spark = SparkSession.builder.appName("CaptureAndLabel").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    model = PipelineModel.load(MODEL_PATH)

    spark_df = spark.createDataFrame(pd.DataFrame({"text": cleaned}))
    predictions = model.transform(spark_df).select("prediction", "probability").toPandas()

    rows = []
    for post, pred_row, cleaned_text in zip(posts, predictions.itertuples(), cleaned):
        prob_positive = pred_row.probability[1]
        predicted = "positive" if pred_row.prediction == 1.0 else "negative"
        rows.append({
            "original_text": post["text"].replace("\n", " "),
            "cleaned_text": cleaned_text,
            "predicted_sentiment": predicted,
            "positive_confidence": round(float(prob_positive), 4),
            "manual_label": "",  # <-- fill this in by hand: "positive" or "negative"
        })

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    spark.stop()
    print(f"Wrote {len(rows)} rows to {out_path}")
    print("Open it, fill in manual_label for each row, then run:")
    print(f"  python capture_and_label.py --score {out_path}")


def score(csv_path: str):
    if not os.path.exists(csv_path):
        print(f"ERROR: '{csv_path}' doesn't exist.")
        print("Did the capture step finish successfully? It should have printed")
        print(f"  'Wrote N rows to {csv_path}' when done.")
        print("If it printed 'No posts returned' instead, no file was created --")
        print("rerun capture with a broader/different --query.")
        print("Also double check you're running --score from the same folder")
        print("you ran the capture step from.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    labeled = df[df["manual_label"].isin(["positive", "negative"])].copy()

    if labeled.empty:
        print("No labeled rows found yet — fill in manual_label first.")
        sys.exit(1)

    unlabeled_count = len(df) - len(labeled)
    if unlabeled_count:
        print(f"Note: {unlabeled_count} row(s) still unlabeled, scoring only the {len(labeled)} that are done.\n")

    tp = ((labeled.predicted_sentiment == "positive") & (labeled.manual_label == "positive")).sum()
    fp = ((labeled.predicted_sentiment == "positive") & (labeled.manual_label == "negative")).sum()
    tn = ((labeled.predicted_sentiment == "negative") & (labeled.manual_label == "negative")).sum()
    fn = ((labeled.predicted_sentiment == "negative") & (labeled.manual_label == "positive")).sum()

    accuracy = (tp + tn) / len(labeled)
    precision_pos = tp / (tp + fp) if (tp + fp) else float("nan")
    recall_pos = tp / (tp + fn) if (tp + fn) else float("nan")
    false_positive_rate = fp / (fp + tn) if (fp + tn) else float("nan")

    print("=" * 60)
    print(f"Scored against {len(labeled)} hand-labeled rows from {csv_path}")
    print("=" * 60)
    print(f"Accuracy:              {accuracy:.3f}")
    print(f"Precision (positive):  {precision_pos:.3f}")
    print(f"Recall (positive):     {recall_pos:.3f}")
    print(f"False positive rate:   {false_positive_rate:.3f}")
    print()
    print(f"Confusion counts -> TP: {tp}  FP: {fp}  TN: {tn}  FN: {fn}")

    if fp > 0:
        print("\nFalse positive examples (predicted positive, actually negative):")
        for _, row in labeled[(labeled.predicted_sentiment == "positive") & (labeled.manual_label == "negative")].iterrows():
            print(f"  - {row.original_text[:100]}")


def build_parser():
    p = argparse.ArgumentParser(description="Capture live posts + predictions for manual labeling, or score against manual labels.")
    p.add_argument("--query", help="Bluesky search query (capture mode)")
    p.add_argument("--limit", type=int, default=100, help="Number of posts to capture")
    p.add_argument("--out", default="review.csv", help="Output CSV path (capture mode)")
    p.add_argument("--score", metavar="CSV_PATH", help="Score a filled-in CSV instead of capturing new posts")
    p.add_argument("--no-english-only", action="store_true")
    p.add_argument("--include-video-ads", action="store_true")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()

    if args.score and args.query:
        print("ERROR: --query and --score can't be used together.")
        print("These are two separate steps, run one at a time:")
        print(f'  1) python capture_and_label.py --query "{args.query}" --out review.csv')
        print("     (wait for 'Wrote N rows to review.csv', then fill in manual_label by hand)")
        print("  2) python capture_and_label.py --score review.csv")
        sys.exit(1)
    elif args.score:
        score(args.score)
    elif args.query:
        capture(
            query=args.query,
            limit=args.limit,
            out_path=args.out,
            english_only=not args.no_english_only,
            exclude_video_ads=not args.include_video_ads,
        )
    else:
        print("Provide either --query (to capture) or --score CSV_PATH (to score).")
        sys.exit(1)