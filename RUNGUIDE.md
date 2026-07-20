# Runbook — Running & Monitoring the Sentiment Pipeline

Run these in order. Each step says which terminal to use and what "working"
looks like, so you can tell quickly if something's wrong before moving on.

## Prerequisites

- **Java 17 or later** — Kafka 2.13-4.3.1 requires Java 17+. Check with `java -version`. Download from https://www.oracle.com/java/technologies/downloads/#java17 if needed.
- **Docker Desktop** (optional, for Kafka UI) — Download from https://www.docker.com/products/docker-desktop/. After installation, ensure Docker is running (system tray icon). You can skip Step 4 if you don't need the web UI.
- **HADOOP_HOME** (Windows) — Must point to a valid Hadoop/winutils install. `streaming_predict.py` and the notebook check for this automatically.

## One-time setup (skip if already done)

```powershell
pip install pyspark kafka-python requests pandas praw
```

Make sure `HADOOP_HOME` (Windows) points to a valid Hadoop/winutils install —
`streaming_predict.py` and the notebook both check for this automatically.

---

## Step 1 — Get and clean the training data

**Terminal 1:**
```powershell
python pull_sample_twitter_data.py    # downloads Sentiment140 via kagglehub
python preprocess.py                  # cleans it -> ./cleaned_data/training_cleaned.csv
```
**Check:** `./cleaned_data/training_cleaned.csv` exists and is a few hundred MB.
You only need to redo this if the raw dataset changes — not every run.

## Step 2 — Train the model

Open `train_and_test.ipynb` and run all cells top to bottom.

**Check as you go:**
- Class balance chart looks roughly 50/50
- The classifier comparison table shows Logistic Regression, Decision Tree,
  and Linear SVC with accuracy/F1/AUC — Logistic Regression should generally
  come out on top or close to it for this kind of sparse text feature set
- Confusion matrix and ROC curve render without errors
- Last cell prints `Saved... Done.` and creates `./trained_model/spark_pipeline/`

**This step only needs to be rerun when you change the pipeline/features** (like
the negation fix), not every time you want to classify new posts.

## Step 3 — Start Kafka

**One-time configuration** (required for Docker connectivity):

If you plan to use the Kafka UI (Step 4), edit `C:\kafka\kafka_2.13-4.3.1\config\server.properties` and change the `advertised.listeners` line from:
```
advertised.listeners=PLAINTEXT://localhost:9092,CONTROLLER://localhost:9093
```
to:
```
advertised.listeners=PLAINTEXT://host.docker.internal:9092,CONTROLLER://localhost:9093
```

This allows Docker containers to connect to Kafka using `host.docker.internal`, which resolves to your Windows host from inside containers. Without this, the Kafka UI will show a loading spinner and never display topics.

**Terminal 1** (leave running):
```powershell
cd C:\kafka\kafka_2.13-4.3.1
.\bin\windows\kafka-server-start.bat .\config\server.properties
```
**Check:** log output settles and stops scrolling — no repeated ERROR lines.

**Terminal 2** (one-time, only if the topics don't exist yet):
```powershell
cd C:\kafka\kafka_2.13-4.3.1
.\bin\windows\kafka-topics.bat --create --topic tweets --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
.\bin\windows\kafka-topics.bat --create --topic tweet_sentiment --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
.\bin\windows\kafka-topics.bat --list --bootstrap-server localhost:9092
```
**Check:** the `--list` command prints both `tweets` and `tweet_sentiment`.

## Step 4 — Start the Kafka web UI (optional, recommended if Docker is installed)

**Terminal 3** (leave running):
```powershell
docker run -it -p 8080:8080 `
  -e DYNAMIC_CONFIG_ENABLED=true `
  -e KAFKA_CLUSTERS_0_NAME=local `
  -e KAFKA_CLUSTERS_0_BOOTSTRAPSERVERS=host.docker.internal:9092 `
  ghcr.io/kafbat/kafka-ui
```
Open **http://localhost:8080** in a browser. Go to Topics — you should see
`tweets` and `tweet_sentiment` listed (empty for now). Keep this tab open;
it's how you'll watch messages flow through both topics live once producer +
consumer are running, instead of squinting at console text.

**If Docker is not installed:** Skip this step. You can monitor messages through the console output from `streaming_predict.py` (Step 5) and the producer (Step 6). To manually check Kafka topics:
```powershell
cd C:\kafka\kafka_2.13-4.3.1
.\bin\windows\kafka-console-consumer.bat --bootstrap-server localhost:9092 --topic tweet_sentiment --from-beginning --max-messages 10
```

## Step 5 — Start the Spark streaming consumer

**Terminal 4** (leave running):
```powershell
python streaming_predict.py
```
**Check:** you see `Loading pipeline model from ...` then
`SENTIMENT PREDICTION STREAM STARTED`-equivalent output, and Spark settles
into waiting (no errors about missing model path or Kafka connection refused).
If it errors on `PipelineModel.load`, Step 2 didn't finish saving correctly —
go back and check.

## Step 6 — Start the producer

**Terminal 5:**
```powershell
python ingest_social_to_kafka.py --source bluesky --query "nvidia" --limit 50
```
**Check three places at once:**
1. **Terminal 5** — prints each post it sends, `[1] -> tweets: ...`, `[2] -> tweets: ...`
2. **Terminal 4 (streaming_predict.py)** — within ~5 seconds (its trigger interval), prints a table with `sentiment`, `positive_confidence`, `model_label` for each batch
3. **Kafbat UI (browser)** — refresh the `tweets` topic to see raw messages arriving, and `tweet_sentiment` to see predictions land on the output side, with full untruncated JSON you can click into

If you see messages in Kafbat UI's `tweets` topic but nothing in
`streaming_predict.py`'s console, the Spark job likely isn't actually
subscribed/connected — check its startup logs for Kafka connection errors.

## Step 7 — Validate against real labels (do this after any retrain)

**Terminal 5** (producer/consumer can keep running, or stop them — this is separate):
```powershell
python capture_and_label.py --query "nvidia" --limit 100 --out review.csv
```
Open `review.csv`, fill in `manual_label` for each row (`positive` or
`negative`, based on your own read of `original_text`), save, then:
```powershell
python capture_and_label.py --score review.csv
```
**Check:** this prints real accuracy/precision/recall/false-positive-rate for
*this specific query's domain* — plus a printed list of the actual false
positive examples, which is the fastest way to spot patterns (e.g. "still
missing negation" vs "just an unfamiliar topic/vocabulary").

---

## Shutdown order

Stop things in roughly reverse order: producer → `streaming_predict.py` →
Kafbat UI container (`Ctrl+C`, or `docker stop` if detached) → Kafka broker
last. Stopping Kafka first while `streaming_predict.py` is still running just
produces a wall of reconnect errors — harmless, but noisy.

## Quick troubleshooting map

| Symptom | Likely cause |
|---|---|
| `streaming_predict.py` prints nothing after startup | Producer isn't running, or wrong topic name |
| Kafbat UI shows loading spinner but no topics | Kafka `advertised.listeners` still set to `localhost:9092` — change to `host.docker.internal:9092` in `server.properties` and restart Kafka |
| Kafbat UI shows messages but console doesn't | Spark job not actually connected — check its startup errors |
| `PipelineModel.load` fails | Notebook Step 2 didn't finish / wrong `MODEL_PATH` |
| Predictions look systematically wrong on negated text | Re-run Step 2 — confirm you're using the fixed `train_and_test.ipynb` (bigrams built from raw tokens, not `filtered_unigrams`) |
| Predictions look fine on Sentiment140 test set but wrong live | Domain shift — use `capture_and_label.py` to quantify it on your actual queries |