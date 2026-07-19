import os
from pathlib import Path
import shutil
import sys

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, when, to_json, struct, udf, lit, round as spark_round, substring
from pyspark.sql.types import StringType, StructType, StructField
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

from text_clean import clean_text  # same function used to build the training set

# --- Config: adjust to your environment -----------------------------------
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_INPUT_TOPIC = os.getenv("KAFKA_INPUT_TOPIC", "tweets")
KAFKA_OUTPUT_TOPIC = os.getenv("KAFKA_OUTPUT_TOPIC", "tweet_sentiment")  # set empty to skip write-back
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "./checkpoints/tweet_sentiment")

MODEL_PATH = os.getenv("MODEL_PATH", "./trained_model/spark_pipeline")
SPARK_KAFKA_PACKAGE = os.getenv("SPARK_KAFKA_PACKAGE", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1")
POSITIVE_THRESHOLD = float(os.getenv("POSITIVE_THRESHOLD", "0.75"))
NEGATIVE_THRESHOLD = float(os.getenv("NEGATIVE_THRESHOLD", "0.25"))
# ---------------------------------------------------------------------------


def _configure_hadoop_on_windows() -> tuple[str, str]:
    """Ensure Spark can resolve Hadoop binaries on Windows."""
    raw_hadoop_home = os.environ.get("HADOOP_HOME", r"C:\hadoop")
    hadoop_home_path = Path(raw_hadoop_home)

    # Common Windows misconfiguration: "C:hadoop" or "hadoop".
    if not hadoop_home_path.is_absolute() and Path(r"C:\hadoop").exists():
        hadoop_home_path = Path(r"C:\hadoop")

    hadoop_home_path = hadoop_home_path.resolve(strict=False)
    hadoop_home = str(hadoop_home_path)
    hadoop_bin = str(hadoop_home_path / "bin")
    winutils_path = Path(hadoop_bin) / "winutils.exe"

    os.environ["HADOOP_HOME"] = hadoop_home
    os.environ["hadoop.home.dir"] = hadoop_home

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if hadoop_bin not in path_parts:
        os.environ["PATH"] = hadoop_bin + os.pathsep + os.environ.get("PATH", "")

    if os.name == "nt" and not winutils_path.exists():
        raise FileNotFoundError(
            f"Missing required file: {winutils_path}\n"
            "Please place winutils.exe in C:\\hadoop\\bin (or update HADOOP_HOME)."
        )

    return hadoop_home, hadoop_bin


def _clean_text_one(text: str) -> str:
    """Row-wise wrapper around shared cleaning logic."""
    if text is None:
        return ""
    cleaned = clean_text(pd.Series([text]))
    return str(cleaned.iloc[0])


clean_text_udf = udf(_clean_text_one, StringType())


def _resolve_python_executable() -> str:
    """Choose a valid Python executable for Spark workers."""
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


def main():
    hadoop_home, hadoop_bin = _configure_hadoop_on_windows()
    model_path = str(Path(MODEL_PATH).resolve())
    hadoop_home_java = hadoop_home.replace("\\", "/")

    # Make sure driver/executor use a valid Python interpreter (important on Windows).
    python_exec = _resolve_python_executable()
    os.environ["PYSPARK_PYTHON"] = python_exec
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_exec
    os.environ["PYTHONUTF8"] = "1"

    spark = (
        SparkSession.builder
        .appName("TweetSentimentStreaming")
        .config("spark.jars.packages", SPARK_KAFKA_PACKAGE)
        .config("spark.driver.extraJavaOptions", f"-Dio.native.lib.available=false -Dhadoop.home.dir={hadoop_home_java}")
        .config("spark.executor.extraJavaOptions", "-Dio.native.lib.available=false")
        .config("spark.hadoop.hadoop.home.dir", hadoop_home_java)
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print(f"Loading pipeline model from {model_path} ...")
    model = PipelineModel.load(model_path)

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", KAFKA_INPUT_TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
        .selectExpr("CAST(value AS STRING) AS raw_value")
    )

    # Kafka message may be plain text or JSON like {"text": "...", "source": "bluesky"}
    json_schema = StructType([
        StructField("text", StringType()),
        StructField("source", StringType()),
    ])
    parsed = raw_stream.withColumn("parsed", from_json(col("raw_value"), json_schema))
    with_text = parsed.withColumn(
        "text",
        when(col("parsed.text").isNotNull(), col("parsed.text")).otherwise(col("raw_value")),
    ).withColumn(
        "source",
        when(col("parsed.source").isNotNull(), col("parsed.source")).otherwise(lit("unknown")),
    )

    # Clean using the SAME logic as training, then overwrite "text" so the
    # pipeline's stages (which were fit expecting a "text" column) apply directly.
    cleaned = with_text.withColumn("text", clean_text_udf(col("text")))
    cleaned = cleaned.filter(col("text") != "")

    # Runs distributed across executors — no collect(), no driver bottleneck.
    predictions = model.transform(cleaned)

    output = (
        predictions
        .withColumn("prob_array", vector_to_array(col("probability")))
        .withColumn("positive_confidence", col("prob_array")[1])
        .withColumn(
            "sentiment",
            when(col("positive_confidence") >= lit(POSITIVE_THRESHOLD), lit("positive"))
            .when(col("positive_confidence") <= lit(NEGATIVE_THRESHOLD), lit("negative"))
            .otherwise(lit("uncertain")),
        )
        .select(
            col("source"),
            col("raw_value"),
            col("text").alias("cleaned_text"),
            col("prediction").cast("int").alias("model_label"),
            spark_round(col("positive_confidence"), 4).alias("positive_confidence"),
            col("sentiment"),
        )
    )

    output_console = output.select(
        col("source"),
        substring(col("cleaned_text"), 1, 140).alias("cleaned_text"),
        col("sentiment"),
        col("positive_confidence"),
        col("model_label"),
    )

    console_query = (
        output_console.writeStream
        .outputMode("append")
        .format("console")
        .option("truncate", False)
        .trigger(processingTime="5 seconds")
        .start()
    )

    if KAFKA_OUTPUT_TOPIC:
        kafka_output = output.select(
            to_json(struct("cleaned_text", "sentiment", "positive_confidence")).alias("value")
        )
        kafka_query = (
            kafka_output.writeStream
            .format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
            .option("topic", KAFKA_OUTPUT_TOPIC)
            .option("checkpointLocation", CHECKPOINT_DIR)
            .outputMode("append")
            .trigger(processingTime="5 seconds")
            .start()
        )

    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()

# Run with (package version must match your Spark version, e.g. Spark 3.5.x -> scala 2.12):
#   spark-submit \
#     --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
#     streaming_predict.py