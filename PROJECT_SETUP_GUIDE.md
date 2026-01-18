# Tweet Sentiment Analysis - Complete Setup Guide

## Project Overview

A two-stage Big Data pipeline for sentiment analysis on 67M+ tweets using Apache Spark.

| Stage | Language | Purpose |
|-------|----------|---------|
| Stage 1 | Scala Spark | Text preprocessing |
| Stage 2 | PySpark | ML training & evaluation |

---

## Prerequisites

```bash
# Verify installations
java -version          # Java 8 or 11+
scala -version         # Scala 2.12.x
spark-submit --version # Spark 3.x
hadoop version         # Hadoop 3.x
sbt --version          # SBT 1.x
python3 --version      # Python 3.8+
```

---

## Project Structure

```
Senti_Analysis/
├── build.sbt                              # SBT build config
├── project/
│   └── plugins.sbt                        # SBT plugins
├── src/main/scala/
│   └── TweetPreprocessor.scala            # Stage 1: Preprocessing
└── sentiment_ml_pipeline.py               # Stage 2: ML Pipeline
```

---

## Step 1: Create Project Directory

```bash
mkdir -p Senti_Analysis/src/main/scala
mkdir -p Senti_Analysis/project
cd Senti_Analysis
```

---

## Step 2: Create build.sbt

```scala
name := "tweet-sentiment"
version := "1.0"
scalaVersion := "2.12.18"

libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % "3.5.0" % "provided",
  "org.apache.spark" %% "spark-sql" % "3.5.0" % "provided",
  "org.apache.spark" %% "spark-mllib" % "3.5.0" % "provided"
)
```

---

## Step 3: Create project/plugins.sbt

```scala
addSbtPlugin("com.eed3si9n" % "sbt-assembly" % "2.1.1")
```

---

## Step 4: Start HDFS

```bash
# Start Hadoop HDFS
start-dfs.sh

# Verify HDFS is running
hdfs dfs -ls /

# View NameNode UI
open http://localhost:9870
```

---

## Step 5: Upload Data to HDFS

```bash
# Create directory in HDFS
hdfs dfs -mkdir -p /tweetanalysis

# Upload your CSV data
hdfs dfs -put tweets_10GB.csv /tweetanalysis/

# Verify upload
hdfs dfs -ls /tweetanalysis/
```

---

## Step 6: Run Stage 1 - Scala Preprocessing

```bash
# Compile Scala code
sbt package

# Run preprocessing
spark-submit \
  --class TweetPreprocessor \
  --master 'local[*]' \
  --driver-memory 4g \
  target/scala-2.12/tweet-sentiment_2.12-1.0.jar

# Verify output
hdfs dfs -ls /tweetanalysis/processed/cleaned_tweets
```

**What it does:**
- Reads raw CSV from HDFS
- Cleans text (lowercase, remove URLs/mentions/special chars)
- Writes Parquet to HDFS

---

## Step 7: Run Stage 2 - PySpark ML

```bash
# Run ML pipeline
spark-submit \
  --master 'local[*]' \
  --driver-memory 4g \
  sentiment_ml_pipeline.py

# Verify model saved
hdfs dfs -ls /models/sentiment_lr
```

**What it does:**
- Reads Parquet from HDFS
- Tokenization → StopWords → TF-IDF
- Trains Logistic Regression
- Evaluates model (Accuracy, Precision, Recall, F1, AUC)
- Saves model to HDFS

---

## Execution Results

### Stage 1: Preprocessing
| Metric | Value |
|--------|-------|
| Input Records | 67,700,000 |
| After Cleaning | 67,574,798 |
| Output Format | Parquet |

### Stage 2: ML Evaluation
| Metric | Value |
|--------|-------|
| Training Set | 54,058,313 |
| Test Set | 13,516,485 |
| **Accuracy** | **76.48%** |
| **Precision** | **76.54%** |
| **Recall** | **76.48%** |
| **F1-Score** | **76.47%** |
| **AUC-ROC** | **83.88%** |

---

## HDFS Paths

| Path | Content |
|------|---------|
| `/tweetanalysis/tweets_10GB.csv` | Raw input data |
| `/tweetanalysis/processed/cleaned_tweets` | Preprocessed Parquet |
| `/models/sentiment_lr` | Trained ML model |

---

## Quick Reference Commands

| Task | Command |
|------|---------|
| Start HDFS | `start-dfs.sh` |
| Stop HDFS | `stop-dfs.sh` |
| Compile Scala | `sbt package` |
| Run Scala preprocessing | `spark-submit --class TweetPreprocessor --master 'local[*]' target/scala-2.12/tweet-sentiment_2.12-1.0.jar` |
| Run PySpark ML | `spark-submit --master 'local[*]' sentiment_ml_pipeline.py` |
| List HDFS files | `hdfs dfs -ls /path` |
| HDFS storage report | `hdfs dfsadmin -report` |
| View NameNode UI | `open http://localhost:9870` |

---

## Troubleshooting

### HDFS Connection Refused
```bash
# Start HDFS first
start-dfs.sh
# Wait 10 seconds, then retry
```

### Memory Warnings During Spark Job
Normal behavior - Spark spills to disk when RAM is full. Increase memory if needed:
```bash
spark-submit --driver-memory 8g ...
```

### Verify HDFS is Running
```bash
jps
# Should show: NameNode, DataNode, SecondaryNameNode
```

---

## Architecture Diagram

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   HDFS (CSV)    │────▶│ Scala Preprocess│────▶│ HDFS (Parquet)  │
│  67.7M tweets   │     │  Text cleaning  │     │ 67.5M cleaned   │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                                                         ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   HDFS Model    │◀────│   PySpark ML    │◀────│ HDFS (Parquet)  │
│  sentiment_lr   │     │ Train & Evaluate│     │ 67.5M cleaned   │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

---

## Technologies Used

| Technology | Version | Purpose |
|------------|---------|---------|
| Apache Spark | 3.5.0 | Distributed processing |
| Scala | 2.12.18 | Preprocessing code |
| Python/PySpark | 3.x | ML pipeline |
| Hadoop HDFS | 3.x | Distributed storage |
| SBT | 1.x | Scala build tool |
| Spark MLlib | 3.5.0 | ML algorithms |

---

*Generated for Tweet Sentiment Analysis Project*
