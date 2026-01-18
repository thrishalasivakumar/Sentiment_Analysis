"""
Sentiment ML Pipeline - Stage 2 (PySpark)
==========================================
Reads preprocessed data from HDFS, performs NLP feature engineering,
trains Logistic Regression model, and saves to HDFS.

Input:  hdfs://localhost:9000/tweetanalysis/processed/cleaned_tweets (Parquet)
Output: hdfs://localhost:9000/models/sentiment_lr

Usage:
    spark-submit --master local[*] sentiment_ml_pipeline.py
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)


# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_PATH = "hdfs://localhost:9000/tweetanalysis/processed/cleaned_tweets"
MODEL_PATH = "hdfs://localhost:9000/models/sentiment_lr"


# =============================================================================
# SPARK SESSION
# =============================================================================
def create_spark_session():
    """Initialize Spark session."""
    spark = SparkSession.builder \
        .appName("SentimentMLPipeline_Stage2") \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    
    print("=" * 70)
    print("SENTIMENT ML PIPELINE - STAGE 2 (PYSPARK)")
    print("=" * 70)
    print(f"Spark Version: {spark.version}")
    print("=" * 70)
    
    return spark


# =============================================================================
# DATA LOADING
# =============================================================================
def load_processed_data(spark):
    """Load preprocessed data from HDFS Parquet."""
    print("\n" + "=" * 70)
    print("LOADING PROCESSED DATA FROM HDFS")
    print("=" * 70)
    
    df = spark.read.parquet(INPUT_PATH)
    
    total_records = df.count()
    print(f"Input Path: {INPUT_PATH}")
    print(f"Total Records: {total_records:,}")
    print(f"Columns: {df.columns}")
    print("\nSample Data:")
    df.show(5, truncate=50)
    
    return df


# =============================================================================
# SENTIMENT LABELING
# =============================================================================
def create_labels(df):
    """
    Use existing sentiment labels from dataset.
    Convert: 0 (negative) -> 0.0, 4 (positive) -> 1.0
    """
    print("\n" + "=" * 70)
    print("SENTIMENT LABELING")
    print("=" * 70)
    print("Using existing labels: 0 (negative), 4 (positive)")
    
    df_labeled = df.withColumn(
        "label",
        when(col("sentiment") == 4, 1.0).otherwise(0.0)
    )
    
    print("\nLabel distribution:")
    df_labeled.groupBy("sentiment", "label").count().orderBy("sentiment").show()
    
    return df_labeled


# =============================================================================
# NLP FEATURE PIPELINE
# =============================================================================
def build_nlp_pipeline():
    """Build NLP feature engineering pipeline."""
    print("\n" + "=" * 70)
    print("BUILDING NLP PIPELINE")
    print("=" * 70)
    
    # Tokenization
    tokenizer = Tokenizer(inputCol="cleaned_text", outputCol="words")
    print("Stage 1: Tokenizer")
    
    # Stopword removal
    stopwords_remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    print("Stage 2: StopWordsRemover")
    
    # Term Frequency
    hashing_tf = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=10000)
    print("Stage 3: HashingTF (numFeatures=10000)")
    
    # Inverse Document Frequency
    idf = IDF(inputCol="raw_features", outputCol="features", minDocFreq=5)
    print("Stage 4: IDF (minDocFreq=5)")
    
    return [tokenizer, stopwords_remover, hashing_tf, idf]


# =============================================================================
# MODEL TRAINING
# =============================================================================
def train_model(df, pipeline_stages):
    """Train Logistic Regression model."""
    print("\n" + "=" * 70)
    print("MODEL TRAINING")
    print("=" * 70)
    
    # Train/Test split
    train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)
    print(f"Training set: {train_data.count():,}")
    print(f"Testing set: {test_data.count():,}")
    
    # Logistic Regression
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        predictionCol="prediction",
        family="multinomial",
        maxIter=100,
        regParam=0.01
    )
    print("\nLogistic Regression Config:")
    print("  - Family: multinomial")
    print("  - Max Iterations: 100")
    print("  - Regularization: 0.01")
    
    # Build pipeline
    pipeline_stages.append(lr)
    pipeline = Pipeline(stages=pipeline_stages)
    
    print("\nTraining model...")
    model = pipeline.fit(train_data)
    print("Training completed!")
    
    return model, test_data


# =============================================================================
# MODEL EVALUATION
# =============================================================================
def evaluate_model(model, test_data):
    """Evaluate model performance."""
    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    
    predictions = model.transform(test_data)
    
    # Metrics
    evaluators = {
        "Accuracy": MulticlassClassificationEvaluator(metricName="accuracy"),
        "Precision": MulticlassClassificationEvaluator(metricName="weightedPrecision"),
        "Recall": MulticlassClassificationEvaluator(metricName="weightedRecall"),
        "F1-Score": MulticlassClassificationEvaluator(metricName="f1"),
        "AUC-ROC": BinaryClassificationEvaluator(metricName="areaUnderROC")
    }
    
    print("\n" + "-" * 50)
    print("EVALUATION METRICS")
    print("-" * 50)
    print(f"{'Metric':<25} {'Value':>15}")
    print("-" * 50)
    
    for name, evaluator in evaluators.items():
        evaluator.setLabelCol("label")
        if name != "AUC-ROC":
            evaluator.setPredictionCol("prediction")
        else:
            evaluator.setRawPredictionCol("rawPrediction")
        score = evaluator.evaluate(predictions)
        print(f"{name:<25} {score:>15.4f}")
    
    print("-" * 50)
    
    # Sample predictions
    print("\nSample Predictions:")
    predictions.select("cleaned_text", "label", "prediction").show(10, truncate=40)
    
    return predictions


# =============================================================================
# SAVE MODEL
# =============================================================================
def save_model(model):
    """Save trained model to HDFS."""
    print("\n" + "=" * 70)
    print("SAVING MODEL TO HDFS")
    print("=" * 70)
    
    model.write().overwrite().save(MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    spark = None
    
    try:
        # Initialize Spark
        spark = create_spark_session()
        
        # Step 1: Load processed data
        df = load_processed_data(spark)
        
        # Step 2: Create labels
        df_labeled = create_labels(df)
        df_labeled.cache()
        
        # Step 3: Build NLP pipeline
        pipeline_stages = build_nlp_pipeline()
        
        # Step 4: Train model
        model, test_data = train_model(df_labeled, pipeline_stages)
        
        # Step 5: Evaluate model
        evaluate_model(model, test_data)
        
        # Step 6: Save model to HDFS
        save_model(model)
        
        print("\n" + "=" * 70)
        print("STAGE 2 ML PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n[ERROR] ML Pipeline failed: {str(e)}")
        raise
    
    finally:
        if spark:
            spark.stop()
            print("\nSpark session stopped.")


if __name__ == "__main__":
    main()
