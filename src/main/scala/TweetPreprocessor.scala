import org.apache.spark.sql.{SparkSession, DataFrame}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

object TweetPreprocessor {
 val INPUT_PATH = "hdfs://localhost:9000/tweetanalysis/tweets_10GB.csv"
  val OUTPUT_PATH =
    "hdfs://localhost:9000/tweetanalysis/processed/cleaned_tweets"

  // Sentiment140 schema: sentiment, id, date, query, user, text
  val tweetSchema = StructType(
    Array(
      StructField("sentiment", IntegerType, nullable = true),
      StructField("id", LongType, nullable = true),
      StructField("date", StringType, nullable = true),
      StructField("query", StringType, nullable = true),
      StructField("user", StringType, nullable = true),
      StructField("text", StringType, nullable = true)
    )
  )

// SPARK SESSION
  def createSparkSession(): SparkSession = {
    val spark = SparkSession
      .builder()
      .appName("TweetPreprocessor_Stage1")
      .config("spark.sql.shuffle.partitions", "200")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    println("=" * 70)
    println("TWEET PREPROCESSOR")
    println("=" * 70)
    println(s"Spark Version: ${spark.version}")
    println("=" * 70)

    spark
  }

// DATA LOADING
  def loadRawData(spark: SparkSession): DataFrame = {
    println("\n" + "=" * 70)
    println("LOADING RAW DATA FROM HDFS")
    println("=" * 70)

    val df = spark.read
      .option("header", "false")
      .option("mode", "DROPMALFORMED")
      .option("escape", "\"")
      .schema(tweetSchema)
      .csv(INPUT_PATH)

    val totalRecords = df.count()
    println(s"Input Path: $INPUT_PATH")
    println(f"Total Records Loaded: $totalRecords%,d")
    println(s"Columns: ${df.columns.mkString(", ")}")
    println("\nSample Raw Data:")
    df.show(5, truncate = 50)

    df
  }

// TEXT PREPROCESSING
  def preprocessText(df: DataFrame): DataFrame = {
    println("\n" + "=" * 70)
    println("TEXT PREPROCESSING")
    println("=" * 70)

    val dfCleaned = df
      .withColumn("cleaned_text", lower(col("text")))
      .withColumn(
        "cleaned_text",
        regexp_replace(col("cleaned_text"), "http\\S+|www\\S+", "")
      )
      .withColumn(
        "cleaned_text",
        regexp_replace(col("cleaned_text"), "@\\w+", "")
      )
      .withColumn("cleaned_text", regexp_replace(col("cleaned_text"), "#", ""))
      .withColumn(
        "cleaned_text",
        regexp_replace(col("cleaned_text"), "[^a-zA-Z\\s]", "")
      )
      .withColumn(
        "cleaned_text",
        regexp_replace(col("cleaned_text"), "\\s+", " ")
      )
      .withColumn("cleaned_text", trim(col("cleaned_text")))
      .filter(col("cleaned_text").isNotNull && length(col("cleaned_text")) > 0)
      .select(
        col("sentiment"),
        col("id"),
        col("user"),
        col("text").as("original_text"),
        col("cleaned_text")
      )

    val cleanedCount = dfCleaned.count()
    println(s"Records after cleaning: $cleanedCount")
    println("\nSample Cleaned Data:")
    dfCleaned.show(5, truncate = 50)

    dfCleaned
  }

// WRITE TO HDFS (PARQUET)
  def writeToHDFS(df: DataFrame): Unit = {
    println("\n" + "=" * 70)
    println("WRITING PROCESSED DATA TO HDFS")
    println("=" * 70)

    println(s"Output Path: $OUTPUT_PATH")

    df.write
      .mode("overwrite")
      .parquet(OUTPUT_PATH)

    println("Write completed successfully!")
  }

// MAIN
  def main(args: Array[String]): Unit = {
    var spark: SparkSession = null

    try {
      // Initialize Spark
      spark = createSparkSession()

      // Load raw data from HDFS
      val rawDf = loadRawData(spark)

      // Preprocess text
      val cleanedDf = preprocessText(rawDf)

      // Write to HDFS as Parquet
      writeToHDFS(cleanedDf)

      println("\n" + "=" * 70)
      println("PREPROCESSING COMPLETED SUCCESSFULLY")
      println("=" * 70)
      println(s"Output: $OUTPUT_PATH")

    } catch {
      case e: Exception =>
        println(s"\n[ERROR] Preprocessing failed: ${e.getMessage}")
        e.printStackTrace()
        throw e
    } finally {
      if (spark != null) {
        spark.stop()
        println("\nSpark session stopped.")
      }
    }
  }
}
