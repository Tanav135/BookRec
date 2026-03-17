from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
import os

print("Starting Spark session...")

spark = SparkSession.builder \
    .appName("BookRecommendationALS") \
    .getOrCreate()

print("Spark session started")


# =========================
# Load Cleaned Ratings
# =========================

ratings = spark.read.csv(
    "../data/ratings_clean.csv",
    header=True,
    inferSchema=True
)

print("Ratings dataset loaded")
ratings.show(5)


# =========================
# Train-Test Split
# =========================

train, test = ratings.randomSplit([0.8, 0.2], seed=42)

print("Train/Test split done")


# =========================
# Build ALS Model
# =========================

als = ALS(
    userCol="user_id",
    itemCol="book_id",
    ratingCol="rating",
    rank=20,
    maxIter=10,
    regParam=0.1,
    coldStartStrategy="drop"
)

print("Training ALS model...")

model = als.fit(train)

print("Model training completed")


# =========================
# Make Predictions
# =========================

predictions = model.transform(test)

print("Predictions generated")
predictions.show(5)


# =========================
# Evaluate Model
# =========================

evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)

rmse = evaluator.evaluate(predictions)

print("Model Evaluation")
print("RMSE =", rmse)

# =========================
# Save Model (Safe Method)
# =========================
print("Saving model factors using pandas...")

# Convert Spark DataFrames to pandas
user_factors_pd = model.userFactors.toPandas()
item_factors_pd = model.itemFactors.toPandas()

# Save using pandas (bypasses Hadoop filesystem)
user_factors_pd.to_csv("../model/user_factors.csv", index=False)
item_factors_pd.to_csv("../model/item_factors.csv", index=False)

print("Model factors saved successfully")

# Stop Spark
# =========================

spark.stop()

print("Spark session stopped")
print("Training pipeline completed successfully")