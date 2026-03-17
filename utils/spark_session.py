import py
from pyspark.sql import SparkSession

def get_spark():

    spark = SparkSession.builder \
        .appName("BookRecSystem") \
        .getOrCreate()

    return spark