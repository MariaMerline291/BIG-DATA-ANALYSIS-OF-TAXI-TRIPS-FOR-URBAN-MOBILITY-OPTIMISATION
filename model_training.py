from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import DecisionTreeRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import *
from pyspark.sql.types import *

def train_model():

    spark = SparkSession.builder.appName("TaxiTraining").getOrCreate()

    schema = StructType([
        StructField("id", StringType(), True),
        StructField("vendor_id", IntegerType(), True),
        StructField("pickup_datetime", StringType(), True),
        StructField("dropoff_datetime", StringType(), True),
        StructField("passenger_count", IntegerType(), True),
        StructField("pickup_longitude", DoubleType(), True),
        StructField("pickup_latitude", DoubleType(), True),
        StructField("dropoff_longitude", DoubleType(), True),
        StructField("dropoff_latitude", DoubleType(), True),
        StructField("store_and_fwd_flag", StringType(), True),
        StructField("trip_duration", IntegerType(), True)
    ])

    df = spark.read.csv("NYC.csv", header=True, schema=schema)

    df = df.withColumn("pickup_datetime", to_timestamp("pickup_datetime"))
    df = df.withColumn("pickup_hour", hour("pickup_datetime"))
    df = df.withColumn("pickup_month", month("pickup_datetime"))

    df = df.withColumn(
        "trip_distance_km",
        sqrt(
            (col("dropoff_latitude") - col("pickup_latitude"))**2 +
            (col("dropoff_longitude") - col("pickup_longitude"))**2
        ) * 111
    )

    assembler = VectorAssembler(
        inputCols=["trip_distance_km", "pickup_hour", "pickup_month"],
        outputCol="features"
    )

    data = assembler.transform(df).select(
        "features",
        col("trip_duration").alias("label")
    )

    train, test = data.randomSplit([0.8, 0.2], seed=42)

    model = DecisionTreeRegressor(maxDepth=10).fit(train)

    return model, assembler