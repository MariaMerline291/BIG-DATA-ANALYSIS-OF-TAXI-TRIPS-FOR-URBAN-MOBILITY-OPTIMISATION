# model_helper.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, hour, month, sqrt
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor

def init_spark(app_name="NYC Taxi Predictor"):
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    return spark

def load_data(spark, path="NYC.csv", sample_fraction=0.05):
    df = spark.read.csv(path, header=True, inferSchema=True)
    
    # Sample
    if sample_fraction < 1.0:
        df = df.sample(fraction=sample_fraction, seed=42)
    
    # Remove duplicates/nulls
    df = df.dropDuplicates().dropna()
    
    # Compute trip distance km
    df = df.withColumn("trip_distance_km", 
                       sqrt((col("dropoff_latitude") - col("pickup_latitude"))**2 +
                            (col("dropoff_longitude") - col("pickup_longitude"))**2) * 111)
    
    # Extract features
    df = df.withColumn("pickup_hour", hour(col("pickup_datetime"))) \
           .withColumn("pickup_month", month(col("pickup_datetime"))) \
           .select("trip_distance_km", "pickup_hour", "pickup_month", "trip_duration")
    
    return df

def train_gbt(df):
    assembler = VectorAssembler(
        inputCols=["trip_distance_km", "pickup_hour", "pickup_month"],
        outputCol="features"
    )
    df_features = assembler.transform(df).select("features", col("trip_duration").alias("label"))
    
    gbt = GBTRegressor(featuresCol="features", labelCol="label", maxIter=50, maxDepth=5)
    model = gbt.fit(df_features)
    
    return model, assembler