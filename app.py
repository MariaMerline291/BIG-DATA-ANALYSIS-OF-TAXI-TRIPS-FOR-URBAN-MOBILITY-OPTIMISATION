# app.py
import os
import streamlit as st
from pyspark.sql import SparkSession, Row
from pyspark.sql.functions import col, hour, month, sqrt
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor


# Windows-friendly Spark setup

# Explicitly set Python executables
os.environ["PYSPARK_PYTHON"] = r"C:\Users\91805\AppData\Local\Programs\Python\Python310\python.exe"
os.environ["PYSPARK_DRIVER_PYTHON"] = r"C:\Users\91805\AppData\Local\Programs\Python\Python310\python.exe"

# Initialize Spark (limit cores to 2 to avoid worker overload)
spark = (
    SparkSession.builder
    .master("local[2]")  # safer on Windows
    .appName("NYC Taxi Analytics")
    .config("spark.sql.execution.arrow.pyspark.enabled", "false")  # avoid Arrow/Python worker issues
    .config("spark.driver.memory", "4g")  # reduce memory for local
    .getOrCreate()
)

st.set_page_config(page_title="NYC Taxi Big Data Analytics", layout="wide")
st.title("🚖 NYC Taxi Big Data Analytics & Duration Predictor")


# Sidebar Instructions (Safe)
st.sidebar.header("Instructions")
st.sidebar.markdown("""
- Use the sliders to choose trip distance, pickup hour, and month.
- Predicted trip duration is approximate.
- Visualizations show sample data from NYC taxis.
""")







# Load & preprocess data

@st.cache_resource
def load_data():
    df = spark.read.csv("NYC.csv", header=True, inferSchema=True)
    df = df.dropDuplicates().dropna()

    # Compute trip distance in km
    df = df.withColumn(
        "trip_distance_km",
        sqrt((col("dropoff_latitude") - col("pickup_latitude"))**2 +
             (col("dropoff_longitude") - col("pickup_longitude"))**2) * 111
    ).withColumn("pickup_hour", hour(col("pickup_datetime"))) \
     .withColumn("pickup_month", month(col("pickup_datetime"))) \
     .select("trip_distance_km", "pickup_hour", "pickup_month", "trip_duration")

    # Sample fraction to prevent Python worker timeout
    df = df.sample(fraction=0.05, seed=42)
    return df

df = load_data()


# Train GBT model

@st.cache_resource
def train_model(_df):
    assembler = VectorAssembler(
        inputCols=["trip_distance_km", "pickup_hour", "pickup_month"],
        outputCol="features"
    )
    data = assembler.transform(_df).select("features", col("trip_duration").alias("label"))
    gbt = GBTRegressor(featuresCol="features", labelCol="label", maxIter=50, maxDepth=5)
    model = gbt.fit(data)
    return model, assembler

gbt_model, assembler = train_model(df)

# Predict function (safe)

def predict_duration(trip_distance, pickup_hour, pickup_month):
    new_trip = spark.createDataFrame([Row(
        trip_distance_km=trip_distance,
        pickup_hour=pickup_hour,
        pickup_month=pickup_month
    )])
    features = assembler.transform(new_trip)
    # Use head()[0] instead of collect() to avoid Py4J worker timeout
    pred_row = gbt_model.transform(features).select("prediction").head()
    return pred_row[0]


# Streamlit Tabs

tab1, tab2, tab3, tab4 = st.tabs(["Prediction", "Visualization", "Analytics", "Sample Batch"])

# Tab 1: Single Prediction
with tab1:
    st.header("Interactive Trip Duration Prediction")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        trip_distance = st.slider(
            "Trip Distance (km)", 0.1, 20.0, 3.0, 0.1,
            help="Distance between pickup and dropoff points in kilometers"
    )
    with col2:
        pickup_hour = st.slider(
            "Pickup Hour", 0, 23, 9, 1,
            help="Hour of the day when the trip starts"
        )
    with col3:
        pickup_month = st.slider(
            "Pickup Month", 1, 12, 6, 1,
            help="Month of the year when the trip occurs"
        )

    prediction = predict_duration(trip_distance, pickup_hour, pickup_month)
    st.metric("Predicted Trip Duration (seconds)", round(prediction, 2), delta="±50s")

# Tab 2: Visualizations
with tab2:
    st.header("Data Visualizations")
    hourly_df = df.groupBy("pickup_hour").count().orderBy("pickup_hour")
    st.subheader("Hourly Taxi Demand")


    st.subheader("Dataset Summary")
    st.write(df.limit(5).toPandas())  # shows first 5 rows
    st.write("Total trips in dataset:", df.count())


    st.line_chart(hourly_df.limit(500).toPandas().set_index("pickup_hour")["count"])

    avg_duration_df = df.groupBy("pickup_hour").agg({"trip_duration": "avg"}).orderBy("pickup_hour")
    st.subheader("Average Trip Duration by Hour")
    st.line_chart(avg_duration_df.limit(500).toPandas().set_index("pickup_hour")["avg(trip_duration)"])

# Tab 3: Analytics
with tab3:
    st.header("Model Analytics & Insights")
    data = assembler.transform(df).select("features", col("trip_duration").alias("label"))
    pred = gbt_model.transform(data)
    pred_pd = pred.limit(1000).toPandas()  # limit to prevent timeout

    rmse = ((pred_pd["label"] - pred_pd["prediction"])**2).mean()**0.5
    r2 = 1 - ((pred_pd["label"] - pred_pd["prediction"])**2).sum() / ((pred_pd["label"] - pred_pd["label"].mean())**2).sum()

    st.metric("RMSE", round(rmse, 2), delta="lower is better")
    st.metric("R² Score", round(r2, 2), delta="higher is better")

# Tab 4: Sample Batch Predictions
# Tab 4: Sample Batch Predictions
with tab4:
    st.header("Batch Predictions Demo")
    sample_df = df.limit(5)  # ✅ take first 5 rows safely
    batch_features = assembler.transform(sample_df)
    batch_pred = gbt_model.transform(batch_features).select(
        "trip_distance_km", "pickup_hour", "pickup_month", "prediction"
    )
    st.dataframe(batch_pred.toPandas())