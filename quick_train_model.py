"""
Quick Model Training Script
Generates disruption_severity_model.pkl with dill serialization
"""

import warnings
warnings.filterwarnings('ignore')

print("Starting model training...")
print("=" * 60)

# 1. Import libraries
print("\n[1/8] Importing libraries...")
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, trim, lower, coalesce, datediff, to_timestamp, 
    hour, dayofweek, month, length
)
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import dill
import os

print("✓ Libraries imported")

# 2. Initialize Spark
print("\n[2/8] Initializing Spark...")
spark = SparkSession.builder \
    .appName("QuickDisruptionModel") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
print("✓ Spark initialized")

# 3. Load data
print("\n[3/8] Loading disruption data...")
situations = spark.read.csv("disruption_parsed_data/situations/*.csv", header=True, inferSchema=True)
validity = spark.read.csv("disruption_parsed_data/validity/*.csv", header=True, inferSchema=True)
consequences = spark.read.csv("disruption_parsed_data/consequences/*.csv", header=True, inferSchema=True)
networks = spark.read.csv("disruption_parsed_data/networks/*.csv", header=True, inferSchema=True)
stop_points = spark.read.csv("disruption_parsed_data/stop_points/*.csv", header=True, inferSchema=True)

# Merge data
df = situations.join(validity, on="SituationNumber", how="left") \
    .join(consequences, on="SituationNumber", how="left") \
    .join(networks, on="SituationNumber", how="left") \
    .join(stop_points, on="SituationNumber", how="left")

print(f"✓ Loaded {df.count()} disruption records")

# 4. Feature engineering
print("\n[4/8] Engineering features...")
df = df.withColumn("StartTime", to_timestamp(col("StartTime"))) \
    .withColumn("EndTime", to_timestamp(col("EndTime"))) \
    .withColumn("Duration", datediff(col("EndTime"), col("StartTime"))) \
    .withColumn("Hour", hour(col("StartTime"))) \
    .withColumn("DayOfWeek", dayofweek(col("StartTime"))) \
    .withColumn("Month", month(col("StartTime"))) \
    .withColumn("IsWeekend", when(col("DayOfWeek").isin([1, 7]), 1).otherwise(0)) \
    .withColumn("IsPlanned", when(lower(col("Planned")) == "true", 1).otherwise(0)) \
    .withColumn("Description_Length", length(col("Description"))) \
    .withColumn("Summary_Length", length(col("Summary"))) \
    .withColumn("Reason", lower(trim(col("Reason")))) \
    .withColumn("Progress", lower(trim(col("Progress"))))

# Create severity target
df = df.withColumn("Severity",
    when((col("Duration") > 60) | (lower(col("Condition")) == "roadclosed"), "Severe")
    .when((col("Duration") > 7) | (lower(col("Condition")) == "roadworks"), "Moderate")
    .otherwise("Normal")
)

df = df.dropna(subset=["Duration", "Latitude", "Longitude", "Severity"])
print(f"✓ Features engineered: {len(df.columns)} columns")

# 5. Prepare training data
print("\n[5/8] Preparing training data...")
pdf = df.toPandas()

# Encode categorical features
encoders = {}
for col_name in ['Reason', 'Progress', 'StopPointName']:
    if col_name in pdf.columns:
        le = LabelEncoder()
        pdf[f'{col_name}_Encoded'] = le.fit_transform(pdf[col_name].fillna('unknown'))
        encoders[col_name] = le

# Select features
feature_cols = [
    'Duration', 'Hour', 'DayOfWeek', 'Month', 'IsWeekend', 'IsPlanned',
    'Description_Length', 'Summary_Length', 'Latitude', 'Longitude',
    'Reason_Encoded', 'Progress_Encoded', 'StopPointName_Encoded'
]

X = pdf[feature_cols].fillna(0)
y = pdf['Severity']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# 6. Train model
print("\n[6/8] Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✓ Model trained - Accuracy: {accuracy*100:.2f}%")

# 7. Define delay prediction function
print("\n[7/8] Creating delay prediction function...")
def predict_delay(severity, duration_days, reason, is_planned):
    """
    Estimate delay in minutes based on disruption characteristics
    """
    base_delay = {'Severe': 30, 'Moderate': 10, 'Normal': 2}
    delay = base_delay.get(severity, 10)
    
    if duration_days > 90:
        delay *= 1.5
    elif duration_days > 30:
        delay *= 1.3
    elif duration_days < 7:
        delay *= 0.8
    
    high_impact_reasons = ['roadclosed', 'accident', 'emergencyengineeringwork']
    if reason in high_impact_reasons:
        delay *= 1.4
    
    if is_planned == 1:
        delay *= 0.9
    
    import random
    random.seed(42)
    delay = delay * random.uniform(0.8, 1.2)
    
    return round(delay, 1)

print("✓ Delay predictor created")

# 8. Save model
print("\n[8/8] Saving model with dill...")
stop_coords_df = pdf[['StopPointName', 'Latitude', 'Longitude']].drop_duplicates(subset=['StopPointName'])
stop_coordinates_dict = {}
for _, row in stop_coords_df.iterrows():
    stop_coordinates_dict[row['StopPointName']] = {
        'Latitude': row['Latitude'],
        'Longitude': row['Longitude']
    }

model_artifacts = {
    'model': model,
    'encoders': encoders,
    'feature_names': feature_cols,
    'stop_names': list(pdf['StopPointName'].unique()),
    'stop_coordinates': stop_coordinates_dict,
    'delay_predictor': predict_delay,
    'metadata': {
        'accuracy': accuracy,
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'classes': list(model.classes_)
    }
}

with open('disruption_severity_model.pkl', 'wb') as f:
    dill.dump(model_artifacts, f)

print("✓ Model saved as 'disruption_severity_model.pkl'")
print(f"   File size: {os.path.getsize('disruption_severity_model.pkl') / 1024 / 1024:.2f} MB")
print(f"   Stop points: {len(model_artifacts['stop_names'])}")

# Test loading
with open('disruption_severity_model.pkl', 'rb') as f:
    test = dill.load(f)
    test_delay = test['delay_predictor']('Severe', 120, 'roadclosed', 1)
    print(f"   Delay test: {test_delay} minutes")

print("\n" + "=" * 60)
print("✅ MODEL READY! You can now run: streamlit run app.py")
print("=" * 60)

spark.stop()
