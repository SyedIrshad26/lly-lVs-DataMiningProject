# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np

# ==============================
# 2. Upload Dataset
# ==============================
from google.colab import files
uploaded = files.upload()

# Load your file
df = pd.read_csv("transport_delay_RAW_with_all_attributes.csv")

print("First 5 Rows:")
print(df.head())

# ==============================
# 3. Dataset Info
# ==============================
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ==============================
# 4. Handle Missing Values (FIXED)
# ==============================

# Numerical columns → mean
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Categorical columns → mode (NO inplace warning)
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ==============================
# 5. Remove Duplicates
# ==============================
df = df.drop_duplicates()

# ==============================
# 6. Convert Date Columns (FIXED WARNING)
# ==============================

if 'scheduled_departure' in df.columns:
    df['scheduled_departure'] = pd.to_datetime(
        df['scheduled_departure'],
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

if 'scheduled_arrival' in df.columns:
    df['scheduled_arrival'] = pd.to_datetime(
        df['scheduled_arrival'],
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

# ==============================
# 7. Feature Engineering
# ==============================

# Peak Hour (0/1)
def peak_hour(hour):
    if pd.isna(hour):
        return 0
    return 1 if (7 <= hour <= 10 or 17 <= hour <= 20) else 0

if 'scheduled_departure' in df.columns:
    df['Peak_Hour'] = df['scheduled_departure'].dt.hour.apply(peak_hour)

# Target variable: delayed
if 'actual_arrival_delay_min' in df.columns:
    df['delayed'] = df['actual_arrival_delay_min'].apply(lambda x: 1 if x > 5 else 0)

# ==============================
# 8. Encode Categorical Columns
# ==============================
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# ==============================
# 9. Feature Scaling
# ==============================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# ==============================
# 10. Final Output
# ==============================
print("\nCleaned Dataset Preview:")
print(df.head())

# Save cleaned dataset
df.to_csv("cleaned_transport_data.csv", index=False)

print("\n✅ Data Cleaning & Preprocessing Completed Successfully!")