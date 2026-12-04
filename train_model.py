import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

print("Loading dataset...")

# ================= LOAD DATASET =================
df = pd.read_csv("crop_dataset.csv")

# ================= VALIDATE REQUIRED COLUMNS =================
required = ["year","month","city","crop","temperature","humidity","market_price","target_price"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Dataset missing required column: {col}")

print("Base columns OK")

# ================= AUTO-GENERATE MISSING FEATURES =================

# Rainfall
if "rainfall" not in df.columns:
    print("Generating rainfall feature...")
    df["rainfall"] = np.where(
        df["month"].isin([6,7,8,9]),
        np.random.uniform(100,300,len(df)),
        np.random.uniform(0,100,len(df))
    )

# Trend
if "trend" not in df.columns:
    print("Generating trend feature...")
    df["trend"] = np.sign(df["market_price"].diff().fillna(0))

# Quality
if "quality" not in df.columns:
    print("Generating quality feature...")
    df["quality"] = np.clip(
        1 - abs(df["temperature"] - 25) / 40,
        0.5,
        1
    )

# ================= ENCODERS =================
print("Encoding categorical columns...")

le_city = LabelEncoder()
le_crop = LabelEncoder()

df["city"] = le_city.fit_transform(df["city"])
df["crop"] = le_crop.fit_transform(df["crop"])

# ================= FEATURES =================
features = [
    "year",
    "month",
    "city",
    "crop",
    "temperature",
    "humidity",
    "rainfall",
    "market_price",
    "trend",
    "quality"
]

X = df[features]
y = df["target_price"]

print("Total Features Used:", len(features))

# ================= SCALING =================
print("Scaling features...")

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

y = y.values.reshape(-1,1)

# ================= RESHAPE FOR LSTM =================
X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

print("Input shape for model:", X_scaled.shape)

# ================= MODEL =================
print("Building LSTM model...")

model = Sequential()
model.add(LSTM(64, input_shape=(1, X_scaled.shape[2])))
model.add(Dense(32, activation="relu"))
model.add(Dense(1))

model.compile(loss="mse", optimizer="adam")

# ================= TRAIN =================
print("Training model...")

model.fit(X_scaled, y, epochs=15, batch_size=32, verbose=1)

# ================= SAVE =================
print("Saving model and preprocessors...")

model.save("crop_lstm_model.h5")

pickle.dump(scaler, open("scaler.pkl","wb"))
pickle.dump(le_city, open("city_encoder.pkl","wb"))
pickle.dump(le_crop, open("crop_encoder.pkl","wb"))

print("\n✅ Training completed successfully!")
print("Model expects", X.shape[1], "features.")