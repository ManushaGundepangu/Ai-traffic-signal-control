import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow import keras
from tensorflow.keras import layers
import joblib

SEQ_LEN = 6  # use the past 6 time-steps (1.5 hours, since data is 15-min intervals) to predict the next

df = pd.read_csv("../data/Traffic.csv")
df['Hour'] = pd.to_datetime(df['Time']).dt.hour
day_encoder = LabelEncoder()
df['DayOfWeek_num'] = day_encoder.fit_transform(df['Day of the week'])

FEATURES = ['Hour', 'Date', 'DayOfWeek_num', 'CarCount', 'BikeCount', 'BusCount', 'TruckCount']
TARGET = 'Traffic Situation'

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df[FEATURES])

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(df[TARGET])

# Build overlapping sequences: each sample = past SEQ_LEN rows -> predict the NEXT row's label
def make_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = make_sequences(X_scaled, y, SEQ_LEN)

split = int(len(X_seq) * 0.8)
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

model = keras.Sequential([
    layers.Input(shape=(SEQ_LEN, len(FEATURES))),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(len(target_encoder.classes_), activation='softmax'),
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=15, batch_size=32, verbose=2)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nLSTM Test Accuracy: {test_acc:.4f}")

model.save("lstm_model.keras")
joblib.dump(scaler, "lstm_scaler.pkl")