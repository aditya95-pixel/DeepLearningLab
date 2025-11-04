import tensorflow as tf
import numpy as np

rnn=tf.keras.layers.SimpleRNN(units=8,return_state=True,return_sequences=False)  #hidden size is 8

input=np.random.rand(1,5,3).astype(np.float32) #batch 1 timesteps 5 features 3

output,hidden_state=rnn(input)
print(output.numpy())
print(hidden_state.numpy())

X = np.array([[7, 8, 9]], dtype=np.float32)
Y=np.array([10],dtype=np.float32)
X=X.reshape((1,3,1))

model=tf.keras.Sequential([
    tf.keras.layers.SimpleRNN(units=16,input_shape=(3,1)),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer="adam",loss="mse")

model.fit(X,Y,epochs=1000,verbose=0)

pred=model.predict(X)
print(X.flatten())
print(pred.flatten()[0])

import matplotlib.pyplot as plt

text="hello world"
chars=sorted(set(text))
char2idx={u:i for i,u in enumerate(chars)}
idx2char=np.array(chars)

text_as_int=np.array([char2idx[c] for c in text])

seq_length = 4
examples_per_epoch = len(text) - seq_length
inputs = []
targets = []
for i in range(examples_per_epoch):
    inputs.append(text_as_int[i:i+seq_length])
    targets.append(text_as_int[i+seq_length])

X = np.array(inputs)
Y = np.array(targets)

vocab_size = len(chars)
embed_dim = 8
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, embed_dim, input_length=seq_length),
    tf.keras.layers.SimpleRNN(16),
    tf.keras.layers.Dense(vocab_size, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

history = model.fit(X, Y, epochs=500, verbose=0)

plt.plot(history.history['loss'])
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

test_input = np.array([[char2idx[c] for c in "hell"]])
pred_idx = np.argmax(model.predict(test_input), axis=-1)[0]
print("Given 'hell' → predicted next char:", idx2char[pred_idx])

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('HistoricalQuotes.csv')
price_columns = ['Close', 'Open', 'High', 'Low']
for col in price_columns:
    df[col] = df[col].str.replace('$', '').astype(float)

df['Date'] = pd.to_datetime(df['Date'], format='mixed')

df = df.sort_values(by='Date')

data = df[['Close']].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(data)

def create_dataset(series, window=60):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window, 0])
        y.append(series[i+window, 0])
    return np.array(X), np.array(y)

window = 60
X, y = create_dataset(scaled, window)
X = X.reshape((X.shape[0], X.shape[1], 1))

split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

model = tf.keras.Sequential([
    tf.keras.layers.SimpleRNN(units=50, return_sequences=True, input_shape=(window, 1)),
    tf.keras.layers.SimpleRNN(units=50),
    tf.keras.layers.Dense(1)
])

model.compile(loss='mean_squared_error', optimizer='adam')

history = model.fit(X_train, y_train, epochs=100, batch_size=64, verbose=1)

train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

train_pred = scaler.inverse_transform(train_pred)
y_train_inv = scaler.inverse_transform(y_train.reshape(-1, 1))
test_pred = scaler.inverse_transform(test_pred)
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

plt.figure(figsize=(10, 4))
plt.plot(history.history['loss'], label='Training Loss')
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(y_test_inv, label='Actual Close Price')
plt.plot(test_pred, label='Predicted Price')
plt.title("Actual vs Predicted Stock Price (Test Set)")
plt.xlabel("Time (days)")
plt.ylabel("Price")
plt.legend()
plt.show()

from sklearn.metrics import mean_squared_error
import math

rmse = math.sqrt(mean_squared_error(y_test_inv, test_pred))
print("Test RMSE:", rmse)