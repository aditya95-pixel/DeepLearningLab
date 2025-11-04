import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Bidirectional, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

tf.random.set_seed(42)
np.random.seed(42)

def create_dataset(sequence, look_back=1):
    X, y = [], []
    for i in range(len(sequence) - look_back):
        X.append(sequence[i:(i + look_back)])
        y.append(sequence[i + look_back])
    return np.array(X), np.array(y)

def build_and_train_model(model_type, X_train, y_train, input_shape):
    model = Sequential()
    if model_type == 'GRU':
        model.add(GRU(50, activation='relu', input_shape=input_shape))
    elif model_type == 'LSTM':
        model.add(LSTM(50, activation='relu', input_shape=input_shape))
    elif model_type == 'Bi-RNN':
        model.add(Bidirectional(GRU(50, activation='relu'), input_shape=input_shape))

    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=200, verbose=0)
    return model

def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test, verbose=0)
    print(predictions)
    mae = mean_absolute_error(y_test, predictions)
    print(f"  {model_name} MAE on test set: {mae:.4f}")
    return mae

print("--- Task 1: Number Prediction ---")
data = np.arange(1, 101)

train_data = data[:80]
test_data = data[80:]

look_back = 5
X_train_num, y_train_num = create_dataset(train_data, look_back)
X_test_num, y_test_num = create_dataset(test_data, look_back)

X_train_num = X_train_num.reshape((X_train_num.shape[0], X_train_num.shape[1], 1))
X_test_num = X_test_num.reshape((X_test_num.shape[0], X_test_num.shape[1], 1))

input_shape_num = (X_train_num.shape[1], X_train_num.shape[2])
gru_num_model = build_and_train_model('GRU', X_train_num, y_train_num, input_shape_num)
lstm_num_model = build_and_train_model('LSTM', X_train_num, y_train_num, input_shape_num)
bi_num_model = build_and_train_model('Bi-RNN', X_train_num, y_train_num, input_shape_num)

print("Evaluating models on out-of-range numbers (86-100)...")
mae_gru=evaluate_model(gru_num_model, X_test_num, y_test_num, 'GRU')
mae_lstm=evaluate_model(lstm_num_model, X_test_num, y_test_num, 'LSTM')
mae_bi_rnn=evaluate_model(bi_num_model, X_test_num, y_test_num, 'Bi-RNN')
if(mae_gru<mae_lstm and mae_gru<mae_bi_rnn):
    print("GRU has the lowest MAE of :",mae_gru)
elif(mae_lstm<mae_bi_rnn):
    print("LSTM has the lowest MAE of :",mae_lstm)
else:
    print("Bi-RNN has the lowest MAE of :",mae_bi_rnn)

print("\n--- Task 2: Text Prediction ---")

corpus = """
The sun did not shine. It was too wet to play. So we sat in the house all that cold, cold, wet day.
I sat there with Sally. We sat there, we two. And I said, "How I wish we had something to do!"
"""

tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts([corpus])
total_chars = len(tokenizer.word_index) + 1
print(f"Total unique characters: {total_chars}")

input_sequences = []
for line in corpus.split('\n'):
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

max_sequence_len = max([len(seq) for seq in input_sequences])
padded_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))
X_text, y_text = padded_sequences[:,:-1], padded_sequences[:,-1]
y_text = tf.keras.utils.to_categorical(y_text, num_classes=total_chars)

def build_text_model(model_type, max_sequence_len, total_chars):
    model = Sequential()
    model.add(Embedding(total_chars, 10, input_length=max_sequence_len - 1))
    if model_type == 'GRU':
        model.add(GRU(100, return_sequences=False))
    elif model_type == 'LSTM':
        model.add(LSTM(100, return_sequences=False))
    elif model_type == 'Bi-RNN':
        model.add(Bidirectional(GRU(100)))
    model.add(Dense(total_chars, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

gru_text_model = build_text_model('GRU', max_sequence_len, total_chars)
gru_text_model.fit(X_text, y_text, epochs=100, verbose=0)

lstm_text_model = build_text_model('LSTM', max_sequence_len, total_chars)
lstm_text_model.fit(X_text, y_text, epochs=100, verbose=0)

bi_text_model = build_text_model('Bi-RNN', max_sequence_len, total_chars)
bi_text_model.fit(X_text, y_text, epochs=100, verbose=0)

def generate_text(model, seed_text, next_chars, max_sequence_len):
    output_text = seed_text
    for _ in range(next_chars):
        token_list = tokenizer.texts_to_sequences([output_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)
        predicted_char_index = np.argmax(predicted_probs)
        for char, index in tokenizer.word_index.items():
            if index == predicted_char_index:
                output_text += char
                break
    return output_text

seed_text = "The "
print(f"\nSeed text: '{seed_text}'")
print("Generated text (GRU):")
print(f"  {generate_text(gru_text_model, seed_text, 50, max_sequence_len)}")
print("Generated text (LSTM):")
print(f"  {generate_text(lstm_text_model, seed_text, 50, max_sequence_len)}")
print("Generated text (Bi-RNN):")
print(f"  {generate_text(bi_text_model, seed_text, 50, max_sequence_len)}")

import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Bidirectional
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')


def create_dataset(dataset, look_back=1):
    X, Y = [], []
    for i in range(len(dataset) - look_back):
        a = dataset[i:(i + look_back), 0]
        X.append(a)
        Y.append(dataset[i + look_back, 0])
    return np.array(X), np.array(Y)

def build_and_train_model(model_type, X_train, y_train, input_shape):
    print(f"\n--- Building and training {model_type} model ---")
    model = Sequential()

    if model_type == 'GRU':
        model.add(GRU(50, return_sequences=True, input_shape=input_shape))
        model.add(GRU(50, return_sequences=False))
        model.add(Dense(1))
    elif model_type == 'LSTM':
        model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
        model.add(LSTM(50, return_sequences=False))
        model.add(Dense(1))
    elif model_type == 'Bi-RNN':
        model.add(Bidirectional(LSTM(50, return_sequences=True), input_shape=input_shape))
        model.add(Bidirectional(LSTM(50)))
        model.add(Dense(1))
    else:
        raise ValueError("Invalid model_type. Choose from 'GRU', 'LSTM', or 'Bi-RNN'.")

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
    print(f"{model_type} model training complete.")
    return model


def evaluate_model(model, X_test, y_test, model_name):
    scores = model.evaluate(X_test, y_test, verbose=0)
    print(f"[{model_name}] Test Mean Squared Error: {scores:.4f}")


if __name__ == '__main__':
    print("\n--- Task 3: Time Series Prediction ---")

    print("Downloading AAPL stock data...")
    aapl_data = yf.download('AAPL', period='5y')
    data = aapl_data['Close'].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    train_size = int(len(scaled_data) * 0.8)
    train_data_ts = scaled_data[0:train_size, :]
    test_data_ts = scaled_data[train_size:len(scaled_data), :]
    look_back_ts = 20
    X_train_ts, y_train_ts = create_dataset(train_data_ts, look_back_ts)
    X_test_ts, y_test_ts = create_dataset(test_data_ts, look_back_ts)

    X_train_ts = X_train_ts.reshape(X_train_ts.shape[0], X_train_ts.shape[1], 1)
    X_test_ts = X_test_ts.reshape(X_test_ts.shape[0], X_test_ts.shape[1], 1)

    input_shape_ts = (X_train_ts.shape[1], X_train_ts.shape[2])
    gru_ts_model = build_and_train_model('GRU', X_train_ts, y_train_ts, input_shape_ts)
    lstm_ts_model = build_and_train_model('LSTM', X_train_ts, y_train_ts, input_shape_ts)
    bi_ts_model = build_and_train_model('Bi-RNN', X_train_ts, y_train_ts, input_shape_ts)

    gru_preds = gru_ts_model.predict(X_test_ts)
    lstm_preds = lstm_ts_model.predict(X_test_ts)
    bi_preds = bi_ts_model.predict(X_test_ts)

    gru_preds = scaler.inverse_transform(gru_preds)
    lstm_preds = scaler.inverse_transform(lstm_preds)
    bi_preds = scaler.inverse_transform(bi_preds)
    y_test_ts = scaler.inverse_transform(y_test_ts.reshape(-1, 1))

    test_range = np.arange(train_size + look_back_ts, len(scaled_data))

    plt.figure(figsize=(15, 7))
    plt.plot(scaler.inverse_transform(scaled_data), label='Actual Data')
    plt.plot(test_range, gru_preds, label='GRU Predictions')
    plt.plot(test_range, lstm_preds, label='LSTM Predictions')
    plt.plot(test_range, bi_preds, label='Bi-RNN Predictions')
    plt.title('Time Series Prediction on AAPL Stock Data')
    plt.xlabel('Time Step')
    plt.ylabel('Stock Price ($)')
    plt.legend()
    plt.show()

    print("\nEvaluation Metrics for Time Series Prediction:")
    evaluate_model(gru_ts_model, X_test_ts, y_test_ts, 'GRU')
    evaluate_model(lstm_ts_model, X_test_ts, y_test_ts, 'LSTM')
    evaluate_model(bi_ts_model, X_test_ts, y_test_ts, 'Bi-RNN')