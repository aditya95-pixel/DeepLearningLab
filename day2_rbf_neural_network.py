import numpy as np
from keras.datasets import reuters
from keras.utils import to_categorical
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

(train_data, train_labels), (test_data, test_labels) = reuters.load_data(num_words=5000)

def vectorize_sequences(sequences, dimension=5000):
    results = np.zeros((len(sequences), dimension))
    for i, seq in enumerate(sequences):
        results[i, seq] = 1.0
    return results

x_train = vectorize_sequences(train_data)
x_test = vectorize_sequences(test_data)

y_train = to_categorical(train_labels, num_classes=46)
y_test = to_categorical(test_labels, num_classes=46)

x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=1000, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)

from sklearn.cluster import KMeans
class RBFNetwork:
    def __init__(self, input_dim, num_classes, num_centers, sigma=None):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_centers = num_centers
        self.centers = None
        self.sigma = sigma
        self.weights = None

    def _rbf(self, X, centers, sigma):
        G = np.exp(-cdist(X, centers, 'sqeuclidean') / (2 * sigma ** 2))
        return G

    def _initialize_centers(self, X):
        kmeans = KMeans(n_clusters=self.num_centers, random_state=42, n_init='auto')
        kmeans.fit(X)
        self.centers = kmeans.cluster_centers_

        if self.sigma is None:
            d_max = np.max(cdist(self.centers, self.centers))
            self.sigma = d_max / np.sqrt(2 * self.num_centers)

    def fit(self, X, y, epochs=50, lr=0.01):
        self._initialize_centers(X)
        G = self._rbf(X, self.centers, self.sigma)
        self.weights = np.random.randn(self.num_centers, self.num_classes)

        self.train_errors = []
        for epoch in range(epochs):
            output = G @ self.weights
            error = y - output
            self.weights += lr * G.T @ error / len(X)

            mse = np.mean(error ** 2)
            self.train_errors.append(mse)

    def predict(self, X):
        G = self._rbf(X, self.centers, self.sigma)
        output = G @ self.weights
        return np.argmax(output, axis=1)

    def evaluate(self, X, y_true):
        y_pred = self.predict(X)
        return accuracy_score(np.argmax(y_true, axis=1), y_pred)

input_dim = x_train.shape[1]
num_classes = y_train.shape[1]
num_centers = 50

rbf_net = RBFNetwork(input_dim, num_classes, num_centers)
rbf_net.fit(x_train, y_train, epochs=150, lr=0.1)

train_acc = rbf_net.evaluate(x_train, y_train)
val_acc = rbf_net.evaluate(x_val, y_val)
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

plt.plot(rbf_net.train_errors)
plt.title("Training Mean Squared Error per Epoch")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.grid(True)
plt.show()

test_acc = rbf_net.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")