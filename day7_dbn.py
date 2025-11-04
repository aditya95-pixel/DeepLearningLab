import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

def generate_bar_patterns(n_samples=20, size=16):
    data = []
    labels = []
    for _ in range(n_samples):
        img = np.zeros((size, size))
        if np.random.rand() > 0.5:
            row = np.random.randint(0, size)
            img[row, :] = 1
            labels.append(0)
        else:
            col = np.random.randint(0, size)
            img[:, col] = 1
            labels.append(1)
        data.append(img.flatten())
    return np.array(data), np.array(labels)

X_bars, y_bars = generate_bar_patterns(12, 16)

fig, axes = plt.subplots(2, 6, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_bars[i].reshape(16, 16), cmap='gray')
    ax.set_title("Horizontal" if y_bars[i] == 0 else "Vertical")
    ax.axis('off')
plt.suptitle("Binary 16×16 Bar Pattern Dataset")
plt.show()

X_gauss, y_gauss = make_classification(
    n_samples=400,
    n_features=50,
    n_informative=10,
    n_redundant=0,
    n_classes=4,
    n_clusters_per_class=1,
    random_state=42
)

scaler = StandardScaler()
X_gauss_norm = scaler.fit_transform(X_gauss)

plt.figure(figsize=(6, 5))
plt.scatter(X_gauss_norm[:, 0], X_gauss_norm[:, 1], c=y_gauss, cmap='tab10', alpha=0.7)
plt.title("4-Class, 50-Feature Gaussian Mixture (First 2 Features)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Class")
plt.show()

class RBM:
    def __init__(self, n_visible, n_hidden, lr=0.1, k=1):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.lr = lr
        self.k = k
        self.W = np.random.normal(0, 0.01, (n_visible, n_hidden))
        self.b = np.zeros(n_visible)
        self.c = np.zeros(n_hidden)
    def sigmoid(self, x):
        return 1.0 / (1 + np.exp(-x))
    def sample_h(self, v):
        h_prob = self.sigmoid(np.dot(v, self.W) + self.c)
        h_sample = (np.random.rand(*h_prob.shape) < h_prob).astype(float)
        return h_prob, h_sample
    def sample_v(self, h):
        v_prob = self.sigmoid(np.dot(h, self.W.T) + self.b)
        v_sample = (np.random.rand(*v_prob.shape) < v_prob).astype(float)
        return v_prob, v_sample
    def contrastive_divergence(self, v0):
        h0_prob, h0_sample = self.sample_h(v0)
        vk = v0
        hk = h0_sample
        for _ in range(self.k):
            v_prob, vk = self.sample_v(hk)
            h_prob, hk = self.sample_h(vk)
        self.W += self.lr * (np.dot(v0.T, h0_prob) - np.dot(vk.T, h_prob)) / v0.shape[0]
        self.b += self.lr * np.mean(v0 - vk, axis=0)
        self.c += self.lr * np.mean(h0_prob - h_prob, axis=0)
        error = np.mean((v0 - vk) ** 2)
        return error
    def fit(self, X, n_epochs=10, batch_size=10):
        n_samples = X.shape[0]
        errors = []
        for epoch in range(n_epochs):
            np.random.shuffle(X)
            batch_errors = []
            for i in range(0, n_samples, batch_size):
                v0 = X[i:i+batch_size]
                batch_errors.append(self.contrastive_divergence(v0))
            mean_error = np.mean(batch_errors)
            errors.append(mean_error)
            print(f"Epoch {epoch+1}/{n_epochs}, Reconstruction Error: {mean_error:.4f}")
        return errors
    def transform(self, X):
        h_prob, _ = self.sample_h(X)
        return h_prob
    def gibbs_sampling(self, h_init, n_steps=1):
        h = h_init
        for _ in range(n_steps):
            v_prob, v_sample = self.sample_v(h)
            h_prob, h_sample = self.sample_h(v_sample)
            h = h_sample
        return v_prob, v_sample

n_visible = 16 * 16
n_hidden = 64

rbm = RBM(n_visible=n_visible, n_hidden=n_hidden, lr=0.1, k=1)
errors = rbm.fit(X_bars, n_epochs=10, batch_size=20)

plt.figure(figsize=(6,4))
plt.plot(range(1, len(errors)+1), errors, marker='o')
plt.title("RBM Reconstruction Error vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.grid(True)
plt.show()

class DBN:
    def __init__(self, layer_sizes, lr=0.1, k=1):
        self.layer_sizes = layer_sizes
        self.rbms = []
        for i in range(len(layer_sizes) - 1):
            rbm = RBM(n_visible=layer_sizes[i], n_hidden=layer_sizes[i + 1], lr=lr, k=k)
            self.rbms.append(rbm)

    def fit(self, X, n_epochs=10, batch_size=10):
        layer_errors = []
        input_data = X
        for i, rbm in enumerate(self.rbms):
            print(f"\nTraining RBM Layer {i+1}/{len(self.rbms)}: {rbm.n_visible} → {rbm.n_hidden}")
            errors = rbm.fit(input_data, n_epochs=n_epochs, batch_size=batch_size)
            layer_errors.append(errors)
            input_data = rbm.transform(input_data)
        return layer_errors
    def transform(self, X):
        out = X
        for rbm in self.rbms:
            out = rbm.transform(out)
        return out
    def generate(self, n_samples=10, gibbs_steps=500):
        top_rbm = self.rbms[-1]
        n_hidden_top = top_rbm.n_hidden
        h = (np.random.rand(n_samples, n_hidden_top) < 0.5).astype(float)
        v_prob, v_sample = top_rbm.gibbs_sampling(h, n_steps=gibbs_steps)
        h_down = v_prob
        for rbm in reversed(self.rbms[:-1]):
            v_prob = rbm.sigmoid(np.dot(h_down, rbm.W.T) + rbm.b)
            h_down = v_prob
        generated_samples = h_down
        return generated_samples

dbn = DBN(layer_sizes=[50, 64, 32, 16], lr=0.05, k=1)
layer_errors = dbn.fit(X_gauss_norm, n_epochs=10, batch_size=20)

plt.figure(figsize=(8, 5))
for i, errors in enumerate(layer_errors):
    plt.plot(range(1, len(errors) + 1), errors, marker='o', label=f'Layer {i+1}')
plt.title("DBN Layer-wise Reconstruction Error")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)
plt.show()

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_gauss_norm, y_gauss, test_size=0.3, random_state=42)

dbn = DBN(layer_sizes=[50, 64, 32, 16], lr=0.05, k=1)
dbn.fit(X_train, n_epochs=10, batch_size=20)

X_train_dbn = dbn.transform(X_train)
X_test_dbn = dbn.transform(X_test)

print("\nFeature shapes:")
print("Raw:", X_train.shape, "→ DBN features:", X_train_dbn.shape)

clf_raw = LogisticRegression(max_iter=1000)
clf_raw.fit(X_train, y_train)

clf_dbn = LogisticRegression(max_iter=1000)
clf_dbn.fit(X_train_dbn, y_train)

y_pred_raw = clf_raw.predict(X_test)
y_pred_dbn = clf_dbn.predict(X_test_dbn)

def evaluate_model(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro')
    rec = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"\n{name} Results:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    return acc, prec, rec, f1

metrics_raw = evaluate_model(y_test, y_pred_raw, "Logistic Regression (Raw Data)")
metrics_dbn = evaluate_model(y_test, y_pred_dbn, "Logistic Regression (DBN Features)")

labels = ['Accuracy', 'Precision', 'Recall', 'F1-score']
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(7, 5))
plt.bar(x - width/2, metrics_raw, width, label='Raw Data')
plt.bar(x + width/2, metrics_dbn, width, label='DBN Features')
plt.xticks(x, labels)
plt.ylabel("Score")
plt.title("Performance Comparison: Raw vs DBN Features")
plt.legend()
plt.ylim(0, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()

dbn = DBN(layer_sizes=[50, 64, 32, 16], lr=0.05, k=1)
dbn.fit(X_gauss_norm, n_epochs=10, batch_size=20)

synthetic_samples = dbn.generate(n_samples=10, gibbs_steps=200)

print("Generated synthetic data shape:", synthetic_samples.shape)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(X_gauss_norm[:10], aspect='auto', cmap='coolwarm')
plt.title("Real Data Samples (First 10)")
plt.xlabel("Features")
plt.ylabel("Samples")

plt.subplot(1, 2, 2)
plt.imshow(synthetic_samples, aspect='auto', cmap='coolwarm')
plt.title("DBN-Generated Synthetic Samples")
plt.xlabel("Features")

plt.tight_layout()
plt.show()