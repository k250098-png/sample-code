import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Scikit-Learn Imports (Labs 9, 10, 11)
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris, load_wine, load_digits, make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report
)

# ==============================================================================
# PART I: LAB 9 — ML WORKFLOW, LINEAR REGRESSION & LOGISTIC REGRESSION (IN-DEPTH)
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. COMPLETE ML PREPROCESSING WORKFLOW (NO DATA LEAKAGE)
# ------------------------------------------------------------------------------
df = pd.DataFrame({
    "experience": [1, 2, 3, None, 5, 6, 7, 8, 9, 10, 3, 5],
    "education":  ["BS", "BS", "MS", "BS", "MS", "PhD", "MS", "PhD", "BS", "PhD", "BS", "MS"],
    "salary_k":   [45, 50, 70, 58, 85, 120, 95, 140, 90, 160, 55, 88]
})

# Step 1: Handle missing values (mean or median)
df["experience"] = df["experience"].fillna(df["experience"].median())

# Step 2: One-Hot Encode categorical text columns (drop_first avoids dummy trap)
df = pd.get_dummies(df, columns=["education"], drop_first=True)

# Step 3: Separate features (X) and target (y)
X = df.drop("salary_k", axis=1)
y = df["salary_k"]

# Step 4: Train/Test Split (use stratify=y for classification datasets)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Step 5: Feature Scaling (EXAM TRAP: fit_transform ONLY on train, transform on test!)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Step 6: Train, Evaluate & Predict New Sample (must match X.columns order)
lr_multi = LinearRegression().fit(X_train_sc, y_train)
y_pred = lr_multi.predict(X_test_sc)
new_sample = pd.DataFrame([[4, True, False]], columns=X.columns)  # e.g., exp=4, education_MS=True, PhD=False
pred_salary = lr_multi.predict(scaler.transform(new_sample))[0]

# ------------------------------------------------------------------------------
# 2. SIMPLE LINEAR REGRESSION (SKLEARN) & REGRESSION METRICS
# ------------------------------------------------------------------------------
# EXAM TRAP: sklearn expects 2D X (n_samples, n_features) -> use .reshape(-1, 1) for 1D arrays!
hours = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0])
marks = np.array([32,  40,  41,  50,  54,  60,  62,  70,  78,  88])

lin_reg = LinearRegression().fit(hours.reshape(-1, 1), marks)
slope = lin_reg.coef_[0]          # m (weight)
intercept = lin_reg.intercept_    # c (bias)
pred_5_5 = lin_reg.predict([[5.5]])[0]

y_hat = lin_reg.predict(hours.reshape(-1, 1))
mae  = mean_absolute_error(marks, y_hat)   # (1/n) * sum(|y - y_hat|)
mse  = mean_squared_error(marks, y_hat)    # (1/n) * sum((y - y_hat)^2)
rmse = np.sqrt(mse)                        # sqrt(MSE)
r2   = r2_score(marks, y_hat)              # 1 - (SS_res / SS_tot), 1.0 = perfect fit

# ------------------------------------------------------------------------------
# 3. LINEAR REGRESSION FROM SCRATCH: CLOSED-FORM OLS & GRADIENT DESCENT
# ------------------------------------------------------------------------------
# Method A: Closed-Form Least Squares Formulas (1 feature)
m_ols = np.sum((hours - hours.mean()) * (marks - marks.mean())) / np.sum((hours - hours.mean()) ** 2)
c_ols = marks.mean() - m_ols * hours.mean()

# Method B: Iterative Gradient Descent (HIGH EXAM PRIORITY - Lab 9 Task 2)
def gradient_descent(x, y, lr=0.01, epochs=1000):
    m, c = 0.0, 0.0
    n = len(x)
    loss_history = []
    for epoch in range(epochs):
        y_pred = m * x + c
        error = y - y_pred
        mse = np.mean(error ** 2)
        loss_history.append(mse)
        # Partial derivatives of MSE = (1/n) * sum((y - (m*x + c))^2)
        dm = (-2 / n) * np.sum(x * error)
        dc = (-2 / n) * np.sum(error)
        m -= lr * dm
        c -= lr * dc
        # if (epoch + 1) % 100 == 0: print(f"Epoch {epoch+1}: MSE={mse:.4f}")
    return m, c, loss_history

m_gd, c_gd, losses = gradient_descent(hours, marks, lr=0.01, epochs=1000)

# ------------------------------------------------------------------------------
# 4. LOGISTIC REGRESSION, SIGMOID & CUSTOM THRESHOLDS (Lab 9 Task 4)
# ------------------------------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

X_bc, y_bc = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X_bc, y_bc, test_size=0.25, random_state=42)

sc_bc = StandardScaler()
X_tr = sc_bc.fit_transform(X_tr)
X_te = sc_bc.transform(X_te)

log_reg = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
probs_class1 = log_reg.predict_proba(X_te)[:, 1]  # Probability of class 1

# Verify: sigmoid(decision_function(X)) == predict_proba(X)[:, 1]
z_scores = log_reg.decision_function(X_te)
assert np.allclose(sigmoid(z_scores), probs_class1)

# Applying custom decision thresholds (default is 0.5)
for thresh in [0.3, 0.5, 0.7]:
    custom_preds = (probs_class1 >= thresh).astype(int)
    acc = accuracy_score(y_te, custom_preds)
    pos_count = np.sum(custom_preds == 1)

# ==============================================================================
# PART II: LAB 10 — CLASSIFICATION, EVALUATION METRICS, K-MEANS & PCA
# ==============================================================================

# ------------------------------------------------------------------------------
# 5. KNN, DECISION TREE & RANDOM FOREST COMPARISON
# ------------------------------------------------------------------------------
wine = load_wine()
X_tr, X_te, y_tr, y_te = train_test_split(wine.data, wine.target, test_size=0.3, random_state=42, stratify=wine.target)

# KNN requires scaling (distance-based); Trees/Forests do NOT require scaling
models = {
    "KNN (k=5)":     make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}
for name, clf in models.items():
    clf.fit(X_tr, y_tr)
    acc = clf.score(X_te, y_te)

# Inspecting Decision Tree rules & feature importances
dt = models["Decision Tree"]
rules_text = export_text(dt, feature_names=wine.feature_names)
importances = dict(zip(wine.feature_names, dt.feature_importances_.round(3)))

# Finding best k for KNN
sc_w = StandardScaler()
X_tr_w, X_te_w = sc_w.fit_transform(X_tr), sc_w.transform(X_te)
k_accs = {k: KNeighborsClassifier(n_neighbors=k).fit(X_tr_w, y_tr).score(X_te_w, y_te) for k in range(1, 21)}
best_k = max(k_accs, key=k_accs.get)

# ------------------------------------------------------------------------------
# 6. CONFUSION MATRIX & METRICS FROM SCRATCH VS SKLEARN (Lab 10 Task 2)
# ------------------------------------------------------------------------------
def manual_metrics(y_true, y_pred):
    TP = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    TN = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    FP = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    FN = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    acc  = (TP + TN) / (TP + TN + FP + FN)
    prec = TP / (TP + FP) if (TP + FP) else 0.0   # Avoid False Positives (e.g. spam)
    rec  = TP / (TP + FN) if (TP + FN) else 0.0   # Avoid False Negatives (e.g. cancer)
    f1   = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN, "acc": acc, "prec": prec, "rec": rec, "f1": f1}

# Sklearn equivalents:
# cm = confusion_matrix(y_true, y_pred)  # [[TN, FP], [FN, TP]]
# report = classification_report(y_true, y_pred, target_names=...)

# ------------------------------------------------------------------------------
# 7. UNSUPERVISED: K-MEANS (ELBOW METHOD) & PCA
# ------------------------------------------------------------------------------
# K-Means Clustering + Elbow Method
X_blobs, _ = make_blobs(n_samples=200, centers=4, cluster_std=1.0, random_state=3)
inertias = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_blobs).inertia_ for k in range(1, 11)]

km = KMeans(n_clusters=4, n_init=10, random_state=42)
cluster_labels = km.fit_predict(X_blobs)
centroids = km.cluster_centers_
counts_per_cluster = np.bincount(cluster_labels)

# PCA (EXAM TRAP: Always scale features BEFORE applying PCA!)
digits = load_digits()
X_dig_sc = StandardScaler().fit_transform(digits.data)

pca_2d = PCA(n_components=2).fit_transform(X_dig_sc)  # Reduce 64 features -> 2D
pca_95 = PCA(n_components=0.95).fit(X_dig_sc)         # Keep minimum components for 95% variance
n_comp_95 = pca_95.n_components_
var_ratios = pca_95.explained_variance_ratio_
cum_var = np.cumsum(var_ratios)

# ==============================================================================
# PART III: LAB 11 — PERCEPTRON, ACTIVATIONS & MLP FORWARD PASS (IN-DEPTH)
# ==============================================================================

# ------------------------------------------------------------------------------
# 8. SINGLE PERCEPTRON, LEARNING RULE & XOR SOLUTION (Lab 11 Task 3)
# ------------------------------------------------------------------------------
def step(z):
    return 1 if z >= 0 else 0

def train_perceptron(X, y, lr=0.1, epochs=20):
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(epochs):
        for xi, target in zip(X, y):
            pred = step(np.dot(w, xi) + b)
            error = target - pred
            w += lr * error * xi
            b += lr * error
    return w, b

X_logic = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_and   = np.array([0, 0, 0, 1])
y_or    = np.array([0, 1, 1, 1])
y_nand  = np.array([1, 1, 1, 0])
y_xor   = np.array([0, 1, 1, 0])  # NOT linearly separable -> single perceptron FAILS!

# Handcrafted 2-2-1 Network for XOR: XOR(x1, x2) = AND(OR(x1, x2), NAND(x1, x2))
def xor_two_layer_handcrafted(x1, x2):
    h1 = step(1*x1 + 1*x2 - 0.5)    # Hidden neuron 1 = OR gate
    h2 = step(-1*x1 - 1*x2 + 1.5)   # Hidden neuron 2 = NAND gate
    out = step(1*h1 + 1*h2 - 1.5)   # Output neuron   = AND(h1, h2)
    return h1, h2, out

# ------------------------------------------------------------------------------
# 9. ACTIVATION FUNCTIONS, DERIVATIVES & NUMERICALLY STABLE SOFTMAX (Task 1)
# ------------------------------------------------------------------------------
def sigmoid_act(z): return 1 / (1 + np.exp(-z))
def tanh_act(z):    return np.tanh(z)
def relu_act(z):    return np.maximum(0, z)

# Derivatives (used in backpropagation)
def sigmoid_deriv(z):
    s = sigmoid_act(z)
    return s * (1 - s)

def tanh_deriv(z):
    return 1 - np.tanh(z) ** 2

def relu_deriv(z):
    return np.where(z > 0, 1, 0)

# Numerically stable Softmax (subtracting max prevents exp overflow; works for 1D & 2D batches)
def softmax(z):
    z_shifted = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

def single_neuron(x, w, b, activation="relu"):
    z = np.dot(w, x) + b
    acts = {"sigmoid": sigmoid_act, "tanh": tanh_act, "relu": relu_act}
    return z, acts[activation](z)

# Proof why non-linearity is required: without activation, W1 @ W2 collapses to 1 linear matrix
X_demo = np.random.randn(3, 2)
W1_d, W2_d = np.random.randn(2, 4), np.random.randn(4, 1)
assert np.allclose(X_demo @ W1_d @ W2_d, X_demo @ (W1_d @ W2_d))

# ------------------------------------------------------------------------------
# 10. MLP ARCHITECTURE, PARAMETER COUNT & FORWARD PROPAGATION FROM SCRATCH (Task 2)
# ------------------------------------------------------------------------------
# Formula between layer of size n and next layer of size m:
#   W shape = (n, m),  b shape = (m,),  trainable params = (n * m) + m

def init_params(layer_sizes, seed=7):
    rng = np.random.default_rng(seed)
    params = {"W": [], "b": []}
    for i in range(len(layer_sizes) - 1):
        n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
        W = rng.standard_normal((n_in, n_out)) * 0.5
        b = np.zeros(n_out)
        params["W"].append(W)
        params["b"].append(b)
    return params

def count_parameters(weights_list, biases_list):
    return sum(W.size + b.size for W, b in zip(weights_list, biases_list))

def forward_propagation(X, params, hidden_act="relu"):
    """
    Traces batch X of shape (batch_size, n_input) through all hidden layers
    and applies softmax at the output layer. Stores Z and A in cache.
    """
    cache = {"A0": X}
    A = X
    L = len(params["W"])
    act_fn = relu_act if hidden_act == "relu" else sigmoid_act

    for l in range(L):
        W, b = params["W"][l], params["b"][l]
        Z = A @ W + b                          # Shape: (batch_size, layer_sizes[l+1])
        if l < L - 1:                          # Hidden layers
            A = act_fn(Z)
        else:                                  # Output layer (multi-class probabilities)
            A = softmax(Z)
        cache[f"Z{l+1}"] = Z
        cache[f"A{l+1}"] = A

    return A, cache

# Example Run: 3 -> 4 -> 3 -> 2 MLP on 6 samples
layer_sizes = [3, 4, 3, 2]
params = init_params(layer_sizes, seed=7)
total_params = count_parameters(params["W"], params["b"])  # (3*4+4) + (4*3+3) + (3*2+2) = 16+15+8 = 39

X_batch = np.random.default_rng(7).random((6, 3))
probs, cache = forward_propagation(X_batch, params, hidden_act="relu")
pred_classes = np.argmax(probs, axis=1)
assert np.allclose(probs.sum(axis=1), 1.0)     # Every row of softmax sums to 1.0

# Count dead/zero hidden neurons (ReLU outputs many 0s; Sigmoid outputs almost none)
zero_hidden_relu = sum(np.sum(cache[f"A{l}"] == 0) for l in range(1, len(layer_sizes) - 1))

# ------------------------------------------------------------------------------
# 11. SKLEARN MLPClassifier & MANUAL predict_proba() VERIFICATION (Lab 11 Task 4)
# ------------------------------------------------------------------------------
X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(digits.data, digits.target, test_size=0.2, random_state=42)
sc_d = StandardScaler()
X_tr_d = sc_d.fit_transform(X_tr_d)
X_te_d = sc_d.transform(X_te_d)

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),  # 2 hidden layers: 64 -> 128 -> 64 -> 10
    activation="relu",             # "relu", "tanh", "logistic", "identity"
    solver="adam",                 # "adam" (default), "sgd", "lbfgs" (great for tiny datasets like XOR)
    learning_rate_init=0.001,
    alpha=0.0001,                  # L2 regularization
    max_iter=500,
    random_state=42
)
mlp.fit(X_tr_d, y_tr_d)

mlp_acc = mlp.score(X_te_d, y_te_d)
mlp_total_params = count_parameters(mlp.coefs_, mlp.intercepts_)
# Layer shapes: [(64, 128), (128, 64), (64, 10)] | Out activation: mlp.out_activation_ ('softmax')

# Reproduce mlp.predict_proba() from scratch using learned coefs_ and intercepts_
def manual_mlp_predict_proba(X_input, coefs, intercepts):
    A = X_input
    for i in range(len(coefs) - 1):
        A = relu_act(A @ coefs[i] + intercepts[i])      # Hidden layers with ReLU
    logits = A @ coefs[-1] + intercepts[-1]             # Output layer linear scores
    return softmax(logits)                              # Multi-class Softmax output

manual_probs  = manual_mlp_predict_proba(X_te_d[:5], mlp.coefs_, mlp.intercepts_)
sklearn_probs = mlp.predict_proba(X_te_d[:5])
assert np.allclose(manual_probs, sklearn_probs)         # Exact match!
