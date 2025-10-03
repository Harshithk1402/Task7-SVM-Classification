import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("breast-cancer.csv")

# Encode categorical if present
df = pd.get_dummies(df, drop_first=True)

# Features and target (assume 'diagnosis_M' is target after one-hot encoding)
y = df["diagnosis_M"]
X = df.drop("diagnosis_M", axis=1)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Linear SVM
svm_linear = SVC(kernel="linear", C=1)
svm_linear.fit(X_train, y_train)
y_pred_lin = svm_linear.predict(X_test)
acc_lin = accuracy_score(y_test, y_pred_lin)
cm_lin = confusion_matrix(y_test, y_pred_lin)

# RBF SVM
svm_rbf = SVC(kernel="rbf", C=1, gamma=0.1)
svm_rbf.fit(X_train, y_train)
y_pred_rbf = svm_rbf.predict(X_test)
acc_rbf = accuracy_score(y_test, y_pred_rbf)
cm_rbf = confusion_matrix(y_test, y_pred_rbf)

# Save results
with open("results.txt", "w") as f:
    f.write(f"Linear SVM Accuracy: {acc_lin}\n")
    f.write(f"Confusion Matrix (Linear):\n{cm_lin}\n\n")
    f.write(f"RBF SVM Accuracy: {acc_rbf}\n")
    f.write(f"Confusion Matrix (RBF):\n{cm_rbf}\n")

# Cross-validation
cv_lin = cross_val_score(svm_linear, X_scaled, y, cv=5).mean()
cv_rbf = cross_val_score(svm_rbf, X_scaled, y, cv=5).mean()
with open("results.txt", "a") as f:
    f.write(f"\nLinear SVM CV Accuracy: {cv_lin}\n")
    f.write(f"RBF SVM CV Accuracy: {cv_rbf}\n")

# Visualize Decision Boundary (using only 2 features for demo)
X_vis = X_scaled[:, :2]
y_vis = y.values
svm_rbf_vis = SVC(kernel="rbf", C=1, gamma=0.1)
svm_rbf_vis.fit(X_vis, y_vis)

x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                     np.arange(y_min, y_max, 0.1))
Z = svm_rbf_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, edgecolors="k")
plt.title("SVM with RBF Kernel (2 features)")
plt.savefig("rbf_boundary.png")
plt.close()

# Linear boundary (2 features)
svm_lin_vis = SVC(kernel="linear", C=1)
svm_lin_vis.fit(X_vis, y_vis)
Z_lin = svm_lin_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z_lin = Z_lin.reshape(xx.shape)

plt.contourf(xx, yy, Z_lin, alpha=0.3)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, edgecolors="k")
plt.title("SVM with Linear Kernel (2 features)")
plt.savefig("linear_boundary.png")
plt.close()
