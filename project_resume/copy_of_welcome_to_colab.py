import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')  # Suppress matplotlib font warnings
# use scikit-learn's text vectorizer
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
data= pd.read_csv(r"E:\project_resume\Resume Screening.csv")
from sklearn.model_selection import train_test_split
df = pd.DataFrame(data)
df.head()
# Select only numeric columns for correlation calculation
numeric_df = df.select_dtypes(include=np.number)
corr_matrix = numeric_df.corr()

print(corr_matrix)


plt.figure(figsize=(6,4))
sns.countplot(x='Category', data=df)

plt.title("Target Distribution")
plt.xlabel("Category")
plt.ylabel("Count")
plt.savefig('countplot.png')
plt.close()

df.isnull()
df.dropna()
df.describe()

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

y = df['Category']
x = df.drop('Category', axis=1)

categorical_cols = x.select_dtypes(include='object').columns

x = pd.get_dummies(x, columns=categorical_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(y_pred)

plt.figure(figsize=(8,6))
df['Category'].value_counts().plot(kind='bar')
plt.xlabel("Category")
plt.ylabel("Count")
plt.title("Resume Distribution by Category")
plt.savefig('histogram.png')
plt.close()

feature_importances = model.feature_importances_
feature_names = x.columns

# Create a simplified plot without feature names to avoid special character issues
importance_df = pd.Series(feature_importances[:20])  # Limit to first 20 features

importance_df = importance_df.sort_values(ascending=True)
plt.figure(figsize=(8,6))
plt.barh(range(len(importance_df)), importance_df.values)
plt.xlabel("Importance")
plt.ylabel("Feature Index")
plt.title("Top Feature Importances")
plt.savefig('feature_importances.png')
plt.close()

# Create value counts for categorical data
plt.figure(figsize=(10,6))
df['Category'].value_counts().plot(kind='barh')
plt.xlabel("Count")
plt.ylabel("Category")
plt.title("Category Distribution")
plt.savefig('scatter_plot.png')
plt.close()
# Only plot heatmap if there are numeric columns
if not corr_matrix.empty:
    plt.figure(figsize=(8,6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
    plt.savefig('heatmap.png')
    plt.close()
else:
    print("No numeric columns for correlation heatmap")

df=pd.get_dummies(df,drop_first=True)
# Use the already processed x and y instead of trying to reprocess df
# X=df.drop("Category", axis=1)
# Y=df["Category"]

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print("Training:", train_score)
print("Testing:", test_score)

from sklearn.svm import SVC
from sklearn.svm import SVR

model = SVC(kernel='linear')   # linear boundary
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_pred)

from sklearn.metrics import confusion_matrix

from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression()
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)

cm_log = confusion_matrix(y_test, y_pred_log)

plt.figure(figsize=(5,4))
sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig('confusion_matrix_logistic.png')
plt.close()

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

cm_rf = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(5,4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig('confusion_matrix_rf.png')
plt.close()

svm_model = SVC()
svm_model.fit(X_train, y_train)

y_pred_svm = svm_model.predict(X_test)

cm_svm = confusion_matrix(y_test, y_pred_svm)

plt.figure(figsize=(5,4))
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Reds')
plt.title("Confusion Matrix - SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig('confusion_matrix_svm.png')
plt.close()

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# SVM (probability=True required)
svm_model = SVC(probability=True)
svm_model.fit(X_train, y_train)

# Only plot ROC curves for binary classification
if len(np.unique(y_test)) == 2:
    plt.figure(figsize=(7,6))

    # Logistic
    y_prob_log = log_model.predict_proba(X_test)[:,1]
    fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_log)
    plt.plot(fpr_log, tpr_log, label="Logistic Regression")

    # Random Forest
    y_prob_rf = rf_model.predict_proba(X_test)[:,1]
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
    plt.plot(fpr_rf, tpr_rf, label="Random Forest")

    # SVM
    y_prob_svm = svm_model.predict_proba(X_test)[:,1]
    fpr_svm, tpr_svm, _ = roc_curve(y_test, y_prob_svm)
    plt.plot(fpr_svm, tpr_svm, label="SVM")

    plt.plot([0,1], [0,1], linestyle='--')  # diagonal line
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig('roc_curve.png')
    plt.close()
    print("ROC curves saved")
else:
    print("Multiclass problem: Skipping binary ROC curves")
    y_prob_log = None
    y_prob_rf = None
    y_prob_svm = None

if y_prob_log is not None:
    plt.figure(figsize=(7,6))
    # Logistic
    precision_log, recall_log, _ = precision_recall_curve(y_test, y_prob_log)
    plt.plot(recall_log, precision_log, label="Logistic Regression")

    # Random Forest
    precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_prob_rf)
    plt.plot(recall_rf, precision_rf, label="Random Forest")

    # SVM
    precision_svm, recall_svm, _ = precision_recall_curve(y_test, y_prob_svm)
    plt.plot(recall_svm, precision_svm, label="SVM")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.savefig('precision_recall_curve.png')
    plt.close()
    print("Precision-Recall curves saved")

from sklearn.metrics import accuracy_score

print("Logistic Accuracy:", accuracy_score(y_test, y_pred_log))
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))

import joblib
import numpy as np

from sklearn.metrics import roc_auc_score

# For multiclass problems, use one-vs-rest AUC scoring
try:
    if len(np.unique(y_test)) > 2:
        auc_log = roc_auc_score(y_test, log_model.predict_proba(X_test), multi_class='ovr')
        auc_rf = roc_auc_score(y_test, rf_model.predict_proba(X_test), multi_class='ovr')
        auc_svm = roc_auc_score(y_test, svm_model.predict_proba(X_test), multi_class='ovr')
    else:
        auc_log = roc_auc_score(y_test, log_model.predict_proba(X_test)[:,1])
        auc_rf = roc_auc_score(y_test, rf_model.predict_proba(X_test)[:,1])
        auc_svm = roc_auc_score(y_test, svm_model.predict_proba(X_test)[:,1])
    
    print("Logistic AUC:", auc_log)
    print("Random Forest AUC:", auc_rf)
    print("SVM AUC:", auc_svm)
except Exception as e:
    print("Could not calculate AUC:", str(e))
    auc_log, auc_rf, auc_svm = 0, 0, 0

# Store models and scores in dictionary
models = {
    "Logistic Regression": (log_model, auc_log),
    "Random Forest": (rf_model, auc_rf),
    "SVM": (svm_model, auc_svm)
}

# Find best model
best_model_name = max(models, key=lambda x: models[x][1])
best_model = models[best_model_name][0]

print("Best Model is:", best_model_name)

import pickle
with open("resume_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("Model saved successfully!")
with open("resume_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

# define and fit vectorizer and label encoder so they exist for saving
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer()
if 'Resume' in df.columns:
    vectorizer.fit(df['Resume'].astype(str))

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
le.fit(y)

# Save vectorizer
with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

# Save label encoder
with open("label_encoder.pkl", "wb") as file:
    pickle.dump(le, file)

print("Model, vectorizer and label encoder saved successfully!")

print("Model loaded successfully!")
prediction = loaded_model.predict(X_test)
print(prediction)

import os
print(os.getcwd())

