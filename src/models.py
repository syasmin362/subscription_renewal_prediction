"""
Baseline chosen for interpretability and as a decision benchmark
"""



from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def build_logistic(preprocess):
    return Pipeline([("prep", preprocess),("model", LogisticRegression(max_iter=1000))
])

def build_random_forest(preprocess):
    return Pipeline([("prep", preprocess),("model", RandomForestClassifier(
        n_estimators=300,min_samples_leaf=20,random_state=42,n_jobs=-1))
])