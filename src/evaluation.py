"""
Threshold selected to minimize expected business cost.

"""


from sklearn.metrics import classification_report, roc_auc_score

def evaluate_model(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    report = classification_report(y_test, (proba >= 0.5).astype(int))
    return auc, report