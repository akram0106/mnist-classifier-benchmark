from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

def run_bayes(X_train, y_train, X_test, y_test):
    clf = GaussianNB()                          # fits μ_i, σ²_i per class via ML
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Bayes (Gaussian) Accuracy: {acc*100:.2f}%")
    return acc, y_pred, clf