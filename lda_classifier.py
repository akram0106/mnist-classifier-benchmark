from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score

def run_lda(X_train, y_train, X_test, y_test):
    clf = LinearDiscriminantAnalysis()     # maximises S_b / S_w (§5.3)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Fisher LDA Accuracy:        {acc*100:.2f}%")
    return acc, y_pred, clf