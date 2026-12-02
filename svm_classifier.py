from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def run_svm(X_train, y_train, X_test, y_test):
    clf = SVC(kernel='rbf', C=20, gamma='scale')   # RBF kernel from §4.4
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"SVM (RBF kernel) Accuracy:  {acc*100:.2f}%")
    return acc, y_pred, clf