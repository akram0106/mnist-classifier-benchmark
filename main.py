from data_loader    import load_mnist
from pca_reduction  import apply_pca
from bayes_classifier import run_bayes
from svm_classifier   import run_svm
from lda_classifier   import run_lda
from neural_network   import run_mlp
from evaluation       import plot_comparison, plot_confusion, plot_pca_eigendigits
import joblib, os
import torch

print("=" * 50)
print("  Handwritten Digit Recognition System")
print("=" * 50)

# 1. Load data
print("\n[1] Loading MNIST...")
X_train, y_train, X_test, y_test = load_mnist(n_train=5000, n_test=1000)

# 2. PCA reduction (used by Bayes + SVM + MLP pipelines)
print("\n[2] Applying PCA...")
X_train_pca, X_test_pca, pca = apply_pca(X_train, X_test, variance_threshold=0.90)
plot_pca_eigendigits(pca)

results = {}

# 3. Bayes on PCA features
print("\n[3] Bayes Classifier (on PCA features)...")
acc, preds, bayes_clf = run_bayes(X_train_pca, y_train, X_test_pca, y_test)
results['Bayes\n(PCA+Gaussian)'] = {'acc': acc, 'preds': preds}

# 4. SVM on PCA features
print("\n[4] SVM with RBF Kernel (on PCA features)...")
acc, preds, svm_clf   = run_svm(X_train_pca, y_train, X_test_pca, y_test)
results['SVM\n(RBF Kernel)'] = {'acc': acc, 'preds': preds}

# 5. LDA on raw features
print("\n[5] Fisher LDA...")
acc, preds, lda_clf   = run_lda(X_train, y_train, X_test, y_test)
results['Fisher\nLDA'] = {'acc': acc, 'preds': preds}

# 6. MLP on PCA features
print("\n[6] MLP Neural Network (on PCA features)...")
acc, preds, mlp_model = run_mlp(X_train_pca, y_train, X_test_pca, y_test, epochs=50)

# 7. MLP on raw features (bonus comparison)
print("\n[7] MLP Neural Network (raw pixels)...")
acc, preds, _ = run_mlp(X_train, y_train, X_test, y_test, epochs=20)
results['MLP\n(Raw Pixels)'] = {'acc': acc, 'preds': preds}

# 8. Visualise
print("\n[8] Generating plots...")
plot_comparison(results)
best_name = max(results, key=lambda k: results[k]['acc'])
plot_confusion(y_test, results[best_name]['preds'], best_name.replace('\n',' '))

print("\nDone! Check comparison.png and confusion matrix images.")

os.makedirs('saved_models', exist_ok=True)

joblib.dump(pca,       'saved_models/pca.pkl')
joblib.dump(bayes_clf, 'saved_models/bayes.pkl')
joblib.dump(svm_clf,   'saved_models/svm.pkl')
joblib.dump(lda_clf,   'saved_models/lda.pkl')
torch.save(mlp_model.state_dict(), 'saved_models/mlp.pth')

print("\nAll models saved to saved_models/")