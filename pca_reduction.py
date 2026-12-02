from sklearn.decomposition import PCA
import numpy as np

def apply_pca(X_train, X_test, variance_threshold=0.90):
    pca = PCA(n_components=variance_threshold, svd_solver='full')  # auto-selects K
    X_train_pca = pca.fit_transform(X_train)   # fit on train only
    X_test_pca  = pca.transform(X_test)
    
    n_components = pca.n_components_
    variance_kept = np.sum(pca.explained_variance_ratio_)
    print(f"PCA: {X_train.shape[1]}D → {n_components}D, variance kept: {variance_kept:.3f}")
    
    return X_train_pca, X_test_pca, pca