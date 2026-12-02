import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

def plot_comparison(results: dict):
    names = list(results.keys())
    accs  = [results[n]['acc']*100 for n in names]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(names, accs, color=['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2'])
    plt.ylim(50, 100)
    plt.ylabel('Accuracy (%)')
    plt.title('Pattern Recognition — Digit Classification Comparison')
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=150)
    plt.show()

def plot_confusion(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix — {title}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(f'confusion_{title.replace(" ","_")}.png', dpi=150)
    plt.show()

def plot_pca_eigendigits(pca, n=10):
    fig, axes = plt.subplots(1, n, figsize=(15, 2))
    for i, ax in enumerate(axes):
        ax.imshow(pca.components_[i].reshape(28, 28), cmap='gray')
        ax.set_title(f'PC {i+1}')
        ax.axis('off')
    plt.suptitle('Top PCA Components (Eigendigits)')
    plt.tight_layout()
    plt.savefig('eigendigits.png', dpi=150)
    plt.show()