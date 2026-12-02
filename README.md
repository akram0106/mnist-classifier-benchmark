# MNIST handwritten digit recognition

Compare Gaussian Naive Bayes, Fisher LDA, RBF SVM and a two-hidden-layer MLP. PCA reduced 784 inputs to 84 components at a 90% variance threshold for three classifiers. LDA used raw 784-dimensional input. Python, NumPy, scikit-learn, PyTorch, torchvision, Matplotlib, Seaborn, Pillow and Tkinter.

## Academic context and attribution

Individual submission. Run demo.py after training generates saved_models. The entry point also trains a raw-pixel MLP; that model supplies the final comparison, while the saved MLP uses PCA features.

## Run

From this directory, install dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Entry point: `python main.py`.

## Course evidence and limitations

5,000 training samples and 1,000 test samples. Reported accuracy was 84.2% Bayes, 81.9% LDA, 95.2% RBF SVM and 93.4% MLP.

## Local preparation

Python sources parsed; application execution pending. Course measurements have not been reproduced here.

Selected files: `bayes_classifier.py`, `data_loader.py`, `demo.py`, `evaluation.py`, `lda_classifier.py`, `main.py`, `neural_network.py`, `pca_reduction.py`, `svm_classifier.py`.

Local smoke check: Failed: ModuleNotFoundError: No module named 'torch'.

## Data availability

MNIST downloads locally when the loader runs. Dataset files are excluded from this repository.
