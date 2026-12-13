# Multi-Model Ensemble for Noisy Data Classification

Machine Learning course assignment (Complex Computing Problem). The project builds a complete classification pipeline on a noisy real-world dataset, compares three supervised learning models, improves the results with an ensemble, and studies the effect of overfitting.

## 📌 Overview

The Titanic Survival dataset is used because it contains the kinds of noise the assignment asks for: missing values, outliers and irrelevant features. The goal is to predict whether a passenger survived.

The notebook covers:

1. **Data preprocessing:** missing values, outliers, feature selection, scaling and encoding
2. **Model development:** Decision Tree, Naive Bayes and Support Vector Machine, evaluated with 5-fold cross-validation
3. **Ensemble learning:** Bagging with Decision Trees, and why ensembles work better or worse on noisy data
4. **Performance analysis:** accuracy, precision, recall, F1-score, confusion matrices, and the effect of pruning and regularization on overfitting

## 📂 Dataset

`titanic_train.csv` has 891 passengers and 12 columns.

| Issue | Where | How it was handled |
|---|---|---|
| Missing values | Age (177), Cabin (687), Embarked (2) | Median for numeric columns, most frequent value for Embarked |
| Outliers | Age, Fare | Rows with a z-score of 3 or more were removed from the training data (712 rows became 691) |
| Irrelevant features | PassengerId, Name, Ticket, Cabin | Removed (identifiers, or too many missing values) |

## ⚙️ Approach

- **Split:** 80% train and 20% test (179 passengers), stratified, `random_state=42`.
- **Preprocessing:** numeric features are imputed and standardized, categorical features (Sex, Embarked) are imputed and one-hot encoded.
- **No data leakage:** all preprocessing steps are inside a scikit-learn `Pipeline`, so they are fitted only on the training part of each cross-validation fold.
- **Test set:** outliers are removed from the training data only. The test data is left as it is, so it stays like real unseen data.
- **Models:**
  - Decision Tree (`max_depth=5`, `min_samples_leaf=5`)
  - Gaussian Naive Bayes
  - SVM (`C=1.0`)
  - Bagging Ensemble (100 Decision Trees with the same settings as the single tree)

## 📊 Results

### 5-fold cross-validation (training data)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | 0.809 | 0.820 | 0.638 | 0.713 |
| Naive Bayes | 0.793 | 0.720 | 0.745 | 0.731 |
| SVM | 0.815 | 0.799 | 0.684 | 0.736 |
| Bagging Ensemble | 0.808 | 0.807 | 0.645 | 0.716 |

### Test set

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | 0.771 | 0.792 | 0.551 | 0.650 |
| Naive Bayes | 0.771 | 0.706 | 0.696 | 0.701 |
| SVM | 0.816 | 0.821 | 0.667 | 0.736 |
| Bagging Ensemble | 0.788 | 0.792 | 0.609 | 0.689 |

### Overfitting, pruning and regularization (5-fold cross-validation)

| Model | Train accuracy | Validation accuracy |
|---|---|---|
| Decision Tree without pruning | 0.984 | 0.770 |
| Decision Tree with pruning | 0.851 | 0.809 |
| SVM, C = 100 (weak regularization) | 0.893 | 0.799 |
| SVM, C = 1 (strong regularization) | 0.844 | 0.815 |

## 🔍 Key Findings

- **SVM performed best** overall, with the highest test accuracy (0.816) and F1-score (0.736).
- **Bagging** was almost the same as the single tree in cross-validation, because the tree was already pruned and had little variance left. On the test set it was slightly better (accuracy 0.788 vs 0.771).
- **Naive Bayes** had the highest recall (0.696), and the Decision Tree had the lowest (0.551), so the tree missed many survivors.
- **Overfitting:** the unpruned tree reached 98.4% train accuracy but only 77.0% validation accuracy. Pruning cut this gap a lot and raised validation accuracy to 80.9%. In the SVM, a smaller `C` gave a smaller gap and better validation accuracy.
- The test set is small (179 passengers), so a difference of 0.02 in accuracy is only about 3 passengers and should not be over-interpreted.

## 🗂️ Repository Contents

| File | Description |
|---|---|
| [`ML CCP Assignment.ipynb`](ML%20CCP%20Assignment.ipynb) | Jupyter Notebook with code, outputs, visualizations and explanations |
| [`ML CCP Assignment Report.pdf`](ML%20CCP%20Assignment%20Report.pdf) | 2-page report on preprocessing, model comparison, ensemble justification and conclusion |
| [`titanic_train.csv`](titanic_train.csv) | Dataset |

## ▶️ How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/taqiyaDevHub/Multi-Model-Ensemble-for-Noisy-Data-Classification.git
   cd Multi-Model-Ensemble-for-Noisy-Data-Classification
   ```
2. Install the requirements:
   ```bash
   pip install pandas matplotlib seaborn scikit-learn scipy jupyter
   ```
3. Open `ML CCP Assignment.ipynb` in Jupyter Notebook or VS Code and run all cells from the top. Keep `titanic_train.csv` in the same folder as the notebook.

**Requirements:** Python 3 and scikit-learn 1.2 or newer (the notebook uses `BaggingClassifier(estimator=...)`).

## 👩‍💻 Author

**Syeda Taqiya Noman**  
Roll No: 24F-AI-026 (BSAI-A1)
