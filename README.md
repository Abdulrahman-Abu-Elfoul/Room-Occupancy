# Room Occupancy Estimation

## Overview

This project estimates whether a room contains 0, 1, 2, or 3 people using environmental and motion sensor readings. The dataset contains 10,129 observations with temperature, light, sound, CO₂, CO₂ slope, and passive infrared motion measurements. Approximately 81% of observations correspond to an empty room.

## Approach

- Explored feature distributions, correlations, and class imbalance.
- Removed date and time from the model inputs and created a random 80/20 train/test split.
- Fitted a power transformation on the training data and applied it to the held-out test data.
- Used seven-fold grid search to tune Random Forest, SVM, Gradient Boosting, and XGBoost.
- Compared accuracy and macro-averaged metrics on the 2,026 held-out observations. Macro metrics give equal weight to all four occupancy classes.

## Test Results

| Model | Accuracy | Macro precision | Macro recall | Macro F₁ |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 99.61% | 98.73% | 98.84% | 98.78% |
| SVM | 99.26% | 97.72% | 97.94% | 97.83% |
| **Gradient Boosting** | **99.70%** | **99.38%** | **98.98%** | **99.18%** |
| **XGBoost** | **99.70%** | **99.38%** | **98.98%** | **99.18%** |

Gradient Boosting and XGBoost tied on this random holdout. A chronological split would show how well the models generalize to later recording periods.

## Running the Notebook

Place `Occupancy_Estimation.csv` alongside the notebook, or update the path in `pd.read_csv`. Install the dependencies, open the notebook in Jupyter or Colab, and run the cells in order.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
