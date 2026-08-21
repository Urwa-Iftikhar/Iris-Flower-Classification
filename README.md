# Iris Flower Classification

## Project Overview

This project uses Machine Learning to classify iris flowers into their respective species based on four flower measurements:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

The project uses the Iris dataset and a Logistic Regression classification model to predict the species of iris flowers.

## Dataset

The dataset used in this project is the **Iris Species dataset** from Kaggle.

**Kaggle Dataset:**
https://www.kaggle.com/datasets/uciml/iris

The dataset contains 150 iris flower samples belonging to three species:

* Iris-setosa
* Iris-versicolor
* Iris-virginica

### Features

* `SepalLengthCm`
* `SepalWidthCm`
* `PetalLengthCm`
* `PetalWidthCm`

The `Id` column is removed during preprocessing because it is not a useful feature for classification.

## Technologies Used

* Python
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

## Machine Learning Model

The project uses **Logistic Regression** for classification.

Before training the model, the feature values are standardized using `StandardScaler`.

The dataset is divided into:

* 80% Training Data
* 20% Testing Data

## Project Structure

```text
Iris-Flower-Classification/
│
├── data/
│   ├── Iris.csv
│   └── database.sqlite
│
├── src/
│   └── main.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Clone or download the project and open the project folder in the terminal.

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

## How to Run

Make sure that `Iris.csv` is present inside the `data` folder.

Run the following command from the project root directory:

```bash
python src/main.py
```

## Project Workflow

The project follows these steps:

1. Load the Iris dataset.
2. Inspect the dataset.
3. Check missing values and duplicate records.
4. Remove the unnecessary `Id` column.
5. Separate features and target variable.
6. Split the dataset into training and testing sets.
7. Standardize the feature values.
8. Train the Logistic Regression model.
9. Make predictions on the test data.
10. Evaluate the model using accuracy and classification metrics.
11. Display a confusion matrix.
12. Visualize iris species based on petal measurements.
13. Perform a sample prediction.

## Evaluation

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

The exact accuracy and evaluation results are generated when the project is executed.

## Sample Prediction

The project also performs a sample prediction using the following flower measurements:

```text
Sepal Length = 5.1 cm
Sepal Width  = 3.5 cm
Petal Length = 1.4 cm
Petal Width  = 0.2 cm
```

The trained model predicts the corresponding iris species.

## Dataset Source

Kaggle - Iris Species:

https://www.kaggle.com/datasets/uciml/iris

## Author
Urwa Iftikhar
