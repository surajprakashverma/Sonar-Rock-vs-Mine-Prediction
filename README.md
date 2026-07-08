# Sonar Rock vs Mine Prediction using Machine Learning

## 📌 Project Overview

This project uses Machine Learning to classify objects as either **Rocks (R)** or **Mines (M)** based on sonar signal data. The model is trained on the Sonar Dataset, which contains 60 numerical features representing the energy of sonar signals reflected from different objects.

The goal is to build a predictive model that can accurately identify whether an object detected underwater is a rock or a mine.

---

## 🚀 Features

- Data Loading and Exploration
- Data Preprocessing
- Feature and Label Separation
- Train-Test Split
- Logistic Regression Model Training
- Model Evaluation
- Prediction on New Data
- Accuracy Calculation

---

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Scikit-Learn
- Jupyter Notebook

---

## 📂 Dataset

The Sonar Dataset consists of:

- 208 instances
- 60 numerical input features
- 1 target variable
  - `R` = Rock
  - `M` = Mine

Dataset Source:
https://archive.ics.uci.edu/ml/datasets/connectionist+bench+(sonar,+mines+vs.+rocks)

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/sonar-rock-mine-prediction.git
```

Navigate to the project folder:

```bash
cd sonar-rock-mine-prediction
```

Install required packages:

```bash
pip install numpy pandas scikit-learn jupyter
```

---

## ▶️ Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and run all cells.

---

## Project Workflow

### 1. Import Required Libraries

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
```

### 2. Load Dataset

```python
sonar_data = pd.read_csv('sonar data.csv', header=None)
```

### 3. Separate Features and Labels

```python
X = sonar_data.drop(columns=60)
Y = sonar_data[60]
```

### 4. Split Dataset

```python
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, stratify=Y, random_state=1
)
```

### 5. Train Model

```python
model = LogisticRegression()
model.fit(X_train, Y_train)
```

### 6. Evaluate Model

```python
predictions = model.predict(X_test)
accuracy = accuracy_score(Y_test, predictions)
print(accuracy)
```

---

## 📊 Model Performance

The Logistic Regression model achieves good classification accuracy on the Sonar dataset. Actual accuracy may vary depending on train-test split and model parameters.

---

## 📈 Future Enhancements

- Hyperparameter Tuning
- Cross Validation
- Feature Selection
- Model Comparison
  - Random Forest
  - SVM
  - KNN
  - XGBoost
- Deployment using Flask/Streamlit

---

## 🤝 Contributing

Contributions are welcome. Feel free to fork the repository and submit pull requests.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Suraj Prakash Verma**

- Software Engineer | Integration Developer
- Python & Machine Learning Enthusiast
- GitHub: https://github.com/your-username
