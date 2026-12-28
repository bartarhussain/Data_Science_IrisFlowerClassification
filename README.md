1. Project Overview
The Iris Flower Classification project is a machine learning project that predicts the species of an Iris flower based on its physical measurements. The model uses the flower's sepal length, sepal width, petal length, and petal width to classify it into one of three species.
The project uses Python and the Scikit-learn library to train and evaluate a Random Forest Classifier.
2. Project Objectives
•	Understand and analyze the Iris dataset.
•	Clean and prepare the dataset for machine learning.
•	Train a classification model using Random Forest.
•	Predict Iris flower species using input measurements.
•	Evaluate the model's performance using accuracy and a classification report.
•	Visualize the results using graphs and a confusion matrix.
3. Technologies and Libraries Used
Technology	Purpose
Python	Programming language
Pandas	Data loading and manipulation
NumPy	Numerical operations
Matplotlib	Data visualization
Seaborn	Statistical visualization
Scikit-learn	Machine learning and model evaluation
4. Dataset Description
The Iris dataset contains measurements of Iris flowers. It includes four input features and one target column.
Input Features:
•	Sepal Length (cm)
•	Sepal Width (cm)
•	Petal Length (cm)
•	Petal Width (cm)
Target Classes:
•	Setosa
•	Versicolor
•	Virginica
The dataset is stored in a CSV file named Iris.csv.
5. Project Folder Structure
IrisFlowerClassification/
│
├── Iris.csv
│
└── iris_classification.py
6. Project Implementation
Step 1: Import Libraries
Imported the required Python libraries for data processing, visualization, and machine learning.
Step 2: Load Dataset
Used Pandas to read the Iris CSV file and load the dataset into a DataFrame.
Step 3: Data Preprocessing
•	Checked the dataset.
•	Removed the unnecessary `

