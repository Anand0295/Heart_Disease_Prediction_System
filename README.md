# Heart Disease Prediction System

## About Dataset

The **Heart Disease UCI Dataset** (`heart.csv`) contains demographic, clinical, and cardiac stress-test information for 920 patients collected across four medical centers: Cleveland, Hungary, Switzerland, and VA Long Beach. It is one of the most widely used datasets for learning and applying healthcare analytics, exploratory data analysis (EDA), data preprocessing, and supervised machine learning classification techniques.

The dataset provides essential patient attributes, including age, biological sex, chest pain type, resting blood pressure, serum cholesterol, fasting blood sugar, resting ECG results, maximum heart rate achieved, exercise-induced angina, ST depression, ST slope, major vessels colored by fluoroscopy, and thallium stress test findings. These variables allow analysts and data scientists to explore cardiovascular risk factors, handle missing clinical values, encode categorical features, and build reliable prediction models.

This project combines a three-model **Scikit-Learn and XGBoost** classification pipeline (**Logistic Regression**, **Random Forest**, and **XGBoost**) with **PostgreSQL** prediction logging, **ClinicalTrials.gov** semantic trial matching (**Sentence-Transformers** and **ChromaDB**), and an interactive **Streamlit** application designed to be readable by both clinicians and patients.

## Dataset Features

- **id:** Unique identifier assigned to each patient record.
- **age:** Patient age in years.
- **sex:** Biological sex (Male/Female).
- **dataset:** Hospital study cohort (Cleveland, Hungary, Switzerland, VA Long Beach).
- **cp:** Chest pain type (typical angina, atypical angina, non-anginal, asymptomatic).
- **trestbps:** Resting blood pressure on admission (mm Hg).
- **chol:** Serum cholesterol level (mg/dL).
- **fbs:** Fasting blood sugar > 120 mg/dL (True/False).
- **restecg:** Resting electrocardiographic results (normal, st-t abnormality, lv hypertrophy).
- **thalch:** Maximum heart rate achieved during exercise (bpm).
- **exang:** Exercise-induced angina (True/False).
- **oldpeak:** ST depression induced by exercise relative to rest (mm).
- **slope:** Slope of the peak exercise ST segment (upsloping, flat, downsloping).
- **ca:** Number of major vessels (0–3) colored by fluoroscopy.
- **thal:** Thallium stress test result (normal, fixed defect, reversable defect).
- **num:** Angiographic heart disease diagnosis (0 = no heart disease, 1–4 = presence of heart disease; binarized to `target` for classification).

## Potential Applications

This dataset can be used for a variety of Data Science and Machine Learning projects, including:

- Exploratory Data Analysis (EDA)
- Heart Disease Risk Prediction
- Healthcare Analytics
- Clinical Data Preprocessing
- Supervised Machine Learning
- Logistic Regression, Random Forest, and XGBoost Classification
- Model Evaluation (Precision, Recall, F1 Score, Confusion Matrix)
- Data Visualization
- Clinical Trial Matching with Semantic Search
- Streamlit Web Application Development

## Learning Objectives

By working with this dataset, practitioners can learn how to:

- Explore and understand structured clinical datasets.
- Perform data cleaning, duplicate removal, and missing-value imputation.
- Analyze numerical and categorical clinical variables.
- Create meaningful visualizations and correlation heatmaps.
- Build preprocessing and modeling pipelines using `ColumnTransformer`, `StandardScaler`, and `OneHotEncoder`.
- Compare classification models using Precision, Recall, F1 Score, and Confusion Matrices.
- Serialize trained model pipelines using `pickle` and deploy them with Streamlit.
- Connect ML predictions with PostgreSQL logging and ClinicalTrials.gov semantic retrieval.

## Dataset Characteristics

- Number of Records: **920** (918 unique records after deduplication)
- Number of Features: **16**
- File Format: **CSV**
- Data Type: Structured Tabular Data
- Domain: Healthcare and Cardiovascular Analytics

This dataset is ideal for beginners who are learning Data Science as well as professionals looking to demonstrate practical skills in supervised classification, preprocessing pipelines, exploratory data analysis, and end-to-end machine learning deployment using Python.

## Live App

[Heart Disease Prediction System (Streamlit)](https://heartdiseasepredictionsystem-encjpzxaevrpijb5npajwc.streamlit.app)
