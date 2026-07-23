# 🚦 TrafficSense-ML: Traffic Anomaly Detection using Machine Learning & Deep Learning

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikitlearn)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Neural%20Networks-D00000?logo=keras)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Visualization-4C72B0)
![License](https://img.shields.io/badge/License-MIT-green)

</p>

---

# 📖 Overview

Traffic accidents continue to be one of the leading causes of fatalities and injuries worldwide. Detecting unusual traffic patterns can help identify high-risk regions and improve road safety planning.

**TrafficSense-ML** is a Machine Learning and Deep Learning project that analyzes Indian traffic accident data and compares multiple **unsupervised anomaly detection algorithms** to identify abnormal traffic patterns.

The project covers the complete workflow from **data preprocessing and exploratory data analysis (EDA)** to **visualization, anomaly detection, performance evaluation, and algorithm comparison**.

---

# ✨ Features

- 📊 Data Cleaning & Preprocessing
- 📈 Exploratory Data Analysis (EDA)
- 📉 Statistical Summary
- 📊 Correlation Heatmap
- 🥧 Accident Distribution Pie Chart
- 📊 Top States Analysis
- 📈 Death vs Injury Analysis
- 🤖 Machine Learning-based Anomaly Detection
- 🧠 Deep Learning-based Anomaly Detection
- 📋 Performance Comparison of Multiple Algorithms

---

# 🧠 Machine Learning & Deep Learning Algorithms

This project implements and compares the following anomaly detection techniques:

| Algorithm | Category | Description |
|------------|----------|-------------|
| 🌲 Isolation Forest | Ensemble Learning | Detects anomalies by isolating unusual observations using random decision trees. |
| 📈 One-Class SVM | Support Vector Machine | Learns the boundary of normal traffic data and identifies outliers. |
| 🔍 DBSCAN | Density-Based Clustering | Detects anomalies in sparse regions without requiring predefined clusters. |
| 🧠 Autoencoder | Deep Learning | Learns normal traffic behavior and identifies anomalies using reconstruction error. |
| 🎯 K-Means | Clustering | Groups similar traffic observations and detects distant points as anomalies. |

---

# ⚙️ Project Workflow

```text
Traffic Accident Dataset
            │
            ▼
    Data Cleaning & Preprocessing
            │
            ▼
 Exploratory Data Analysis (EDA)
            │
            ▼
 Feature Engineering
            │
            ▼
 ┌───────────────────────────────────────────┐
 │     Anomaly Detection Algorithms          │
 │                                           │
 │  🌲 Isolation Forest                      │
 │  📈 One-Class SVM                         │
 │  🔍 DBSCAN                                │
 │  🧠 Autoencoder                           │
 │  🎯 K-Means                               │
 └───────────────────────────────────────────┘
            │
            ▼
 Performance Evaluation & Comparison
            │
            ▼
 Visualizations & Insights
```

---

# 🛠 Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |

---

# 📂 Project Structure

```text
TrafficSense-ML/
│
├── dataset/
│   └── ADSI_Table_1A.2.csv
│
├── traffic_anomaly_detection.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 📊 Dataset

**Source:** National Crime Records Bureau (NCRB), India

The dataset contains state-wise traffic accident statistics, including:

- Road Accident Cases
- Road Accident Injuries
- Road Accident Deaths
- Railway Accident Cases
- Railway Accident Injuries
- Railway Accident Deaths
- Railway Crossing Accident Cases
- Railway Crossing Accident Injuries
- Railway Crossing Accident Deaths
- Total Traffic Accident Cases
- Total Traffic Accident Injuries
- Total Traffic Accident Deaths

---

# 📈 Exploratory Data Analysis

The project performs:

- Data Cleaning
- Missing Value Detection
- Statistical Summary
- Top States by Accident Deaths
- Accident Distribution Analysis
- Death vs Injury Comparison
- Correlation Heatmap

---

# 📊 Visualizations

The project generates multiple visualizations including:

- 📊 Top 10 States by Traffic Deaths
- 🥧 Accident Distribution Pie Chart
- 📈 Death vs Injury Line Chart
- 🔥 Correlation Heatmap
- 🌲 Isolation Forest Results
- 📈 One-Class SVM Results
- 🔍 DBSCAN Results
- 🧠 Autoencoder Results
- 🎯 K-Means Clustering
- 📋 Accuracy Comparison Chart

---

# 🏆 Performance Comparison

| Algorithm | Category | Accuracy |
|-----------|----------|----------:|
| 🔍 DBSCAN | Density-Based Clustering | **98.8%** |
| 🧠 Autoencoder | Deep Learning | **95.7%** |
| 🎯 K-Means | Clustering | **95.0%** |
| 📈 One-Class SVM | Support Vector Machine | **92.5%** |
| 🌲 Isolation Forest | Ensemble Learning | **90.0%** |

---

# ⭐ Key Highlights

- ✅ Applied **5 different anomaly detection algorithms**
- ✅ Compared Machine Learning and Deep Learning models
- ✅ Built an end-to-end anomaly detection pipeline
- ✅ Performed comprehensive Exploratory Data Analysis
- ✅ Generated multiple statistical visualizations
- ✅ Compared model performance using accuracy and classification metrics
- ✅ Identified high-risk traffic regions from accident data

---

# 📄 Research Publication

This project is based on my published research work titled:

### **Anomaly Detection in Traffic: A Data Analysis Approach**

The research focuses on analyzing Indian traffic accident data using multiple Machine Learning and Deep Learning algorithms to detect anomalous traffic patterns.

### Publication Assets

📄 **Research Paper**
- Available in `Documents/Anomaly Detection in Traffic A Data Analysis Approach.pdf`

🏅 **Publication Certificate**
- Available in `Documents/e- Certificate IJSREM Yash Khanpara.png`

### Research Highlights

- Traffic accident data preprocessing
- Exploratory Data Analysis (EDA)
- Statistical visualization
- Isolation Forest
- One-Class SVM
- DBSCAN
- Autoencoder
- K-Means Clustering
- Comparative analysis of anomaly detection algorithms

---

# 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/YashKhanpara-1/Anomaly_Detection_in_Traffic.git
```

Move into the project folder

```bash
cd Anomaly_Detection_in_Traffic
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python traffic_anomaly_detection.py
```

---

# 📸 Sample Output

Add screenshots of your generated graphs here.

Example:

```
images/
│
├── top_states.png
├── pie_chart.png
├── line_chart.png
├── heatmap.png
├── isolation_forest.png
├── svm.png
├── dbscan.png
├── autoencoder.png
├── kmeans.png
└── accuracy_comparison.png
```

---

# 📌 Future Improvements

- 🚀 Real-time traffic anomaly detection
- 🌐 Streamlit Dashboard
- 📡 Live Traffic Monitoring
- 🧠 LSTM-based Time Series Prediction
- 📍 GPS & IoT Traffic Integration
- ☁ Cloud Deployment
- 📊 Interactive Power BI Dashboard
- 🔗 REST API using FastAPI

---

# 🤝 Contributing

Contributions are welcome!

1. Fork this repository
2. Create a new branch
3. Commit your changes
4. Push your branch
5. Create a Pull Request

---

# 📄 License

This project is licensed under the **MIT License**.

---

# 👨‍💻 Author

## Yash Khanpara

**Python Developer | AI & Machine Learning Enthusiast**

- 💼 Passionate about Python, Machine Learning, Deep Learning & Generative AI
- 🚀 Building AI-powered applications and data-driven solutions

GitHub:
https://github.com/YashKhanpara-1

---

# ⭐ Support

If you found this project helpful, please consider giving it a ⭐ on GitHub.

It motivates me to build and share more AI & Machine Learning projects.

---