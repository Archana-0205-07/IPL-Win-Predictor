# 🏏 IPL Win Predictor using Machine Learning

An interactive Machine Learning web application that predicts the winning probability of IPL teams during a live match situation.

Built using:
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

---

# 📌 Project Overview

This project predicts the win probability of a batting team during the second innings of an IPL match based on live match conditions.

The prediction is made using:
- Current score
- Target score
- Overs left
- Wickets left
- Current Run Rate (CRR)
- Required Run Rate (RRR)

The model was trained using historical IPL ball-by-ball and match datasets.

---

# 🚀 Features

✅ Live IPL win prediction  
✅ Interactive Streamlit web application  
✅ Real-time probability calculation  
✅ Feature engineering using cricket match analytics  
✅ Logistic Regression Machine Learning model  
✅ Input validation system  
✅ Clean and beginner-friendly project structure  

---

# 🧠 Machine Learning Concepts Used

- Data Cleaning
- Feature Engineering
- One Hot Encoding
- Logistic Regression
- Train-Test Split
- Model Serialization using Pickle
- Probability Prediction

---

# 📂 Project Structure

```bash
IPL-WIN-PREDICTOR/
│
├── app/
├── assets/
├── data/
│   ├── deliveries.csv
│   └── matches.csv
│
├── models/
│   ├── ipl_predictor.pkl
│   └── model_columns.pkl
│
├── notebooks/
│
├── main.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md