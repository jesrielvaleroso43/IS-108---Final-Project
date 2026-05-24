# 🎓 Student Performance Prediction System
**IS 108 – Intelligence System Final Project | AY 2025-2026**

---

## 📦 Setup & Installation

### Requirements
- Python 3.9 or higher
- pip

### Step 1 – Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 – Run the Application
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

---

## 🚀 How to Use the App

1. **Load Dataset** — Click "Load Sample Dataset" in the sidebar, or upload your own CSV/Excel file
2. **Configure Settings** — Select the target column and model parameters in the sidebar
3. **Preprocessing Tab** — Review the preprocessing pipeline and correlation heatmap
4. **Train Models** — Click "🚀 Train All Models" in the sidebar
5. **Models Tab** — Read about KNN, SVM, ANN and see training summary
6. **Evaluation Tab** — View metrics comparison, confusion matrices, and classification reports
7. **Predict Tab** — Enter a student's information to get real-time predictions from all 3 models

---

## 📂 Project Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application |
| `student_performance.csv` | Sample dataset (500 student records) |
| `requirements.txt` | Python package dependencies |
| `project_documentation.docx` | Full project documentation / paper |

---

## 🤖 Algorithms Implemented

| Algorithm | Library | Key Parameter |
|-----------|---------|---------------|
| K-Nearest Neighbor (KNN) | scikit-learn | Configurable k (neighbors) |
| Support Vector Machine (SVM) | scikit-learn | Configurable kernel (RBF, linear, poly) |
| Artificial Neural Network (ANN) | scikit-learn (MLP) | Configurable hidden layers |

---

## 📊 Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score (weighted)
- Confusion Matrix per model
- Full Classification Report per model
