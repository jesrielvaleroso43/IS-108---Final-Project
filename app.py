import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #1565c0 100%);
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .main-header h1 { color: white; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #bbdefb; margin: 0.4rem 0 0 0; font-size: 1rem; }

    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #1565c0;
    }
    .metric-card h3 { color: #1565c0; font-size: 2rem; margin: 0; }
    .metric-card p  { color: #555; margin: 0.2rem 0 0 0; font-size: 0.85rem; }

    .model-card {
        background: #f8f9ff;
        border: 1px solid #e3e8ff;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .section-title {
        color: #1a237e;
        font-size: 1.4rem;
        font-weight: 700;
        border-bottom: 3px solid #1565c0;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
    .winner-badge {
        background: linear-gradient(135deg, #2e7d32, #43a047);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎓 Student Performance Prediction System</h1>
    <p>Business Intelligence Application | IS 108 Final Project | AY 2025-2026</p>
</div>
""", unsafe_allow_html=True)

# ─── Session State ────────────────────────────────────────────────────────────
if 'df' not in st.session_state:
    st.session_state.df = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'results' not in st.session_state:
    st.session_state.results = {}

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    uploaded = st.file_uploader("📂 Upload Dataset (CSV/Excel)", type=["csv", "xlsx", "xls"])
    use_sample = st.button("📋 Load Sample Dataset", use_container_width=True)

    if uploaded:
        try:
            if uploaded.name.endswith('.csv'):
                st.session_state.df = pd.read_csv(uploaded)
            else:
                st.session_state.df = pd.read_excel(uploaded)
            st.success(f"✅ Loaded: {uploaded.name}")
        except Exception as e:
            st.error(f"Error: {e}")

    if use_sample:
        try:
            import os
            csv_path = os.path.join(os.path.dirname(__file__), 'student_performance.csv')
            st.session_state.df = pd.read_csv(csv_path)
            st.success("✅ Sample dataset loaded!")
        except:
            st.error("Sample dataset not found.")

    if st.session_state.df is not None:
        st.markdown("---")
        st.markdown("### 🎯 Model Settings")
        target_col = st.selectbox("Target Column", st.session_state.df.columns.tolist(),
                                   index=len(st.session_state.df.columns)-1)
        test_size = st.slider("Test Set Size (%)", 10, 40, 20)
        knn_k = st.slider("KNN — Neighbors (k)", 1, 20, 5)
        svm_kernel = st.selectbox("SVM — Kernel", ["rbf", "linear", "poly", "sigmoid"])
        ann_layers = st.multiselect("ANN — Hidden Layers",
                                    ["(50,)", "(100,)", "(50,50)", "(100,50)", "(100,100,50)"],
                                    default=["(100,50)"])
        ann_layer = eval(ann_layers[0]) if ann_layers else (100, 50)

        st.markdown("---")
        train_btn = st.button("🚀 Train All Models", use_container_width=True, type="primary")
    else:
        target_col = None
        test_size = 20
        knn_k = 5
        svm_kernel = "rbf"
        ann_layer = (100, 50)
        train_btn = False

# ─── Main Tabs ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset", "🔧 Preprocessing", "🤖 Models", "📈 Evaluation", "🔮 Predict"
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 – DATASET
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    if st.session_state.df is None:
        st.info("👈 Upload a dataset or click **Load Sample Dataset** in the sidebar to begin.")
        st.markdown("""
        ### 📌 About This Application
        This Business Intelligence application predicts **Student Performance Levels** (High / Average / Low)
        using three machine learning algorithms:

        | Algorithm | Description |
        |-----------|-------------|
        | **KNN** | K-Nearest Neighbor — classifies based on closest training samples |
        | **SVM** | Support Vector Machine — finds optimal decision boundary |
        | **ANN** | Artificial Neural Network — learns complex patterns through layers |

        **Features used for prediction:**
        - Study hours per day, Attendance rate, Previous grade
        - Sleep hours, Family support, Internet access
        - Extra-curricular activities, Parent education, Travel time, Absences
        """)
    else:
        df = st.session_state.df
        st.markdown('<p class="section-title">📊 Dataset Overview</p>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="metric-card"><h3>{df.shape[0]}</h3><p>Total Records</p></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><h3>{df.shape[1]}</h3><p>Features</p></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><h3>{df.isnull().sum().sum()}</h3><p>Missing Values</p></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card"><h3>{df.duplicated().sum()}</h3><p>Duplicates</p></div>', unsafe_allow_html=True)

        st.markdown("#### 📋 Data Table")
        st.dataframe(df, use_container_width=True, height=300)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 📐 Data Types & Info")
            info_df = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.values,
                'Non-Null': df.notnull().sum().values,
                'Null': df.isnull().sum().values,
                'Unique': df.nunique().values
            })
            st.dataframe(info_df, use_container_width=True)

        with col2:
            st.markdown("#### 📊 Descriptive Statistics")
            st.dataframe(df.describe().round(2), use_container_width=True)

        if target_col and target_col in df.columns:
            st.markdown("#### 🎯 Target Distribution")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            counts = df[target_col].value_counts()
            colors = ['#1565c0', '#42a5f5', '#90caf9']
            ax1.bar(counts.index, counts.values, color=colors[:len(counts)])
            ax1.set_title('Class Distribution (Bar)', fontweight='bold')
            ax1.set_xlabel(target_col)
            ax1.set_ylabel('Count')
            ax2.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                    colors=colors[:len(counts)], startangle=90)
            ax2.set_title('Class Distribution (Pie)', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 – PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    if st.session_state.df is None:
        st.info("Load a dataset first.")
    else:
        df = st.session_state.df
        st.markdown('<p class="section-title">🔧 Data Preprocessing Pipeline</p>', unsafe_allow_html=True)

        steps = []
        df_proc = df.copy()

        # Missing values
        missing = df_proc.isnull().sum().sum()
        if missing > 0:
            df_proc = df_proc.fillna(df_proc.median(numeric_only=True))
            for col in df_proc.select_dtypes(include='object').columns:
                df_proc[col].fillna(df_proc[col].mode()[0], inplace=True)
            steps.append(("✅ Missing Values", f"Filled {missing} missing values (median/mode)"))
        else:
            steps.append(("✅ Missing Values", "No missing values found — dataset is complete"))

        # Duplicates
        dups = df_proc.duplicated().sum()
        if dups > 0:
            df_proc = df_proc.drop_duplicates()
            steps.append(("✅ Duplicates", f"Removed {dups} duplicate rows"))
        else:
            steps.append(("✅ Duplicates", "No duplicates found"))

        # Encoding
        cat_cols = [c for c in df_proc.select_dtypes(include='object').columns if c != target_col]
        le_dict = {}
        for col in cat_cols:
            le = LabelEncoder()
            df_proc[col] = le.fit_transform(df_proc[col].astype(str))
            le_dict[col] = le
        if cat_cols:
            steps.append(("✅ Encoding", f"Label-encoded {len(cat_cols)} categorical column(s): {', '.join(cat_cols)}"))
        else:
            steps.append(("✅ Encoding", "No categorical columns to encode"))

        # Encode target
        if target_col:
            le_target = LabelEncoder()
            y_encoded = le_target.fit_transform(df_proc[target_col].astype(str))
            steps.append(("✅ Target Encoding", f"Encoded '{target_col}': {list(le_target.classes_)}"))

        # Feature scaling
        num_cols = [c for c in df_proc.select_dtypes(include=np.number).columns if c != target_col]
        scaler = StandardScaler()
        steps.append(("✅ Feature Scaling", f"StandardScaler applied to {len(num_cols)} numeric feature(s)"))

        # Train/test split
        steps.append(("✅ Train/Test Split", f"Split: {100-test_size}% training / {test_size}% testing"))

        # Show steps
        for icon_title, desc in steps:
            st.markdown(f"""
            <div class="model-card">
                <strong>{icon_title}</strong><br>
                <span style="color:#555; font-size:0.9rem">{desc}</span>
            </div>
            """, unsafe_allow_html=True)

        # Correlation heatmap
        st.markdown("#### 🔥 Feature Correlation Heatmap")
        numeric_df = df_proc.select_dtypes(include=np.number)
        fig, ax = plt.subplots(figsize=(10, 6))
        mask = np.triu(np.ones_like(numeric_df.corr(), dtype=bool))
        sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='Blues',
                    mask=mask, ax=ax, linewidths=0.5)
        ax.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=13)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.session_state.df_proc = df_proc
        st.session_state.le_dict = le_dict
        st.session_state.le_target = le_target if target_col else None
        st.session_state.scaler = scaler
        st.session_state.num_cols = num_cols
        st.session_state.cat_cols = cat_cols
        st.session_state.target_col = target_col

# ════════════════════════════════════════════════════════════════════════════════
# TRAINING LOGIC
# ════════════════════════════════════════════════════════════════════════════════
def train_models():
    df_proc = st.session_state.df_proc
    target_col = st.session_state.target_col
    num_cols = st.session_state.num_cols
    scaler = st.session_state.scaler
    le_target = st.session_state.le_target

    X = df_proc.drop(columns=[target_col])
    y = le_target.transform(df_proc[target_col].astype(str))

    X_scaled = X.copy()
    X_scaled[num_cols] = scaler.fit_transform(X[num_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size/100, random_state=42, stratify=y)

    results = {}
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=knn_k),
        'SVM': SVC(kernel=svm_kernel, probability=True, random_state=42),
        'ANN': MLPClassifier(hidden_layer_sizes=ann_layer, max_iter=500, random_state=42)
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            'model': model,
            'y_pred': y_pred,
            'y_test': y_test,
            'accuracy':  accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall':    recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1':        f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'cm':        confusion_matrix(y_test, y_pred),
            'report':    classification_report(y_test, y_pred,
                                               target_names=le_target.classes_, zero_division=0)
        }

    st.session_state.results = results
    st.session_state.X_train = X_train
    st.session_state.X_test = X_test
    st.session_state.y_train = y_train
    st.session_state.y_test = y_test
    st.session_state.X_scaled = X_scaled
    st.session_state.models_trained = True
    return results

if train_btn:
    if 'df_proc' not in st.session_state:
        st.sidebar.error("Go to Preprocessing tab first, then train.")
    else:
        with st.spinner("Training KNN, SVM, and ANN..."):
            train_models()
        st.sidebar.success("✅ All models trained!")
        st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 – MODELS
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-title">🤖 Model Descriptions</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="model-card">
        <h4>📍 K-Nearest Neighbor (KNN)</h4>
        <p>KNN classifies a new data point by looking at the <strong>k</strong> closest points in the training set
        and assigning the majority class. It is a non-parametric, instance-based algorithm that requires no
        explicit training phase — the entire dataset is the model.</p>
        <p><strong>Key parameters:</strong> Number of neighbors (k), distance metric (Euclidean by default)</p>
        <p><strong>Best for:</strong> Smaller datasets with clear cluster boundaries</p>
    </div>

    <div class="model-card">
        <h4>📍 Support Vector Machine (SVM)</h4>
        <p>SVM finds the <strong>optimal hyperplane</strong> that best separates classes by maximizing the margin
        between support vectors. It uses kernel functions (RBF, linear, polynomial) to handle non-linear
        boundaries by mapping data into higher-dimensional space.</p>
        <p><strong>Key parameters:</strong> Kernel type, regularization parameter C, gamma</p>
        <p><strong>Best for:</strong> High-dimensional data, binary and multi-class problems</p>
    </div>

    <div class="model-card">
        <h4>📍 Artificial Neural Network (ANN)</h4>
        <p>ANN is inspired by biological neurons. It consists of an input layer, one or more hidden layers,
        and an output layer. Each neuron applies an <strong>activation function</strong> to weighted inputs,
        allowing the network to learn complex non-linear relationships through backpropagation.</p>
        <p><strong>Key parameters:</strong> Hidden layer sizes, activation function, learning rate, epochs</p>
        <p><strong>Best for:</strong> Complex patterns, large datasets with many features</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.models_trained:
        st.info("⬅️ Configure settings in the sidebar and click **Train All Models** to see results.")
    else:
        st.markdown('<p class="section-title">📊 Training Summary</p>', unsafe_allow_html=True)
        results = st.session_state.results
        cols = st.columns(3)
        colors_map = {'KNN': '#1565c0', 'SVM': '#6a1b9a', 'ANN': '#1b5e20'}

        for i, (name, res) in enumerate(results.items()):
            with cols[i]:
                st.markdown(f"""
                <div class="metric-card" style="border-left-color:{colors_map[name]}">
                    <h3>{res['accuracy']:.1%}</h3>
                    <p><strong>{name}</strong> Accuracy</p>
                </div>
                """, unsafe_allow_html=True)
                st.metric("Precision", f"{res['precision']:.4f}")
                st.metric("Recall",    f"{res['recall']:.4f}")
                st.metric("F1-Score",  f"{res['f1']:.4f}")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 – EVALUATION
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    if not st.session_state.models_trained:
        st.info("Train the models first to see evaluation results.")
    else:
        results = st.session_state.results
        le_target = st.session_state.le_target
        st.markdown('<p class="section-title">📈 Model Evaluation & Comparison</p>', unsafe_allow_html=True)

        # Metrics comparison table
        st.markdown("#### 📋 Metrics Comparison Table")
        metrics_df = pd.DataFrame({
            'Model': list(results.keys()),
            'Accuracy': [f"{r['accuracy']:.4f}" for r in results.values()],
            'Precision': [f"{r['precision']:.4f}" for r in results.values()],
            'Recall': [f"{r['recall']:.4f}" for r in results.values()],
            'F1-Score': [f"{r['f1']:.4f}" for r in results.values()],
        })
        best_model = max(results, key=lambda k: results[k]['accuracy'])
        st.dataframe(metrics_df, use_container_width=True)
        st.markdown(f'<span class="winner-badge">🏆 Best Model: {best_model} ({results[best_model]["accuracy"]:.1%} accuracy)</span>', unsafe_allow_html=True)

        # Bar charts
        st.markdown("#### 📊 Performance Comparison Charts")
        fig, axes = plt.subplots(1, 4, figsize=(14, 4))
        metric_keys = ['accuracy', 'precision', 'recall', 'f1']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#1565c0', '#6a1b9a', '#1b5e20']

        for ax, key, label in zip(axes, metric_keys, metric_labels):
            vals = [results[m][key] for m in results]
            bars = ax.bar(list(results.keys()), vals, color=colors, edgecolor='white', linewidth=1.5)
            ax.set_title(label, fontweight='bold')
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(label)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Confusion Matrices
        st.markdown("#### 🔲 Confusion Matrices")
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, (name, res) in zip(axes, results.items()):
            sns.heatmap(res['cm'], annot=True, fmt='d', cmap='Blues',
                        xticklabels=le_target.classes_,
                        yticklabels=le_target.classes_, ax=ax,
                        linewidths=0.5, linecolor='white')
            ax.set_title(f'{name} — Confusion Matrix', fontweight='bold')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Classification Reports
        st.markdown("#### 📄 Classification Reports")
        for name, res in results.items():
            with st.expander(f"📋 {name} — Full Classification Report"):
                st.code(res['report'])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 – PREDICT
# ════════════════════════════════════════════════════════════════════════════════
with tab5:
    if not st.session_state.models_trained:
        st.info("Train the models first before making predictions.")
    else:
        results = st.session_state.results
        le_target = st.session_state.le_target
        scaler = st.session_state.scaler
        num_cols = st.session_state.num_cols
        le_dict = st.session_state.le_dict
        df_proc = st.session_state.df_proc
        target_col = st.session_state.target_col

        st.markdown('<p class="section-title">🔮 Predict Student Performance</p>', unsafe_allow_html=True)
        st.markdown("Enter a student's information below to predict their performance level.")

        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            inputs = {}

            feature_cols = [c for c in df_proc.columns if c != target_col]

            # Numeric features
            num_features = {
                'StudyHoursPerDay': (0.0, 12.0, 5.0, "📚 Study Hours/Day"),
                'AttendanceRate':   (40.0, 100.0, 80.0, "🏫 Attendance Rate (%)"),
                'PreviousGrade':    (50.0, 100.0, 75.0, "📝 Previous Grade"),
                'SleepHours':       (3.0, 10.0, 7.0, "💤 Sleep Hours/Night"),
                'TravelTime':       (1, 4, 2, "🚌 Travel Time (1=<15min, 4=>1hr)"),
                'NumAbsences':      (0, 20, 3, "❌ Number of Absences"),
            }

            cat_features = {
                'FamilySupport':    (['Low', 'Medium', 'High'], "👨‍👩‍👧 Family Support"),
                'InternetAccess':   (['No', 'Yes'], "🌐 Internet Access"),
                'ExtraCurricular':  (['No', 'Yes'], "⚽ Extra-Curricular"),
                'ParentEducation':  (['None', 'High School', 'College', 'Graduate'], "🎓 Parent Education"),
            }

            with col1:
                for fname, (mn, mx, default, label) in num_features.items():
                    if fname in feature_cols:
                        if isinstance(mn, float):
                            inputs[fname] = st.number_input(label, min_value=mn, max_value=mx, value=default, step=0.1)
                        else:
                            inputs[fname] = st.number_input(label, min_value=mn, max_value=mx, value=default, step=1)

            with col2:
                for fname, (options, label) in cat_features.items():
                    if fname in feature_cols:
                        inputs[fname] = st.selectbox(label, options)

            submitted = st.form_submit_button("🔮 Predict Performance", use_container_width=True, type="primary")

        if submitted:
            try:
                input_df = pd.DataFrame([inputs])

                # Encode categoricals
                for col, le in le_dict.items():
                    if col in input_df.columns:
                        input_df[col] = le.transform(input_df[col].astype(str))

                # Scale numerics
                input_df[num_cols] = scaler.transform(input_df[num_cols])

                # Ensure column order
                X_cols = [c for c in df_proc.columns if c != target_col]
                input_df = input_df[X_cols]

                st.markdown("### 🎯 Prediction Results")
                pred_cols = st.columns(3)
                colors_map = {'KNN': '#1565c0', 'SVM': '#6a1b9a', 'ANN': '#1b5e20'}
                emoji_map = {'High': '🌟', 'Average': '📘', 'Low': '⚠️'}

                for i, (name, res) in enumerate(results.items()):
                    pred = le_target.inverse_transform([res['model'].predict(input_df)[0]])[0]
                    proba = res['model'].predict_proba(input_df)[0]
                    with pred_cols[i]:
                        st.markdown(f"""
                        <div class="metric-card" style="border-left-color:{colors_map[name]}">
                            <h3>{emoji_map.get(pred,'📊')} {pred}</h3>
                            <p><strong>{name}</strong> Prediction</p>
                        </div>
                        """, unsafe_allow_html=True)
                        for cls, prob in zip(le_target.classes_, proba):
                            st.progress(float(prob), text=f"{cls}: {prob:.1%}")

                # Best model recommendation
                best_model = max(results, key=lambda k: results[k]['accuracy'])
                best_pred = le_target.inverse_transform(
                    [results[best_model]['model'].predict(input_df)[0]])[0]
                st.success(f"🏆 **Best Model ({best_model}) recommends:** {emoji_map.get(best_pred,'📊')} **{best_pred} Performance**")
            except Exception as e:
                st.error(f"Prediction error: {e}")
