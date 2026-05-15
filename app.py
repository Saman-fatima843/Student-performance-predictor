import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils import resample

# Page Config
st.set_page_config(page_title="Student Performance Prediction", layout="wide", page_icon="")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #ffffff;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #e3f2fd;
        color: #1565c0;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    </style>
    """, unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('preprocessed_dataset.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure 'preprocessed_dataset.csv' exists.")
        return None

df = load_data()

# Sidebar
st.sidebar.image("https://img.icons8.com/clouds/100/000000/student-male.png", width=100)
st.sidebar.title("Student Performance")
st.sidebar.info("**Developed by:**\n\nNehza\n\n**Roll No:** 23F-0822\n\n**Course:** CS 4048 - Data Science")
st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation Tips")
st.sidebar.markdown("- Use **Home** for project info.")
st.sidebar.markdown("- Use **EDA** to explore data.")
st.sidebar.markdown("- Use **Prediction** to forecast scores.")
st.sidebar.markdown("- Use **Comparison** to evaluate models.")

# Helper Functions
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'Model': model_name, 'MAE': mae, 'RMSE': rmse, 'R2': r2}

def bootstrap_ci(model, X, y, X_test, n_iterations=100):
    preds = []
    # Convert to numpy for resampling
    X_np = X.values
    y_np = y.values
    
    for _ in range(n_iterations):
        X_sample, y_sample = resample(X_np, y_np)
        model.fit(X_sample, y_sample)
        preds.append(model.predict(X_test))
    
    preds = np.array(preds)
    lower = np.percentile(preds, 2.5, axis=0)
    upper = np.percentile(preds, 97.5, axis=0)
    return lower, upper

# Main Layout
if df is not None:
    tab1, tab2, tab3, tab4 = st.tabs(["Home & Workflow", "Interactive EDA", "Advanced Prediction", "Model Comparison"])

    # --- TAB 1: HOME & WORKFLOW ---
    with tab1:
        st.title("Student Performance Prediction System")
        st.markdown("### Project Overview")
        st.write("""
        This advanced data science project predicts student performance in **Midterm I**, **Midterm II**, and **Final Exams**. 
        By analyzing assignment and quiz scores, we provide actionable insights for educators to identify at-risk students early.
        """)
        
        st.markdown("---")
        st.subheader("Detailed Workflow Pipeline")
        
        # Advanced Graphviz Diagram
        st.graphviz_chart("""
        digraph G {
            rankdir=LR;
            node [shape=box, style="filled,rounded", fontname="Helvetica", fontsize=10];
            edge [fontname="Helvetica", fontsize=8];

            subgraph cluster_0 {
                label = "Data Acquisition";
                style=filled; color=lightgrey;
                node [fillcolor=white];
                Sheets [label="6 Excel Sheets\n(Raw Data)"];
            }

            subgraph cluster_1 {
                label = "Preprocessing";
                style=filled; color="#e1f5fe";
                node [fillcolor=white];
                Merge [label="Merge Sheets"];
                Clean [label="Clean Metadata\n(Remove Headers)"];
                Impute [label="Handle Missing\n(Median Imputation)"];
                Sheets -> Merge -> Clean -> Impute;
            }

            subgraph cluster_2 {
                label = "Feature Engineering";
                style=filled; color="#fff3e0";
                node [fillcolor=white];
                Agg [label="Aggregates\n(Avg/Total Asg & Quiz)"];
                Impute -> Agg;
            }

            subgraph cluster_3 {
                label = "Modeling Strategy";
                style=filled; color="#e8f5e9";
                node [fillcolor=white];
                Split [label="Train/Test Split\n(80/20)"];
                Models [label="Models:\n1. Simple LR\n2. Multiple LR\n3. Polynomial (Deg 2)\n4. Dummy (Baseline)"];
                Agg -> Split -> Models;
            }

            subgraph cluster_4 {
                label = "Evaluation & Deployment";
                style=filled; color="#f3e5f5";
                node [fillcolor=white];
                Metrics [label="Metrics:\nMAE, RMSE, R2"];
                Bootstrap [label="Bootstrapping\n(95% CI)"];
                App [label="Streamlit App\n(Interactive Dashboard)"];
                Models -> Metrics -> Bootstrap -> App;
            }
        }
        """)

    # --- TAB 2: INTERACTIVE EDA ---
    with tab2:
        st.title("Exploratory Data Analysis")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown("### Dataset Stats")
            st.dataframe(df.describe().T[['mean', 'std', 'min', 'max']], height=400)
        
        with col2:
            st.markdown("### Target Variable Distributions")
            target_option = st.selectbox("Select Target", ['SI', 'SII', 'Final'])
            fig = px.histogram(df, x=target_option, nbins=30, marginal="box", title=f"Distribution of {target_option}", color_discrete_sequence=['#636EFA'])
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown("### Correlation Heatmap")
        numeric_df = df.select_dtypes(include=['float64', 'int64'])
        corr = numeric_df.corr()
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r', title="Feature Correlation Matrix")
        st.plotly_chart(fig_corr, use_container_width=True)
        
        st.markdown("### Summary Distributions (Notebook Style)")
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            fig_d1 = px.histogram(df, x='SI', nbins=30, title='Midterm I', color_discrete_sequence=['skyblue'])
            st.plotly_chart(fig_d1, use_container_width=True)
        with col_d2:
            fig_d2 = px.histogram(df, x='SII', nbins=30, title='Midterm II', color_discrete_sequence=['lightgreen'])
            st.plotly_chart(fig_d2, use_container_width=True)
        with col_d3:
            fig_d3 = px.histogram(df, x='Final', nbins=30, title='Final Exam', color_discrete_sequence=['salmon'])
            st.plotly_chart(fig_d3, use_container_width=True)

        st.markdown("### Key Relationships (Notebook Style)")
        col_k1, col_k2 = st.columns(2)
        with col_k1:
            fig_k1 = px.scatter(df, x='avg_assignment', y='Final', title='Avg Assignment vs Final', color='Final', color_continuous_scale='Viridis')
            st.plotly_chart(fig_k1, use_container_width=True)
        with col_k2:
            fig_k2 = px.scatter(df, x='SI', y='Final', title='Midterm I vs Final', color='Final', color_continuous_scale='Viridis')
            st.plotly_chart(fig_k2, use_container_width=True)

        st.markdown("---")
        st.markdown("### Interactive Exploration")
        st.markdown("#### Scatter Analysis")
        x_axis = st.selectbox("Select X-axis", df.columns, index=df.columns.get_loc('avg_assignment'))
        y_axis = st.selectbox("Select Y-axis", ['SI', 'SII', 'Final'], index=2)
        fig_scatter = px.scatter(df, x=x_axis, y=y_axis, title=f"{x_axis} vs {y_axis}", color=y_axis, color_continuous_scale='Viridis')
        st.plotly_chart(fig_scatter, use_container_width=True)

    # --- TAB 3: ADVANCED PREDICTION ---
    with tab3:
        st.title("Advanced Prediction & What-If Analysis")
        
        col_conf, col_input = st.columns([1, 2])
        
        with col_conf:
            st.markdown("### Configuration")
            rq = st.selectbox("Prediction Goal", ["RQ1: Predict Midterm I", "RQ2: Predict Midterm II", "RQ3: Predict Final Exam"])
            st.info("Adjust the sliders on the right to perform 'What-If' analysis. See how changing assignment/quiz scores affects the predicted outcome.")

        with col_input:
            st.markdown("### Student Score Inputs")
            # Assignments
            with st.expander("Assignments (As1 - As6)", expanded=True):
                c1, c2, c3 = st.columns(3)
                as1 = c1.slider("As1", 0.0, 100.0, 80.0)
                as2 = c2.slider("As2", 0.0, 100.0, 75.0)
                as3 = c3.slider("As3", 0.0, 100.0, 70.0)
                as4 = c1.slider("As4", 0.0, 100.0, 85.0)
                as5 = c2.slider("As5", 0.0, 100.0, 90.0)
                as6 = c3.slider("As6", 0.0, 100.0, 80.0)
            
            # Quizzes
            with st.expander("Quizzes (Qz1 - Qz8)", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                qz1 = c1.slider("Qz1", 0.0, 100.0, 8.0)
                qz2 = c2.slider("Qz2", 0.0, 100.0, 7.0)
                qz3 = c3.slider("Qz3", 0.0, 100.0, 9.0)
                qz4 = c4.slider("Qz4", 0.0, 100.0, 6.0)
                qz5 = c1.slider("Qz5", 0.0, 100.0, 8.0)
                qz6 = c2.slider("Qz6", 0.0, 100.0, 7.0)
                qz7 = c3.slider("Qz7", 0.0, 100.0, 9.0)
                qz8 = c4.slider("Qz8", 0.0, 100.0, 10.0)

            input_data = {
                'As1': as1, 'As2': as2, 'As3': as3, 'As4': as4, 'As5': as5, 'As6': as6,
                'Qz1': qz1, 'Qz2': qz2, 'Qz3': qz3, 'Qz4': qz4, 'Qz5': qz5, 'Qz6': qz6, 'Qz7': qz7, 'Qz8': qz8
            }

            if rq == "RQ2: Predict Midterm II":
                si_input = st.slider("Midterm I Score", 0.0, 100.0, 15.0)
                input_data['SI'] = si_input
            elif rq == "RQ3: Predict Final Exam":
                c1, c2 = st.columns(2)
                si_input = c1.slider("Midterm I Score", 0.0, 100.0, 15.0)
                sii_input = c2.slider("Midterm II Score", 0.0, 100.0, 15.0)
                input_data['SI'] = si_input
                input_data['SII'] = sii_input

        # Prediction Logic
        features = [col for col in df.columns if (col.startswith('As') or col.startswith('Qz')) and col not in ['avg_assignment', 'total_assignment', 'avg_quiz', 'total_quiz']]
        features = [f for f in features if f in df.columns]
        
        if rq == "RQ1: Predict Midterm I":
            target = 'SI'
        elif rq == "RQ2: Predict Midterm II":
            target = 'SII'
            features += ['SI']
        else:
            target = 'Final'
            features += ['SI', 'SII']
            
        X = df[features]
        y = df[target]
        input_df = pd.DataFrame([input_data])[features]
        
        # Train & Predict
        model = LinearRegression()
        model.fit(X, y)
        prediction = model.predict(input_df)[0]
        
        # Bootstrap for CI
        # Note: In a real app, pre-compute this or use a lighter method. Here we do a small bootstrap for demo.
        lower, upper = bootstrap_ci(LinearRegression(), X, y, input_df, n_iterations=50)
        
        st.markdown("---")
        st.subheader("Prediction Results")
        
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric(label=f"Predicted {target}", value=f"{prediction:.2f}")
        metric_col2.metric(label="Lower 95% CI", value=f"{lower[0]:.2f}")
        metric_col3.metric(label="Upper 95% CI", value=f"{upper[0]:.2f}")
        
        # Feature Importance
        st.markdown("#### Feature Contributions (Coefficients)")
        coef_df = pd.DataFrame({'Feature': features, 'Coefficient': model.coef_})
        coef_df = coef_df.sort_values(by='Coefficient', ascending=False)
        fig_coef = px.bar(coef_df, x='Coefficient', y='Feature', orientation='h', title="Feature Importance", color='Coefficient', color_continuous_scale='Bluered')
        st.plotly_chart(fig_coef, use_container_width=True)

    # --- TAB 4: MODEL COMPARISON ---
    with tab4:
        st.title("Model Comparison & Insights")
        
        rq_comp = st.selectbox("Select Research Question for Comparison", ["RQ1", "RQ2", "RQ3"])
        
        features = [col for col in df.columns if (col.startswith('As') or col.startswith('Qz')) and col not in ['avg_assignment', 'total_assignment', 'avg_quiz', 'total_quiz']]
        features = [f for f in features if f in df.columns]
        
        if rq_comp == "RQ1":
            target = 'SI'
            X = df[features]
        elif rq_comp == "RQ2":
            target = 'SII'
            features += ['SI']
            X = df[features]
        else:
            target = 'Final'
            features += ['SI', 'SII']
            X = df[features]
            
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Models
        models = {
            "Dummy (Baseline)": DummyRegressor(strategy='mean'),
            "Multiple Linear Regression": LinearRegression(),
            "Polynomial Regression (Deg 2)": make_pipeline(PolynomialFeatures(2), LinearRegression())
        }
        
        results = []
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            res = evaluate_model(y_test, y_pred, name)
            results.append(res)
            
        res_df = pd.DataFrame(results)
        
        st.markdown("### Performance Metrics")
        st.dataframe(res_df.style.highlight_min(subset=['MAE', 'RMSE'], color='#d1e7dd').highlight_max(subset=['R2'], color='#d1e7dd'), use_container_width=True)
        
        # Visualization of Metrics
        st.markdown("### Metric Comparison")
        metric_to_plot = st.selectbox("Select Metric to Visualize", ['MAE', 'RMSE', 'R2'])
        fig_metric = px.bar(res_df, x='Model', y=metric_to_plot, color='Model', title=f"Model Comparison - {metric_to_plot}")
        st.plotly_chart(fig_metric, use_container_width=True)
        
        # Actual vs Predicted for Best Model (Linear Regression for simplicity visualization)
        st.markdown("### Actual vs Predicted (Multiple LR)")
        lr = models["Multiple Linear Regression"]
        y_pred_lr = lr.predict(X_test)
        
        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(x=y_test, y=y_pred_lr, mode='markers', name='Predictions', marker=dict(color='#636EFA', opacity=0.7)))
        fig_avp.add_trace(go.Scatter(x=[y.min(), y.max()], y=[y.min(), y.max()], mode='lines', name='Perfect Prediction', line=dict(color='red', dash='dash')))
        fig_avp.update_layout(title="Actual vs Predicted", xaxis_title="Actual Marks", yaxis_title="Predicted Marks")
        st.plotly_chart(fig_avp, use_container_width=True)
        
        # Residuals
        residuals = y_test - y_pred_lr
        fig_res = px.scatter(x=y_pred_lr, y=residuals, title="Residual Plot", labels={'x': 'Predicted', 'y': 'Residuals'})
        fig_res.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_res, use_container_width=True)
