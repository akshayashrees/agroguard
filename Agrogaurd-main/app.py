"""
AgroGuard - A Multimodal AI System for Precision Agriculture
Intelligent Disease Detection and Soil-Based Crop Recommendation

Streamlit Web Application
Authors: Apoorvan A (23BCE0755), Akshaya Shree S (23BCE0884)
Course: BCSE206L - Foundations of Data Science
VIT Vellore, Winter Semester 2025-26
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from crop_recommendation import CropRecommendationEngine
from disease_detection import DiseaseDetector, DISEASE_CLASSES, DISEASE_INFO

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroGuard - Smart Farming AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Minimal dark theme CSS */

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #0E1117;
    }

    /* Accent color for metrics and highlights */
    .metric-accent {
        color: #10B981;
        font-weight: 700;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        padding: 8px 16px;
        font-weight: 600;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 6px;
        transition: all 0.2s ease;
        font-weight: 600;
    }

    .stButton > button:hover {
        border-color: #10B981;
        box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2);
    }

    /* Metric value color */
    div[data-testid="stMetricValue"] {
        color: #10B981;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)


# ─── Cache: Load & train models ────────────────────────────────────────────
@st.cache_resource
def load_crop_engine():
    """Load data and train or load all crop recommendation models."""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'crop_recommendation.csv')
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'crop_engine.pkl')

    if not os.path.exists(data_path):
        from generate_crop_data import generate_crop_dataset
        df = generate_crop_dataset()
        df.to_csv(data_path, index=False)

    engine = CropRecommendationEngine(data_path)

    if os.path.exists(model_path):
        print("Loading cached crop recommendation models...")
        engine.load_data()
        engine.preprocess()
        engine.load_model(model_path)
    else:
        print("Training crop recommendation models...")
        engine.load_data()
        engine.preprocess()
        engine.train_all_models()
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        engine.save_model(model_path)

    return engine


@st.cache_resource
def load_disease_detector():
    """Load the disease detection model."""
    detector = DiseaseDetector()
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'disease_model.h5')
    if os.path.exists(model_path):
        try:
            detector.load_model(model_path)
        except:
            pass
    return detector


# ─── Sidebar ────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("### 🌾 AgroGuard")
        st.caption("Multimodal AI for Smart Farming")

        st.divider()

        page = st.radio(
            "Navigate",
            ["🏠 Home",
             "📊 Data Explorer",
             "🤖 Model Arena",
             "🔬 Crop Predictor",
             "🍃 Disease Detector",
             "📈 Insights Dashboard"],
            label_visibility="collapsed"
        )

        st.divider()

        st.markdown("**Project Info**")
        st.caption("Course: BCSE206L - FDS  \nSemester: Winter 2025-26  \nVIT Vellore")

        st.markdown("**Team**")
        st.caption("Apoorvan A (23BCE0755)  \nAkshaya Shree S (23BCE0884)")

    return page


# ─── Pages ──────────────────────────────────────────────────────────────────

def page_home():
    st.markdown("# 🌾 AgroGuard")
    st.markdown("A Multimodal AI System for Precision Agriculture — Intelligent Disease Detection & Soil-Based Crop Recommendation")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Disease Classes", "15")
    with col2:
        st.metric("Recommended Crops", "22")
    with col3:
        st.metric("ML Models", "8")
    with col4:
        st.metric("Prediction Accuracy", "99%+")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🍃 The Eye — Disease Detection")
        st.markdown("""
Upload a plant leaf image and our **MobileNetV2-based CNN** will identify the disease
and recommend treatment. Powered by transfer learning on the PlantVillage dataset
(50,000+ images), with **Grad-CAM explainability** showing exactly which regions of
the leaf triggered the diagnosis.

**Supported crops:** Tomato, Potato, Pepper (Bell)
        """)

    with col2:
        st.markdown("### 🧠 The Brain — Crop Recommendation")
        st.markdown("""
Enter your soil parameters and our **ensemble ML pipeline** recommends the optimal
crop. We train and compare **8 algorithms** (Random Forest, XGBoost, SVM, KNN,
Gradient Boosting, Decision Tree, Naive Bayes, Logistic Regression) with
**SHAP explainability** to show which soil factors drive each prediction.

**Features:** N, P, K, Temperature, Humidity, pH, Rainfall
        """)

    st.markdown("---")
    st.markdown("### 🏗️ System Architecture")

    arch_fig = go.Figure()
    # Nodes
    nodes = {
        'User': (0.5, 0.95),
        'Streamlit UI': (0.5, 0.8),
        'Image Upload': (0.2, 0.65),
        'Soil Data Input': (0.8, 0.65),
        'MobileNetV2\nCNN': (0.2, 0.45),
        'Random Forest\n+ 7 Models': (0.8, 0.45),
        'Grad-CAM': (0.1, 0.3),
        'SHAP': (0.9, 0.3),
        'Disease\nDiagnosis': (0.2, 0.15),
        'Crop\nRecommendation': (0.8, 0.15),
        'Actionable Insights': (0.5, 0.02),
    }

    for name, (x, y) in nodes.items():
        color = '#10B981' if 'CNN' in name or 'Forest' in name else (
            '#6366F1' if 'CAM' in name or 'SHAP' in name else '#8B5CF6')
        arch_fig.add_annotation(
            x=x, y=y, text=f"<b>{name}</b>",
            showarrow=False,
            font=dict(size=11, color='white'),
            bgcolor=color,
            bordercolor=color,
            borderwidth=2,
            borderpad=8,
            opacity=0.9,
        )

    # Edges
    edges = [
        ('User', 'Streamlit UI'), ('Streamlit UI', 'Image Upload'),
        ('Streamlit UI', 'Soil Data Input'), ('Image Upload', 'MobileNetV2\nCNN'),
        ('Soil Data Input', 'Random Forest\n+ 7 Models'),
        ('MobileNetV2\nCNN', 'Grad-CAM'), ('Random Forest\n+ 7 Models', 'SHAP'),
        ('MobileNetV2\nCNN', 'Disease\nDiagnosis'),
        ('Random Forest\n+ 7 Models', 'Crop\nRecommendation'),
        ('Disease\nDiagnosis', 'Actionable Insights'),
        ('Crop\nRecommendation', 'Actionable Insights'),
    ]

    for n1, n2 in edges:
        x0, y0 = nodes[n1]
        x1, y1 = nodes[n2]
        arch_fig.add_shape(
            type='line', x0=x0, y0=y0, x1=x1, y1=y1,
            line=dict(color='#10B981', width=2, dash='dot')
        )

    arch_fig.update_layout(
        xaxis=dict(range=[-0.05, 1.05], showgrid=False, zeroline=False, visible=False),
        yaxis=dict(range=[-0.05, 1.05], showgrid=False, zeroline=False, visible=False),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        template='plotly_dark',
        height=550,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(arch_fig, width="stretch")


def page_data_explorer(engine):
    st.markdown("# 📊 Data Explorer")
    st.markdown("Comprehensive Exploratory Data Analysis of the Crop Recommendation Dataset")

    df = engine.df
    stats = engine.get_eda_stats()

    # Dataset overview
    st.markdown("### Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Samples", f"{df.shape[0]:,}")
    col2.metric("Features", f"{len(engine.FEATURE_COLS)}")
    col3.metric("Unique Crops", f"{df['label'].nunique()}")
    col4.metric("Missing Values", f"{df.isnull().sum().sum()}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 Data Sample", "📊 Distributions", "🔥 Correlation", "🌾 Crop Profiles", "📈 Statistical Summary"
    ])

    with tab1:
        st.dataframe(df.head(20), width="stretch", height=400)
        st.caption(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    with tab2:
        st.markdown("#### Feature Distributions")
        feature = st.selectbox("Select Feature", engine.FEATURE_COLS)
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                df, x=feature, color='label', nbins=50,
                title=f'Distribution of {feature} by Crop',
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig.update_layout(
                height=450, bargap=0.05,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            fig = px.box(
                df, x='label', y=feature,
                title=f'{feature} Box Plot by Crop',
                color='label',
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig.update_layout(
                height=450, xaxis_tickangle=45, showlegend=False,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")

    with tab3:
        st.markdown("#### Correlation Heatmap")
        corr = df[engine.FEATURE_COLS].corr()
        fig = px.imshow(
            corr, text_auto='.2f',
            color_continuous_scale='Viridis',
            title='Feature Correlation Matrix',
            aspect='auto'
        )
        fig.update_layout(
            height=500,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Pair Plot (Top 4 Features)")
        top_features = ['N', 'P', 'K', 'ph']
        fig = px.scatter_matrix(
            df, dimensions=top_features, color='label',
            title='Scatter Matrix of Key Soil Parameters',
            color_discrete_sequence=px.colors.qualitative.Plotly,
            height=700
        )
        fig.update_traces(diagonal_visible=False, marker=dict(size=3, opacity=0.5))
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

    with tab4:
        st.markdown("#### Average Nutrient Profile per Crop")
        crop_means = df.groupby('label')[engine.FEATURE_COLS].mean().reset_index()

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)', 'pH Level')
        )
        for i, feat in enumerate(['N', 'P', 'K', 'ph']):
            sorted_df = crop_means.sort_values(feat, ascending=True)
            row = i // 2 + 1
            col = i % 2 + 1
            fig.add_trace(
                go.Bar(x=sorted_df[feat], y=sorted_df['label'],
                       orientation='h', name=feat,
                       marker_color=['#10B981', '#6366F1', '#8B5CF6', '#EC4899',
                                     '#F59E0B', '#3B82F6', '#06B6D4', '#14B8A6',
                                     '#10B981', '#6366F1', '#8B5CF6', '#EC4899',
                                     '#F59E0B', '#3B82F6', '#06B6D4', '#14B8A6',
                                     '#10B981', '#6366F1', '#8B5CF6', '#EC4899',
                                     '#F59E0B', '#3B82F6'][:len(sorted_df)]),
                row=row, col=col
            )
        fig.update_layout(
            height=700, showlegend=False,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

        # Radar chart for selected crops
        st.markdown("#### Crop Comparison Radar Chart")
        selected_crops = st.multiselect(
            "Select crops to compare",
            df['label'].unique().tolist(),
            default=['rice', 'cotton', 'coffee', 'banana']
        )
        if selected_crops:
            fig = go.Figure()
            features_for_radar = ['N', 'P', 'K', 'temperature', 'humidity', 'rainfall']
            for crop in selected_crops:
                vals = crop_means[crop_means['label'] == crop][features_for_radar].values.flatten()
                # Normalize to 0-1
                max_vals = crop_means[features_for_radar].max().values
                vals_norm = vals / max_vals
                fig.add_trace(go.Scatterpolar(
                    r=list(vals_norm) + [vals_norm[0]],
                    theta=features_for_radar + [features_for_radar[0]],
                    name=crop.title(),
                    fill='toself',
                    opacity=0.6
                ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                height=500,
                title="Normalized Nutrient Requirements Comparison",
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")

    with tab5:
        st.markdown("#### Descriptive Statistics")
        st.dataframe(stats['describe'].round(2), width="stretch")

        st.markdown("#### Crop Distribution")
        fig = px.bar(
            x=stats['crop_counts'].index,
            y=stats['crop_counts'].values,
            title='Samples per Crop',
            labels={'x': 'Crop', 'y': 'Count'},
            color=stats['crop_counts'].index,
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(
            showlegend=False, xaxis_tickangle=45,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")


def page_model_arena(engine):
    st.markdown("# 🤖 Model Arena")
    st.markdown("Head-to-head comparison of 8 machine learning algorithms for crop recommendation")

    results = engine.results
    comparison_df = engine.get_comparison_df()

    # Performance overview
    st.markdown("### Model Performance Comparison")
    st.dataframe(
        comparison_df.style.highlight_max(
            subset=['Accuracy', 'F1-Score', 'Precision', 'Recall', 'CV Mean'],
            color='rgba(16, 185, 129, 0.3)'
        ).format({
            'Accuracy': '{:.4f}', 'F1-Score': '{:.4f}',
            'Precision': '{:.4f}', 'Recall': '{:.4f}',
            'CV Mean': '{:.4f}', 'CV Std': '{:.4f}'
        }),
        width="stretch"
    )

    st.success(f"🏆 **Best Model: {engine.best_model_name}** — "
               f"Accuracy: {results[engine.best_model_name]['accuracy']:.4f} | "
               f"F1: {results[engine.best_model_name]['f1_weighted']:.4f}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Accuracy Chart", "🎯 Confusion Matrix", "📈 Cross-Validation", "🌿 Feature Importance"
    ])

    with tab1:
        fig = go.Figure()
        colors = ['#10B981' if name == engine.best_model_name else '#6366F1'
                  for name in comparison_df['Model']]
        fig.add_trace(go.Bar(
            x=comparison_df['Model'],
            y=comparison_df['Accuracy'],
            marker_color=colors,
            text=comparison_df['Accuracy'].apply(lambda x: f'{x:.4f}'),
            textposition='outside',
        ))
        fig.update_layout(
            title='Model Accuracy Comparison',
            yaxis_title='Accuracy',
            yaxis_range=[comparison_df['Accuracy'].min() - 0.05, 1.02],
            height=450,
            xaxis_tickangle=30,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

        # Multi-metric radar
        fig = go.Figure()
        metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall', 'CV Mean']
        for _, row in comparison_df.iterrows():
            vals = [row[m] for m in metrics]
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=metrics + [metrics[0]],
                name=row['Model'],
                fill='toself',
                opacity=0.5
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0.8, 1.0])),
            title='Multi-Metric Model Comparison',
            height=500,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

    with tab2:
        model_name = st.selectbox("Select Model", list(results.keys()))
        cm = results[model_name]['confusion_matrix']
        classes = engine.label_encoder.classes_

        fig = px.imshow(
            cm, text_auto=True,
            x=classes, y=classes,
            color_continuous_scale='Viridis',
            title=f'Confusion Matrix — {model_name}',
            labels=dict(x="Predicted", y="Actual"),
            aspect='auto'
        )
        fig.update_layout(
            height=600, xaxis_tickangle=45,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

    with tab3:
        cv_data = []
        for name, res in results.items():
            cv_data.append({
                'Model': name,
                'CV Mean': res['cv_mean'],
                'CV Std': res['cv_std'],
                'Lower': res['cv_mean'] - res['cv_std'],
                'Upper': res['cv_mean'] + res['cv_std'],
            })
        cv_df = pd.DataFrame(cv_data).sort_values('CV Mean', ascending=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=cv_df['Model'], x=cv_df['CV Mean'],
            orientation='h',
            error_x=dict(type='data', array=cv_df['CV Std'].values),
            marker_color='#10B981',
            text=cv_df['CV Mean'].apply(lambda x: f'{x:.4f}'),
            textposition='outside',
        ))
        fig.update_layout(
            title='5-Fold Cross-Validation Scores (with std)',
            xaxis_title='Accuracy',
            height=400,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

    with tab4:
        fi_df = engine.get_feature_importance()
        if fi_df is not None:
            fig = px.bar(
                fi_df, x='Importance', y='Feature',
                orientation='h', title=f'Feature Importance ({engine.best_model_name})',
                color='Importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(
                height=400,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")

        # SHAP
        if HAS_SHAP:
            st.markdown("### SHAP Feature Impact Analysis")
            try:
                shap_result = engine.compute_shap_values(max_samples=100)
                if shap_result is not None:
                    shap_values, X_bg = shap_result

                    # Robustly compute mean |SHAP| per feature
                    if isinstance(shap_values, list):
                        # One array per class, each shape (n_samples, n_features)
                        per_class = []
                        for sv in shap_values:
                            a = np.abs(np.array(sv))
                            if a.ndim == 2:
                                per_class.append(a.mean(axis=0))
                            elif a.ndim == 1:
                                per_class.append(a)
                        mean_shap = np.mean(per_class, axis=0)
                    else:
                        a = np.abs(np.array(shap_values))
                        while a.ndim > 1:
                            a = a.mean(axis=0)
                        mean_shap = a

                    mean_shap = np.array(mean_shap).flatten()

                    shap_df = pd.DataFrame({
                        'Feature': engine.FEATURE_COLS,
                        'Mean |SHAP Value|': mean_shap[:len(engine.FEATURE_COLS)]
                    }).sort_values('Mean |SHAP Value|', ascending=True)

                    fig = go.Figure(go.Bar(
                        x=shap_df['Mean |SHAP Value|'],
                        y=shap_df['Feature'],
                        orientation='h',
                        marker_color='#10B981',
                        text=shap_df['Mean |SHAP Value|'].apply(lambda v: f'{v:.4f}'),
                        textposition='outside'
                    ))
                    fig.update_layout(
                        title='Mean |SHAP Value| — Feature Impact on Predictions',
                        xaxis_title='Mean |SHAP Value|',
                        height=400,
                        template='plotly_dark',
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(l=0, r=80, t=40, b=40)
                    )
                    st.plotly_chart(fig, width="stretch")
            except Exception as e:
                st.info(f"SHAP visualization: {e}")


def page_crop_predictor(engine):
    st.markdown("# 🔬 Crop Predictor")
    st.markdown("Enter soil parameters to get AI-powered crop recommendations with explainability")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 🧪 Soil & Climate Parameters")

        subcol1, subcol2 = st.columns(2)
        with subcol1:
            nitrogen = st.slider("Nitrogen (N) mg/kg", 0, 140, 50, help="Nitrogen content in soil")
            phosphorus = st.slider("Phosphorus (P) mg/kg", 5, 145, 55, help="Phosphorus content in soil")
            potassium = st.slider("Potassium (K) mg/kg", 5, 210, 45, help="Potassium content in soil")
            ph = st.slider("Soil pH", 3.5, 9.5, 6.5, 0.1, help="Soil acidity/alkalinity")

        with subcol2:
            temperature = st.slider("Temperature (°C)", 8.0, 44.0, 25.0, 0.5, help="Average temperature")
            humidity = st.slider("Humidity (%)", 10.0, 100.0, 70.0, 1.0, help="Relative humidity")
            rainfall = st.slider("Rainfall (mm)", 10.0, 300.0, 100.0, 5.0, help="Average rainfall")

        # Quick presets
        st.markdown("#### Quick Presets")
        preset_col1, preset_col2, preset_col3 = st.columns(3)
        preset = None
        with preset_col1:
            if st.button("🌾 Rice Belt", width="stretch"):
                preset = {'N': 80, 'P': 48, 'K': 40, 'temperature': 23.5, 'humidity': 82.0, 'ph': 6.5, 'rainfall': 230.0}
        with preset_col2:
            if st.button("☕ Coffee Zone", width="stretch"):
                preset = {'N': 100, 'P': 22, 'K': 30, 'temperature': 25.5, 'humidity': 58.0, 'ph': 6.5, 'rainfall': 160.0}
        with preset_col3:
            if st.button("🍌 Banana Region", width="stretch"):
                preset = {'N': 100, 'P': 82, 'K': 50, 'temperature': 27.0, 'humidity': 80.0, 'ph': 6.0, 'rainfall': 105.0}

        if preset:
            st.info("Preset loaded! Adjust the sliders above to match, or click Predict.")

        predict_btn = st.button("🔮 Predict Best Crop", type="primary", width="stretch")

    with col2:
        if predict_btn or preset:
            params = preset if preset else {
                'N': nitrogen, 'P': phosphorus, 'K': potassium,
                'temperature': temperature, 'humidity': humidity,
                'ph': ph, 'rainfall': rainfall
            }

            result = engine.predict_crop(params)

            st.success(f"### 🌱 Recommended Crop: **{result['crop'].upper()}**")

            # Confidence / probabilities
            if result['probabilities'] is not None:
                proba = result['probabilities']
                top_indices = np.argsort(proba)[-5:][::-1]
                top_crops = engine.label_encoder.inverse_transform(top_indices)
                top_probs = proba[top_indices]

                st.markdown("#### Top 5 Crop Predictions")
                fig = go.Figure(go.Bar(
                    x=top_probs,
                    y=[c.title() for c in top_crops],
                    orientation='h',
                    marker_color=['#10B981'] + ['#6366F1'] * 4,
                    text=[f'{p:.1%}' for p in top_probs],
                    textposition='outside'
                ))
                fig.update_layout(
                    height=300,
                    xaxis_title='Confidence',
                    yaxis=dict(autorange='reversed'),
                    margin=dict(l=0, r=80, t=10, b=30),
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, width="stretch")

            # Input summary radar
            st.markdown("#### Your Soil Profile")
            feature_names = ['N', 'P', 'K', 'Temp', 'Humidity', 'pH', 'Rainfall']
            max_vals = [140, 145, 210, 44, 100, 9.5, 300]
            input_vals = [params[f] for f in engine.FEATURE_COLS]
            norm_vals = [v / m for v, m in zip(input_vals, max_vals)]

            fig = go.Figure(go.Scatterpolar(
                r=norm_vals + [norm_vals[0]],
                theta=feature_names + [feature_names[0]],
                fill='toself',
                fillcolor='rgba(16, 185, 129, 0.2)',
                line=dict(color='#10B981')
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=400,
                margin=dict(l=60, r=60, t=20, b=20),
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("👈 Adjust parameters and click **Predict** to get a recommendation.")


def page_disease_detector(detector):
    st.markdown("# 🍃 Disease Detector")
    st.markdown("Upload a plant leaf image for AI-powered disease diagnosis with Grad-CAM explainability")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 📷 Upload Leaf Image")

        uploaded_file = st.file_uploader(
            "Choose a plant leaf image",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Supported crops: Tomato, Potato, Pepper (Bell)"
        )

        if uploaded_file and HAS_PIL:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Leaf Image", width="stretch")

            if st.button("🔍 Analyze Disease", type="primary", width="stretch"):
                with st.spinner("Analyzing leaf..."):
                    result = detector.predict(image)

                st.session_state['disease_result'] = result
                st.session_state['disease_image'] = image

        # Disease reference
        st.markdown("### 📖 Disease Reference Guide")
        crop_filter = st.selectbox("Filter by crop", ['All', 'Tomato', 'Potato', 'Pepper (Bell)'])
        for cls, info in DISEASE_INFO.items():
            if crop_filter != 'All' and info['crop'] != crop_filter:
                continue
            severity = info['severity'].lower()
            if severity == 'none':
                severity = 'healthy'
            with st.expander(f"{'🟢' if severity == 'healthy' else '🟡' if severity == 'medium' else '🔴'} {info['crop']} — {info['disease']}"):
                st.write(info['description'])
                if info['severity'] != 'None':
                    st.write("**Treatment:**")
                    for t in info['treatment']:
                        st.write(f"- {t}")

    with col2:
        result = st.session_state.get('disease_result')
        image = st.session_state.get('disease_image')

        if result:
            info = result['disease_info']
            severity = info.get('severity', 'Medium').lower()

            # Use st.success/warning/error based on severity
            if severity == 'none' or severity == 'healthy':
                st.success(f"**✓ Healthy**  \n{info.get('disease', 'Unknown')} - Confidence: {result['confidence']:.1%}")
            elif severity == 'medium':
                st.warning(f"**⚠ Medium Severity**  \n{info.get('disease', 'Unknown')} - Confidence: {result['confidence']:.1%}")
            else:
                st.error(f"**✗ High Severity**  \n{info.get('disease', 'Unknown')} - Confidence: {result['confidence']:.1%}")

            st.markdown("#### Crop & Disease Info")
            st.caption(f"**Crop:** {info.get('crop', 'Unknown')} | **Severity:** {info.get('severity', 'Unknown')}")

            st.markdown("#### Description")
            st.write(info.get('description', ''))

            if info.get('severity', 'None') != 'None':
                st.markdown("#### 💊 Recommended Treatment")
                for i, treatment in enumerate(info.get('treatment', []), 1):
                    st.write(f"**{i}.** {treatment}")

            # Top-3 predictions
            st.markdown("#### Top 3 Predictions")
            for pred in result['top_3']:
                cls_name = pred['class'].replace('_', ' ').replace('  ', ' — ')
                conf = pred['confidence']
                st.progress(conf, text=f"{cls_name}: {conf:.1%}")

            # Grad-CAM
            st.markdown("#### 🔥 Grad-CAM Visualization")
            st.caption("Heatmap showing which regions of the leaf the AI focused on")
            heatmap = detector.compute_gradcam(image)
            if heatmap is not None:
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                fig.patch.set_facecolor('#0E1117')

                # Original - ensure RGB conversion for RGBA images
                img_rgb = image.convert('RGB')
                axes[0].imshow(img_rgb.resize((224, 224)))
                axes[0].set_title('Original Image', fontsize=12, color='white')
                axes[0].axis('off')
                axes[0].set_facecolor('#1C1F26')

                # Heatmap
                import cv2
                heatmap_resized = cv2.resize(heatmap, (224, 224)) if hasattr(cv2, 'resize') else \
                    np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((224, 224))) / 255.0
                axes[1].imshow(heatmap_resized, cmap='hot')
                axes[1].set_title('Grad-CAM Heatmap', fontsize=12, color='white')
                axes[1].axis('off')
                axes[1].set_facecolor('#1C1F26')

                # Overlay
                img_array = np.array(img_rgb.resize((224, 224))) / 255.0
                if isinstance(heatmap_resized, np.ndarray) and heatmap_resized.ndim == 2:
                    colored_heatmap = plt.cm.hot(heatmap_resized)[:, :, :3]
                    overlay = img_array[:, :, :3] * 0.6 + colored_heatmap * 0.4
                    overlay = np.clip(overlay, 0, 1)
                    axes[2].imshow(overlay)
                else:
                    axes[2].imshow(img_array)
                axes[2].set_title('Overlay (Focus Regions)', fontsize=12, color='white')
                axes[2].axis('off')
                axes[2].set_facecolor('#1C1F26')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
        else:
            st.info("👈 Upload a leaf image to get started. Our AI will identify the disease and suggest treatment.")


def page_insights_dashboard(engine):
    st.markdown("# 📈 Insights Dashboard")
    st.markdown("Advanced analytics and statistical insights from the crop recommendation analysis")

    df = engine.df

    tab1, tab2, tab3 = st.tabs(["🌡️ Climate Analysis", "🧪 Nutrient Clusters", "📊 Advanced Stats"])

    with tab1:
        st.markdown("#### Temperature vs Humidity by Crop")
        fig = px.scatter(
            df, x='temperature', y='humidity', color='label',
            size='rainfall', hover_data=['N', 'P', 'K', 'ph'],
            title='Climate Conditions for Each Crop',
            color_discrete_sequence=px.colors.qualitative.Plotly,
            opacity=0.6
        )
        fig.update_layout(
            height=600,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Rainfall Distribution by Crop")
        fig = px.violin(
            df, x='label', y='rainfall', color='label',
            box=True, points='outliers',
            title='Rainfall Requirements by Crop',
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(
            height=500, showlegend=False, xaxis_tickangle=45,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

    with tab2:
        st.markdown("#### 3D Nutrient Space Visualization")
        fig = px.scatter_3d(
            df.sample(500, random_state=42),
            x='N', y='P', z='K',
            color='label',
            title='Crops in N-P-K Nutrient Space',
            color_discrete_sequence=px.colors.qualitative.Plotly,
            opacity=0.7,
            height=600
        )
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### pH vs Nutrient Levels")
        col1, col2 = st.columns(2)
        with col1:
            fig = px.scatter(
                df, x='ph', y='N', color='label',
                title='pH vs Nitrogen',
                color_discrete_sequence=px.colors.qualitative.Plotly,
                opacity=0.5
            )
            fig.update_layout(
                height=400,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")
        with col2:
            fig = px.scatter(
                df, x='ph', y='K', color='label',
                title='pH vs Potassium',
                color_discrete_sequence=px.colors.qualitative.Plotly,
                opacity=0.5
            )
            fig.update_layout(
                height=400,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width="stretch")

    with tab3:
        st.markdown("#### Feature Distribution Summary")
        for feat in engine.FEATURE_COLS:
            col1, col2 = st.columns([3, 1])
            with col1:
                fig = px.histogram(
                    df, x=feat, nbins=40,
                    title=f'{feat} Distribution',
                    color_discrete_sequence=['#10B981']
                )
                fig.update_layout(
                    height=250, margin=dict(l=0, r=0, t=30, b=0),
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, width="stretch")
            with col2:
                st.metric("Mean", f"{df[feat].mean():.2f}")
                st.metric("Std", f"{df[feat].std():.2f}")
                st.metric("Skew", f"{df[feat].skew():.2f}")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    page = render_sidebar()

    # Load models
    engine = load_crop_engine()
    detector = load_disease_detector()

    if "🏠 Home" in page:
        page_home()
    elif "📊 Data Explorer" in page:
        page_data_explorer(engine)
    elif "🤖 Model Arena" in page:
        page_model_arena(engine)
    elif "🔬 Crop Predictor" in page:
        page_crop_predictor(engine)
    elif "🍃 Disease Detector" in page:
        page_disease_detector(detector)
    elif "📈 Insights Dashboard" in page:
        page_insights_dashboard(engine)


if __name__ == "__main__":
    main()
