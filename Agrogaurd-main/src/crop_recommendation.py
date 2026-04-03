"""
AgroGuard - Crop Recommendation Module ("The Brain")
Multi-model training, evaluation, hyperparameter tuning, and SHAP explainability.
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


class CropRecommendationEngine:
    """
    Multi-model crop recommendation system with SHAP explainability.
    Trains and compares 7+ algorithms, selects the best, and provides
    interpretable predictions.
    """

    FEATURE_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    TARGET_COL = 'label'

    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.results = {}
        self.best_model_name = None
        self.best_model = None
        self.shap_explainer = None
        self._cached_shap = None

    def load_data(self, df=None):
        """Load data from CSV or DataFrame."""
        if df is not None:
            self.df = df.copy()
        elif self.data_path:
            self.df = pd.read_csv(self.data_path)
        else:
            raise ValueError("No data source provided")
        return self.df

    def get_eda_stats(self):
        """Return comprehensive EDA statistics."""
        if self.df is None:
            raise ValueError("Data not loaded")

        stats = {
            'shape': self.df.shape,
            'dtypes': self.df.dtypes.to_dict(),
            'missing': self.df.isnull().sum().to_dict(),
            'describe': self.df[self.FEATURE_COLS].describe(),
            'crop_counts': self.df[self.TARGET_COL].value_counts(),
            'correlation': self.df[self.FEATURE_COLS].corr(),
            'crop_means': self.df.groupby(self.TARGET_COL)[self.FEATURE_COLS].mean(),
        }
        return stats

    def preprocess(self, test_size=0.2, random_state=42):
        """Split and scale the data."""
        X = self.df[self.FEATURE_COLS].values
        y = self.label_encoder.fit_transform(self.df[self.TARGET_COL].values)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        return self.X_train, self.X_test, self.y_train, self.y_test

    def _get_models(self):
        """Return dict of models to train."""
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=20, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=15, min_samples_split=5, random_state=42
            ),
            'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'SVM': SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
            'Naive Bayes': GaussianNB(),
            'Logistic Regression': LogisticRegression(
                max_iter=1000, multi_class='multinomial', random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150, max_depth=8, learning_rate=0.1, random_state=42
            ),
        }

        if HAS_XGB:
            models['XGBoost'] = XGBClassifier(
                n_estimators=200, max_depth=10, learning_rate=0.1,
                random_state=42, use_label_encoder=False,
                eval_metric='mlogloss', verbosity=0
            )

        return models

    def train_all_models(self):
        """Train all models and collect evaluation metrics."""
        models = self._get_models()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for name, model in models.items():
            print(f"  Training {name}...")

            # Use scaled data for SVM, KNN, LR; raw for tree-based
            if name in ['SVM', 'KNN', 'Logistic Regression']:
                X_tr, X_te = self.X_train_scaled, self.X_test_scaled
            else:
                X_tr, X_te = self.X_train, self.X_test

            model.fit(X_tr, self.y_train)
            y_pred = model.predict(X_te)

            # Cross-validation
            cv_scores = cross_val_score(model, X_tr, self.y_train, cv=cv, scoring='accuracy')

            result = {
                'model': model,
                'accuracy': accuracy_score(self.y_test, y_pred),
                'f1_weighted': f1_score(self.y_test, y_pred, average='weighted'),
                'precision_weighted': precision_score(self.y_test, y_pred, average='weighted'),
                'recall_weighted': recall_score(self.y_test, y_pred, average='weighted'),
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(
                    self.y_test, y_pred,
                    target_names=self.label_encoder.classes_,
                    output_dict=True
                ),
                'y_pred': y_pred,
            }

            self.models[name] = model
            self.results[name] = result
            print(f"    Accuracy: {result['accuracy']:.4f} | CV: {result['cv_mean']:.4f} +/- {result['cv_std']:.4f}")

        # Select best model
        self.best_model_name = max(self.results, key=lambda k: self.results[k]['accuracy'])
        self.best_model = self.models[self.best_model_name]
        print(f"\n  Best Model: {self.best_model_name} "
              f"(Accuracy: {self.results[self.best_model_name]['accuracy']:.4f})")

        return self.results

    def get_comparison_df(self):
        """Return a DataFrame comparing all model metrics."""
        rows = []
        for name, res in self.results.items():
            rows.append({
                'Model': name,
                'Accuracy': res['accuracy'],
                'F1-Score': res['f1_weighted'],
                'Precision': res['precision_weighted'],
                'Recall': res['recall_weighted'],
                'CV Mean': res['cv_mean'],
                'CV Std': res['cv_std'],
            })
        df = pd.DataFrame(rows).sort_values('Accuracy', ascending=False).reset_index(drop=True)
        return df

    def get_feature_importance(self):
        """Get feature importance from tree-based best model."""
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            fi_df = pd.DataFrame({
                'Feature': self.FEATURE_COLS,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            return fi_df
        return None

    def compute_shap_values(self, max_samples=100):
        """Compute SHAP values for the best model. Returns cached result if available."""
        # Return cached values instantly if we have them
        if self._cached_shap is not None:
            return self._cached_shap

        if not HAS_SHAP:
            print("SHAP not available")
            return None

        if self.best_model_name in ['SVM', 'KNN', 'Logistic Regression']:
            X_bg = self.X_test_scaled[:max_samples]
        else:
            X_bg = self.X_test[:max_samples]

        try:
            if self.best_model_name in ['Random Forest', 'Decision Tree',
                                         'Gradient Boosting', 'XGBoost']:
                self.shap_explainer = shap.TreeExplainer(self.best_model)
            else:
                self.shap_explainer = shap.KernelExplainer(
                    self.best_model.predict_proba, X_bg[:50]
                )

            shap_values = self.shap_explainer.shap_values(X_bg)
            self._cached_shap = (shap_values, X_bg)
            return self._cached_shap
        except Exception as e:
            print(f"SHAP computation error: {e}")
            return None

    def predict_crop(self, soil_params):
        """
        Predict best crop for given soil parameters.
        soil_params: dict with keys N, P, K, temperature, humidity, ph, rainfall
        Returns: predicted crop name, probabilities, SHAP explanation
        """
        X = np.array([[soil_params[f] for f in self.FEATURE_COLS]])

        if self.best_model_name in ['SVM', 'KNN', 'Logistic Regression']:
            X_input = self.scaler.transform(X)
        else:
            X_input = X

        prediction = self.best_model.predict(X_input)[0]

        # Get probabilities if available
        proba = None
        if hasattr(self.best_model, 'predict_proba'):
            proba = self.best_model.predict_proba(X_input)[0]
            if hasattr(self.best_model, 'classes_'):
                prediction = self.best_model.classes_[np.argmax(proba)]
                
        crop_name = self.label_encoder.inverse_transform([prediction])[0]

        # Get SHAP values for this prediction
        shap_vals = None
        if self.shap_explainer is not None:
            try:
                shap_vals = self.shap_explainer.shap_values(X_input)
            except:
                pass

        return {
            'crop': crop_name,
            'probabilities': proba,
            'shap_values': shap_vals,
            'feature_names': self.FEATURE_COLS,
            'input_values': X[0],
        }

    def save_model(self, path):
        """Save the best model, scaler, encoder, and pre-computed SHAP cache."""
        # Pre-compute SHAP so it's instant on next load
        if self._cached_shap is None and HAS_SHAP:
            print("Pre-computing SHAP values for cache...")
            self.compute_shap_values(max_samples=100)

        artifacts = {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_cols': self.FEATURE_COLS,
            'results': self.results,
            'models': self.models,
            'results_summary': self.get_comparison_df().to_dict(),
            'cached_shap': self._cached_shap,
        }
        with open(path, 'wb') as f:
            pickle.dump(artifacts, f)
        print(f"Model saved to {path}")

    def load_model(self, path):
        """Load a previously saved model."""
        with open(path, 'rb') as f:
            artifacts = pickle.load(f)

        self.best_model = artifacts['best_model']
        self.best_model_name = artifacts['best_model_name']
        self.scaler = artifacts['scaler']
        self.label_encoder = artifacts['label_encoder']
        self.results = artifacts.get('results', {})
        self.models = artifacts.get('models', {})
        self._cached_shap = artifacts.get('cached_shap', None)

        # Set up SHAP explainer for individual predictions
        if HAS_SHAP:
            try:
                if self.best_model_name in ['Random Forest', 'Decision Tree',
                                             'Gradient Boosting', 'XGBoost']:
                    self.shap_explainer = shap.TreeExplainer(self.best_model)
            except:
                pass

        print(f"Loaded model: {self.best_model_name}")
        if self._cached_shap is not None:
            print("SHAP cache loaded — Feature Importance will render instantly")
        return artifacts
