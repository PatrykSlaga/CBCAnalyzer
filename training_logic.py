import traceback
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier

DATASET_COLUMNS = [
    "WBC", "LY%", "MO%", "NE%", "EO%", "BA%",
    "LY#", "MO#", "NE#", "EO#", "BA#",
    "RBC", "HGB", "HCT", "MCV", "MCHC", "MCH", "RDW", "PLT", "MPV",
]

# === UNIVERSAL CLINICAL THRESHOLDS ===
CLINICAL_THRESHOLDS = {
    "WBC_LOW": 4.0,
    "WBC_HIGH": 11.0,
    "PLT_LOW": 150.0,
    "PLT_HIGH": 450.0,
    "HGB_LOW": 12.0,
    "HGB_HIGH": 17.5,
    "HCT_HIGH": 52.0,
    "RBC_HIGH": 6.0,
    "MCV_LOW": 80.0,
    "MCV_HIGH": 100.0,
    "MCHC_LOW": 32.0,
    "RDW_HIGH": 14.5,
}

# Define all risk conditions with their rules
RISK_CONDITIONS = {
    "anemia_general": {
        "rule": lambda df, t: (pd.to_numeric(df["HGB"], errors="coerce") < t.get("HGB_LOW", 12.0)).astype(int),
        "description": "Anemia ogólna (niskie HGB)"
    },
    "iron_deficiency_anemia": {
        "rule": lambda df, t: ((pd.to_numeric(df["HGB"], errors="coerce") < t.get("HGB_LOW", 12.0)) & 
                              (pd.to_numeric(df["MCV"], errors="coerce") < t.get("MCV_LOW", 80)) & 
                              (pd.to_numeric(df["MCHC"], errors="coerce") < t.get("MCHC_LOW", 32))).astype(int),
        "description": "Anemia z niedoboru żelaza (IDA)"
    },
    "macrocytic_anemia": {
        "rule": lambda df, t: ((pd.to_numeric(df["HGB"], errors="coerce") < t.get("HGB_LOW", 12.0)) & 
                              (pd.to_numeric(df["MCV"], errors="coerce") > t.get("MCV_HIGH", 100))).astype(int),
        "description": "Anemia makrocytarna (B12/foliany)"
    },
    "infection_inflammation": {
        "rule": lambda df, t: ((pd.to_numeric(df["WBC"], errors="coerce") > t.get("WBC_HIGH", 11.0)) | 
                              (pd.to_numeric(df["WBC"], errors="coerce") < t.get("WBC_LOW", 4.0))).astype(int),
        "description": "Infekcja/zapalenie"
    },
    "thrombocytopenia": {
        "rule": lambda df, t: (pd.to_numeric(df["PLT"], errors="coerce") < t.get("PLT_LOW", 150)).astype(int),
        "description": "Małopłytkowość"
    },
    "thrombocytosis": {
        "rule": lambda df, t: (pd.to_numeric(df["PLT"], errors="coerce") > t.get("PLT_HIGH", 450)).astype(int),
        "description": "Nadpłytkowość"
    },
    "dehydration": {
        "rule": lambda df, t: ((pd.to_numeric(df["HCT"], errors="coerce") > t.get("HCT_HIGH", 52.0)) | 
                              (pd.to_numeric(df["HGB"], errors="coerce") > t.get("HGB_HIGH", 17.5))).astype(int),
        "description": "Odwodnienie/hemokoncentracja"
    },
    "erythrocytosis": {
        "rule": lambda df, t: ((pd.to_numeric(df["RBC"], errors="coerce") > t.get("RBC_HIGH", 6.0)) | 
                              (pd.to_numeric(df["HGB"], errors="coerce") > t.get("HGB_HIGH", 17.5))).astype(int),
        "description": "Erytrocytoza/Policycemia"
    },
    "metabolic_disorder": {
        "rule": lambda df, t: ((pd.to_numeric(df["RDW"], errors="coerce") > t.get("RDW_HIGH", 14.5)) & 
                              ((pd.to_numeric(df["WBC"], errors="coerce") > t.get("WBC_HIGH", 11.0)) | 
                               (pd.to_numeric(df["PLT"], errors="coerce") > t.get("PLT_HIGH", 450)))).astype(int),
        "description": "Zaburzenia metaboliczne (proxy)"
    }
}

@dataclass
class TrainingArtifacts:
    model: MultiOutputClassifier
    feature_columns: list[str]
    target_columns: list[str]
    report_text: str
    metrics: Dict[str, dict]
    thresholds: dict[str, float]

class TrainingLogic:
    RISK_TARGETS = list(RISK_CONDITIONS.keys())
    
    @staticmethod
    def prepare_training_dataset(df: pd.DataFrame, thresholds: dict[str, float]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
        """Prepare dataset with all risk conditions as targets"""
        missing_required = [col for col in DATASET_COLUMNS if col not in df.columns]
        if missing_required:
            raise ValueError("Brakujące kolumny: " + ", ".join(missing_required))

        df = df[DATASET_COLUMNS].copy()
        
        # Remove empty rows
        all_empty_mask = df.isna().all(axis=1)
        dropped_all_empty = int(all_empty_mask.sum())
        df = df.loc[~all_empty_mask].copy()

        # Convert all columns to numeric
        for col in DATASET_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # Remove rows with any missing values in feature columns
        missing_mask = df[DATASET_COLUMNS].isna().any(axis=1)
        dropped_missing = int(missing_mask.sum())
        df = df.loc[~missing_mask].copy()
        
        # Create target variables for each risk condition
        targets = pd.DataFrame()
        for risk_name, condition in RISK_CONDITIONS.items():
            targets[risk_name] = condition["rule"](df, thresholds)
        
        # Features are all clinical parameters
        feature_cols = DATASET_COLUMNS
        
        X = df[feature_cols].copy()
        y = targets.copy()

        prep_info = {
            "dropped_all_empty_rows": dropped_all_empty,
            "dropped_missing_rows": dropped_missing,
            "rows_after_cleaning": len(df),
            "target_distributions": {col: y[col].value_counts().to_dict() for col in y.columns}
        }
        return df, X, y, prep_info

    @staticmethod
    def prepare_prediction_dataset(df: pd.DataFrame, feature_columns: list[str]):
        """Prepare dataset for prediction"""
        result_df = df.copy()
        X_pred = df[feature_columns].copy()
        for col in feature_columns:
            if col in X_pred.columns:
                X_pred[col] = pd.to_numeric(X_pred[col], errors="coerce")
        return result_df, X_pred

    @staticmethod
    def apply_rule_based_detection(df: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
        """Universal Multi-Risk Detection Engine"""
        df = df.copy()
        
        # Apply all rule-based conditions
        for risk_name, condition in RISK_CONDITIONS.items():
            df[f"rule_{risk_name}"] = condition["rule"](df, thresholds)
        
        return df

    @staticmethod
    def train_model(X: pd.DataFrame, y: pd.DataFrame, test_size: float, random_state: int) -> Tuple[MultiOutputClassifier, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Train multi-output model for all risk conditions"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=None
        )
        
        base_classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
        model = MultiOutputClassifier(base_classifier)
        
        pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", model),
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        return pipeline, X_train, X_test, y_train, y_test, y_pred

    @staticmethod
    def compute_metrics(y_test: pd.DataFrame, y_pred: np.ndarray, X: pd.DataFrame, y: pd.DataFrame, 
                        cleaned_df: pd.DataFrame, prep_info: dict, thresholds: dict) -> Dict[str, dict]:
        """Compute metrics for each target"""
        metrics = {}
        
        for i, target in enumerate(y_test.columns):
            y_true = y_test[target]
            y_pred_target = y_pred[:, i]
            
            metrics[target] = {
                "accuracy": float(accuracy_score(y_true, y_pred_target)),
                "precision": float(precision_score(y_true, y_pred_target, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred_target, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred_target, zero_division=0)),
                "confusion_matrix": confusion_matrix(y_true, y_pred_target).tolist(),
                "target_distribution": {int(k): int(v) for k, v in y[target].value_counts().to_dict().items()},
            }
        
        metrics["global"] = {
            "rows_after_cleaning": len(cleaned_df),
            "features": X.shape[1],
            "dropped_all_empty_rows": prep_info["dropped_all_empty_rows"],
            "dropped_missing_rows": prep_info["dropped_missing_rows"],
            "thresholds": thresholds,
        }
        
        return metrics

    @staticmethod
    def format_report(metrics: Dict[str, dict], feature_columns: list[str], thresholds: dict[str, float]) -> str:
        """Generate comprehensive report"""
        lines = [
            "KOMPLEKSOWY RAPORT ANALIZY CBC (MULTI-OUTPUT ML + REGUŁY)",
            "=" * 60,
            "",
            "1. MODEL UCZENIA MASZYNOWEGO (MULTI-OUTPUT)",
            "-" * 40,
            f"Liczba wykrywanych schorzeń: {len([k for k in metrics.keys() if k != 'global'])}",
            f"Liczba cech: {metrics['global']['features']}",
            f"Liczba pacjentów po czyszczeniu: {metrics['global']['rows_after_cleaning']}",
            "",
            "Szczegółowe metryki dla każdego schorzenia:",
            ""
        ]
        
        # Add metrics for each condition
        for condition, cond_metrics in metrics.items():
            if condition != "global":
                lines.append(f"{condition.upper().replace('_', ' ')}:")
                lines.append(f"  - Accuracy: {cond_metrics['accuracy']:.4f}")
                lines.append(f"  - Precision: {cond_metrics['precision']:.4f}")
                lines.append(f"  - Recall: {cond_metrics['recall']:.4f}")
                lines.append(f"  - F1-Score: {cond_metrics['f1']:.4f}")
                lines.append(f"  - Rozkład klas: {cond_metrics['target_distribution']}")
                lines.append("")
        
        lines.extend([
            "",
            "2. SYSTEM ANALIZY WIELOCZYNNIKOWEJ (REGUŁY)",
            "-" * 40,
            "Zaimplementowane algorytmy detekcji:",
        ])
        
        # Add rule descriptions
        for condition, rule_info in RISK_CONDITIONS.items():
            lines.append(f"  [{condition[0].upper()}] {rule_info['description']}")
        
        lines.extend([
            "",
            "3. ZASTOSOWANE PROGI KLINICZNE:",
            "-" * 40,
        ])
        
        for threshold, value in thresholds.items():
            lines.append(f"  {threshold}: {value}")
        
        lines.extend([
            "",
            "",
            "UWAGA: To zestawienie ma charakter analityczny. Wyniki wymagają interpretacji lekarskiej.",
        ])
        
        return "\n".join(lines)