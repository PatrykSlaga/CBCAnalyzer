import traceback

import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from sklearn.metrics import accuracy_score, classification_report, f1_score

from gui_build_data import CBCAnemiaApp
from training_logic import (
    TrainingArtifacts,
    TrainingLogic,
    DATASET_COLUMNS,
    CLINICAL_THRESHOLDS,
    RISK_CONDITIONS,
)


class ExtendedCBCAnemiaApp(CBCAnemiaApp):
    def train_model(self):
        try:
            if self.training_df is None:
                raise ValueError("Najpierw wczytaj CSV treningowy.")

            test_size = float(self.test_size_var.get())
            if not (0.1 <= test_size <= 0.5):
                raise ValueError("Test size powinien być w zakresie 0.1 - 0.5.")

            random_state = int(self.random_state_var.get())

            current_thresholds = {
                k: float(v.get().replace(",", "."))
                for k, v in self.threshold_vars.items()
            }

            self.set_status("Przygotowywanie danych treningowych...")

            cleaned_df, X, y, prep_info = TrainingLogic.prepare_training_dataset(
                self.training_df.copy(),
                thresholds=current_thresholds,
            )

            if X.shape[1] == 0:
                raise ValueError("Brak cech wejściowych po przygotowaniu danych.")

            for col in y.columns:
                if y[col].nunique() < 2:
                    self.set_status(f"Ostrzeżenie: {col} ma tylko jedną klasę")

            self.set_status("Trwa trening modelu...")

            model, X_train, X_test, y_train, y_test, y_pred = TrainingLogic.train_model(
                X,
                y,
                test_size,
                random_state,
            )

            metrics = TrainingLogic.compute_metrics(
                y_test,
                y_pred,
                X,
                y,
                cleaned_df,
                prep_info,
                current_thresholds,
            )

            report_lines = []
            for i, target in enumerate(y_test.columns):
                report_lines.append(f"\n{target.upper().replace('_', ' ')}:")
                report_lines.append(
                    classification_report(
                        y_test[target],
                        y_pred[:, i],
                        zero_division=0,
                    )
                )

            report_text = TrainingLogic.format_report(
                metrics=metrics,
                feature_columns=list(X.columns),
                thresholds=current_thresholds,
            )

            report_text += "\n\n4. SZCZEGÓŁOWE RAPORTY KLASYFIKACJI:\n"
            report_text += "-" * 40
            report_text += "\n".join(report_lines)

            self.artifacts = TrainingArtifacts(
                model=model,
                feature_columns=list(X.columns),
                target_columns=list(y.columns),
                report_text=report_text,
                metrics=metrics,
                thresholds=current_thresholds,
            )

            self.write_results(report_text)
            self.set_status("Model został wytrenowany")

            successful_conditions = []
            failed_conditions = []

            for condition, cond_metrics in metrics.items():
                if condition != "global" and cond_metrics["f1"] > 0.5:
                    successful_conditions.append(condition)
                elif condition != "global":
                    failed_conditions.append(condition)

            summary = (
                f"Pomyślnie wytrenowano modele dla "
                f"{len(successful_conditions)}/{len(RISK_CONDITIONS)} schorzeń.\n\n"
            )

            if successful_conditions:
                summary += "Udane modele:\n" + "\n".join(
                    [f"  - {cond}" for cond in successful_conditions]
                )

            if failed_conditions:
                summary += "\n\nModele z niską skutecznością:\n" + "\n".join(
                    [f"  - {cond}" for cond in failed_conditions]
                )

            messagebox.showinfo(
                "Gotowe",
                summary
                + f"\n\nStatystyki czyszczenia:\n"
                f"- Usunięto puste wiersze: {prep_info['dropped_all_empty_rows']}\n"
                f"- Usunięto wiersze z brakami: {prep_info['dropped_missing_rows']}",
            )

        except Exception as exc:
            self.set_status("Błąd treningu")
            messagebox.showerror(
                "Błąd treningu",
                f"Nie udało się wytrenować modelu.\n\n{exc}\n\n"
                f"Szczegóły:\n{traceback.format_exc(limit=1)}",
            )

    def predict_file(self):
        if not self.artifacts or self.prediction_df is None:
            messagebox.showwarning(
                "Brak modelu",
                "Najpierw wytrenuj lub wczytaj model.",
            )
            return

        try:
            result_df, X_pred = TrainingLogic.prepare_prediction_dataset(
                self.prediction_df.copy(),
                self.artifacts.feature_columns,
            )

            predictions = self.artifacts.model.predict(X_pred)
            probabilities = self.artifacts.model.predict_proba(X_pred)

            for i, target in enumerate(self.artifacts.target_columns):
                result_df[f"ML_Prediction_{target}"] = predictions[:, i]
                result_df[f"ML_Probability_{target}"] = [
                    self._get_positive_class_probability(probabilities, i, row_idx)
                    for row_idx in range(len(result_df))
                ]

            result_df = TrainingLogic.apply_rule_based_detection(
                result_df,
                self.artifacts.thresholds,
            )

            save_path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv")],
                initialfile="predictions.csv",
            )

            if save_path:
                result_df.to_csv(save_path, index=False)
                self.set_status("Predykcja zakończona")
                messagebox.showinfo(
                    "Sukces",
                    f"Predykcja zakończona dla "
                    f"{len(self.artifacts.target_columns)} schorzeń.\n"
                    f"Wyniki zapisano do pliku.",
                )

        except Exception as exc:
            self.set_status("Błąd predykcji")
            messagebox.showerror(
                "Błąd",
                f"Nie udało się wykonać predykcji.\n\n{exc}",
            )

    def _get_positive_class_probability(
        self,
        probabilities,
        target_index: int,
        row_index: int = 0,
    ) -> float:
        proba = probabilities[target_index]

        try:
            classifier = self.artifacts.model.named_steps["classifier"]
            classes = list(classifier.estimators_[target_index].classes_)
            if 1 in classes:
                positive_col = classes.index(1)
                return float(proba[row_index, positive_col])
        except Exception:
            pass

        return 0.0

    def _get_current_thresholds_from_ui(self) -> dict[str, float]:
        thresholds = {}

        for key, var in self.threshold_vars.items():
            raw_value = var.get().strip().replace(",", ".")
            thresholds[key] = float(raw_value)

        return thresholds

    def _read_single_patient_values(self) -> pd.DataFrame:
        values = {}
        missing_fields = []
        invalid_fields = []

        for col, var in self.manual_input_vars.items():
            raw_value = var.get().strip().replace(",", ".")

            if raw_value == "":
                missing_fields.append(col)
                continue

            try:
                values[col] = float(raw_value)
            except ValueError:
                invalid_fields.append(col)

        if missing_fields:
            raise ValueError(
                "Uzupełnij wszystkie parametry: " + ", ".join(missing_fields)
            )

        if invalid_fields:
            raise ValueError(
                "Niepoprawne wartości liczbowe w polach: "
                + ", ".join(invalid_fields)
            )

        return pd.DataFrame([values], columns=DATASET_COLUMNS)

    def predict_single_patient(self):
        try:
            input_df = self._read_single_patient_values()
            current_thresholds = self._get_current_thresholds_from_ui()

            lines = [
                "ANALIZA POJEDYNCZEGO PACJENTA",
                "=" * 45,
                "",
                "Wprowadzone dane:",
                input_df.to_string(index=False),
                "",
            ]

            if self.artifacts is not None:
                result_df, X_pred = TrainingLogic.prepare_prediction_dataset(
                    input_df.copy(),
                    self.artifacts.feature_columns,
                )

                predictions = self.artifacts.model.predict(X_pred)
                probabilities = self.artifacts.model.predict_proba(X_pred)

                lines.extend(
                    [
                        "Wynik modelu ML:",
                        "-" * 45,
                    ]
                )

                for i, target in enumerate(self.artifacts.target_columns):
                    pred_value = int(predictions[0, i])
                    probability = self._get_positive_class_probability(
                        probabilities,
                        i,
                    )

                    description = RISK_CONDITIONS.get(target, {}).get(
                        "description",
                        target,
                    )

                    status = "WYKRYTO RYZYKO" if pred_value == 1 else "brak ryzyka"

                    lines.append(
                        f"{description}: {status} | "
                        f"prawdopodobieństwo: {probability:.2%}"
                    )
            else:
                lines.extend(
                    [
                        "Wynik modelu ML:",
                        "-" * 45,
                        "Brak wytrenowanego lub wczytanego modelu. "
                        "Pokazuję tylko analizę regułową.",
                    ]
                )

            rule_df = TrainingLogic.apply_rule_based_detection(
                input_df.copy(),
                current_thresholds,
            )

            lines.extend(
                [
                    "",
                    "Wynik reguł klinicznych:",
                    "-" * 45,
                ]
            )

            for risk_name, condition in RISK_CONDITIONS.items():
                rule_value = int(rule_df[f"rule_{risk_name}"].iloc[0])
                description = condition["description"]
                status = "WYKRYTO RYZYKO" if rule_value == 1 else "brak ryzyka"

                lines.append(f"{description}: {status}")

            lines.extend(
                [
                    "",
                    "UWAGA: Wynik ma charakter analityczny i nie zastępuje diagnozy lekarskiej.",
                ]
            )

            result_text = "\n".join(lines)

            self.write_single_prediction(result_text)
            self.write_results(result_text)
            self.set_status("Wykonano analizę pojedynczego pacjenta")

        except Exception as exc:
            self.set_status("Błąd analizy pojedynczego pacjenta")
            messagebox.showerror(
                "Błąd",
                f"Nie udało się przeanalizować danych.\n\n{exc}",
            )

    def clear_single_input(self):
        for var in self.manual_input_vars.values():
            var.set("")

        self.write_single_prediction("")
        self.set_status("Wyczyszczono formularz pojedynczego pacjenta")

    def fill_example_single_input(self):
        example_values = {
            "WBC": 7.2,
            "LY%": 30.0,
            "MO%": 7.0,
            "NE%": 60.0,
            "EO%": 2.0,
            "BA%": 1.0,
            "LY#": 2.1,
            "MO#": 0.5,
            "NE#": 4.2,
            "EO#": 0.15,
            "BA#": 0.05,
            "RBC": 4.7,
            "HGB": 14.2,
            "HCT": 42.0,
            "MCV": 89.0,
            "MCHC": 34.0,
            "MCH": 30.0,
            "RDW": 13.0,
            "PLT": 250.0,
            "MPV": 9.5,
        }

        for col, value in example_values.items():
            if col in self.manual_input_vars:
                self.manual_input_vars[col].set(str(value))

        self.set_status("Wypełniono formularz przykładowymi danymi")

    def save_model(self):
        try:
            if self.artifacts is None:
                raise ValueError("Najpierw wytrenuj model.")

            path = filedialog.asksaveasfilename(
                title="Zapisz model",
                defaultextension=".joblib",
                filetypes=[("JOBLIB", "*.joblib")],
                initialfile="multi_risk_model.joblib",
            )

            if not path:
                return

            payload = {
                "model": self.artifacts.model,
                "feature_columns": self.artifacts.feature_columns,
                "target_columns": self.artifacts.target_columns,
                "report_text": self.artifacts.report_text,
                "metrics": self.artifacts.metrics,
                "thresholds": self.artifacts.thresholds,
            }

            joblib.dump(payload, path)

            self.set_status("Zapisano model")
            messagebox.showinfo("Gotowe", f"Model zapisano do pliku:\n{path}")

        except Exception as exc:
            self.set_status("Błąd zapisu modelu")
            messagebox.showerror(
                "Błąd",
                f"Nie udało się zapisać modelu.\n\n{exc}",
            )

    def load_model(self):
        try:
            path = filedialog.askopenfilename(
                title="Wczytaj model",
                filetypes=[("JOBLIB", "*.joblib")],
            )

            if not path:
                return

            payload = joblib.load(path)

            self.artifacts = TrainingArtifacts(
                model=payload["model"],
                feature_columns=payload["feature_columns"],
                target_columns=payload.get(
                    "target_columns",
                    list(RISK_CONDITIONS.keys()),
                ),
                report_text=payload.get("report_text", "Brak raportu."),
                metrics=payload.get("metrics", {}),
                thresholds=payload.get("thresholds", CLINICAL_THRESHOLDS),
            )

            for key, value in self.artifacts.thresholds.items():
                if key in self.threshold_vars:
                    self.threshold_vars[key].set(str(value))

            self.write_results(self.artifacts.report_text)

            self.set_status("Wczytano model")
            messagebox.showinfo(
                "Gotowe",
                f"Wczytano model z pliku:\n{path}\n\n"
                f"Model obsługuje {len(self.artifacts.target_columns)} schorzeń.",
            )

        except Exception as exc:
            self.set_status("Błąd wczytywania modelu")
            messagebox.showerror(
                "Błąd",
                f"Nie udało się wczytać modelu.\n\n{exc}",
            )

    def save_report(self):
        try:
            if self.artifacts is None:
                raise ValueError("Najpierw wytrenuj lub wczytaj model.")

            path = filedialog.asksaveasfilename(
                title="Zapisz raport tekstowy",
                defaultextension=".txt",
                filetypes=[("TXT", "*.txt")],
                initialfile="multi_risk_report.txt",
            )

            if not path:
                return

            with open(path, "w", encoding="utf-8") as f:
                f.write(self.artifacts.report_text)

            self.set_status("Zapisano raport")
            messagebox.showinfo("Gotowe", f"Raport zapisano do pliku:\n{path}")

        except Exception as exc:
            self.set_status("Błąd zapisu raportu")
            messagebox.showerror(
                "Błąd",
                f"Nie udało się zapisać raportu.\n\n{exc}",
            )

    def evaluate_model(self):
        if not self.artifacts or self.training_df is None:
            messagebox.showwarning(
                "Brak modelu",
                "Najpierw wytrenuj model.",
            )
            return

        try:
            cleaned_df, X, y, prep_info = TrainingLogic.prepare_training_dataset(
                self.training_df.copy(),
                thresholds=self.artifacts.thresholds,
            )

            predictions = self.artifacts.model.predict(X)

            eval_report = []

            for i, target in enumerate(y.columns):
                y_true = y[target]
                y_pred = predictions[:, i]

                eval_report.append(f"\n{target.upper().replace('_', ' ')}:")
                eval_report.append(f"  Accuracy: {accuracy_score(y_true, y_pred):.4f}")
                eval_report.append(
                    f"  F1-Score: {f1_score(y_true, y_pred, zero_division=0):.4f}"
                )
                eval_report.append(
                    classification_report(
                        y_true,
                        y_pred,
                        zero_division=0,
                    )
                )

            result_text = "EWALUACJA MODELU NA DANYCH TRENINGOWYCH\n"
            result_text += "=" * 50
            result_text += "\n".join(eval_report)

            eval_window = tk.Toplevel(self.root)
            eval_window.title("Wyniki ewaluacji modelu")
            eval_window.geometry("800x600")

            text_widget = tk.Text(eval_window, wrap="word")
            text_widget.pack(fill="both", expand=True)

            scrollbar = ttk.Scrollbar(text_widget)
            scrollbar.pack(side="right", fill="y")

            text_widget.config(yscrollcommand=scrollbar.set)
            scrollbar.config(command=text_widget.yview)

            text_widget.insert("1.0", result_text)
            text_widget.config(state="disabled")

        except Exception as exc:
            messagebox.showerror(
                "Błąd ewaluacji",
                f"Nie udało się ewaluować modelu.\n\n{exc}",
            )


def main():
    root = tk.Tk()

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    app = ExtendedCBCAnemiaApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()