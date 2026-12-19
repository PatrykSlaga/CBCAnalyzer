import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
from typing import Optional

from training_logic import TrainingArtifacts, DATASET_COLUMNS, CLINICAL_THRESHOLDS


class CBCAnemiaApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CBC Analyzer - analiza parametrów morfologii krwi")
        self.root.geometry("1180x820")
        self.root.minsize(1040, 720)

        # === Data storage ===
        self.training_df: Optional[pd.DataFrame] = None
        self.prediction_df: Optional[pd.DataFrame] = None
        self.training_path: Optional[str] = None
        self.prediction_path: Optional[str] = None
        self.artifacts: Optional[TrainingArtifacts] = None

        # === Tkinter variables ===
        self.training_file_var = tk.StringVar(value="Nie wybrano pliku treningowego")
        self.prediction_file_var = tk.StringVar(value="Nie wybrano pliku do predykcji")
        self.status_var = tk.StringVar(value="Gotowe")
        self.test_size_var = tk.StringVar(value="0.2")
        self.random_state_var = tk.StringVar(value="42")

        # === Single-patient manual input ===
        self.manual_input_vars: dict[str, tk.StringVar] = {
            col: tk.StringVar(value="") for col in DATASET_COLUMNS
        }

        # === Dynamic clinical thresholds from CLINICAL_THRESHOLDS ===
        self.threshold_vars: dict[str, tk.StringVar] = {
            key: tk.StringVar(value=str(value)) for key, value in CLINICAL_THRESHOLDS.items()
        }

        self.risk_variables = [
            "risk_anemia_general",
            "risk_infection_or_inflammation",
            "risk_thrombocytopenia",
            "risk_thrombocytosis",
            "risk_dehydration_hemoconcentration",
            "risk_erythrocytosis_polycythemia",
            "risk_metabolic_disorder_proxy",
            "risk_iron_deficiency_anemia",
            "risk_macrocytic_anemia_B12_folate",
        ]
        self.last_risk_counts: dict[str, int] = {var: 0 for var in self.risk_variables}

        self._configure_styles()
        self._build_ui()

    def _configure_styles(self):
        """Configure the visual theme of the Tkinter/ttk interface."""
        self.colors = {
            "bg": "#F4F8FB",
            "card": "#FFFFFF",
            "primary": "#1F4E79",
            "primary_dark": "#173B5C",
            "accent": "#2A9D8F",
            "accent_dark": "#21867A",
            "muted": "#6B7280",
            "text": "#1F2933",
            "border": "#D7E3EF",
            "input": "#FFFFFF",
            "soft_blue": "#EAF2F8",
        }

        self.root.configure(bg=self.colors["bg"])
        self.root.option_add("*Font", "Arial 10")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=self.colors["bg"])
        style.configure("Card.TFrame", background=self.colors["card"])
        style.configure("Header.TFrame", background=self.colors["primary"])
        style.configure("Status.TFrame", background=self.colors["soft_blue"])

        style.configure(
            "TLabel",
            background=self.colors["bg"],
            foreground=self.colors["text"],
            font=("Arial", 10),
        )
        style.configure(
            "Muted.TLabel",
            background=self.colors["bg"],
            foreground=self.colors["muted"],
            font=("Arial", 9),
        )
        style.configure(
            "Card.TLabel",
            background=self.colors["card"],
            foreground=self.colors["text"],
            font=("Arial", 10),
        )
        style.configure(
            "CardMuted.TLabel",
            background=self.colors["card"],
            foreground=self.colors["muted"],
            font=("Arial", 9),
        )
        style.configure(
            "Status.TLabel",
            background=self.colors["soft_blue"],
            foreground=self.colors["primary"],
            font=("Arial", 9, "bold"),
        )

        style.configure(
            "TLabelframe",
            background=self.colors["card"],
            relief="solid",
            padding=14,
        )
        style.configure(
            "TLabelframe.Label",
            background=self.colors["bg"],
            foreground=self.colors["primary"],
            font=("Arial", 11, "bold"),
        )

        style.configure(
            "TButton",
            font=("Arial", 10),
            padding=(12, 7),
            background="#E5EEF6",
            foreground=self.colors["text"],
            borderwidth=1,
        )
        style.map(
            "TButton",
            background=[("active", "#D6E5F2"), ("pressed", "#C6D9E8")],
        )

        style.configure(
            "Primary.TButton",
            background=self.colors["primary"],
            foreground="white",
            font=("Arial", 10, "bold"),
            padding=(14, 8),
        )
        style.map(
            "Primary.TButton",
            background=[("active", self.colors["primary_dark"]), ("pressed", "#102A43")],
            foreground=[("active", "white"), ("pressed", "white")],
        )

        style.configure(
            "Accent.TButton",
            background=self.colors["accent"],
            foreground="white",
            font=("Arial", 10, "bold"),
            padding=(14, 8),
        )
        style.map(
            "Accent.TButton",
            background=[("active", self.colors["accent_dark"]), ("pressed", "#17665D")],
            foreground=[("active", "white"), ("pressed", "white")],
        )

        style.configure(
            "TEntry",
            fieldbackground=self.colors["input"],
            foreground=self.colors["text"],
            padding=5,
        )

        style.configure(
            "TNotebook",
            background=self.colors["bg"],
            borderwidth=0,
            tabmargins=(6, 8, 6, 0),
        )
        style.configure(
            "TNotebook.Tab",
            background="#DCEAF5",
            foreground=self.colors["primary"],
            font=("Arial", 10, "bold"),
            padding=(18, 9),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.colors["card"]), ("active", "#ECF4FB")],
            foreground=[("selected", self.colors["text"]), ("active", self.colors["primary_dark"])],
        )

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = tk.Frame(self.root, bg=self.colors["primary"], padx=24, pady=16)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        title = tk.Label(
            header,
            text="CBC Analyzer",
            bg=self.colors["primary"],
            fg="white",
            font=("Arial", 22, "bold"),
        )
        title.grid(row=0, column=0, sticky="w")

        subtitle = tk.Label(
            header,
            text="System wspierający analizę parametrów morfologii krwi i klasyfikację ryzyk na podstawie CBC",
            bg=self.colors["primary"],
            fg="#DDEAF6",
            font=("Arial", 10),
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(4, 0))

        content = ttk.Frame(self.root, padding=(18, 14, 18, 8))
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)

        self.notebook = ttk.Notebook(content)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        training_tab = ttk.Frame(self.notebook, padding=16)
        csv_tab = ttk.Frame(self.notebook, padding=16)
        patient_tab = ttk.Frame(self.notebook, padding=16)
        report_tab = ttk.Frame(self.notebook, padding=16)

        self.notebook.add(training_tab, text="Trening modelu")
        self.notebook.add(csv_tab, text="Predykcja CSV")
        self.notebook.add(patient_tab, text="Analiza ręczna")
        self.notebook.add(report_tab, text="Dane i raport")

        self._build_training_tab(training_tab)
        self._build_csv_tab(csv_tab)
        self._build_patient_tab(patient_tab)
        self._build_report_tab(report_tab)

        status_bar = ttk.Frame(self.root, style="Status.TFrame", padding=(18, 8))
        status_bar.grid(row=2, column=0, sticky="ew")
        status_bar.columnconfigure(1, weight=1)

        ttk.Label(status_bar, text="Status:", style="Status.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(status_bar, textvariable=self.status_var, style="Status.TLabel").grid(
            row=0,
            column=1,
            sticky="w",
            padx=(6, 0),
        )

        self.status_var.set("Gotowe")

    def _build_training_tab(self, parent: ttk.Frame):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        data_card = ttk.LabelFrame(parent, text="Dane treningowe", padding=14)
        data_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        data_card.columnconfigure(1, weight=1)

        ttk.Button(
            data_card,
            text="Wczytaj dane treningowe",
            command=self.load_training_csv,
            style="Primary.TButton",
        ).grid(row=0, column=0, sticky="w")

        ttk.Label(
            data_card,
            textvariable=self.training_file_var,
            style="Card.TLabel",
            wraplength=820,
        ).grid(row=0, column=1, sticky="w", padx=(14, 0))

        options_card = ttk.LabelFrame(parent, text="Parametry treningu", padding=14)
        options_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))

        ttk.Label(options_card, text="Rozmiar zbioru testowego:", style="Card.TLabel").grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 8),
        )
        ttk.Entry(options_card, textvariable=self.test_size_var, width=8).grid(
            row=0,
            column=1,
            sticky="w",
        )

        ttk.Label(options_card, text="Losowość podziału:", style="Card.TLabel").grid(
            row=0,
            column=2,
            sticky="w",
            padx=(24, 8),
        )
        ttk.Entry(options_card, textvariable=self.random_state_var, width=8).grid(
            row=0,
            column=3,
            sticky="w",
        )

        ttk.Button(
            options_card,
            text="Rozpocznij trening modelu",
            command=self.train_model,
            style="Accent.TButton",
        ).grid(row=0, column=4, padx=(28, 6))

        ttk.Button(
            options_card,
            text="Zapisz model",
            command=self.save_model,
        ).grid(row=0, column=5, padx=6)

        ttk.Button(
            options_card,
            text="Wczytaj model",
            command=self.load_model,
        ).grid(row=0, column=6, padx=6)

        thresholds_card = ttk.LabelFrame(parent, text="Progi kliniczne", padding=14)
        thresholds_card.grid(row=2, column=0, sticky="nsew")
        thresholds_card.columnconfigure(0, weight=1)

        ttk.Label(
            thresholds_card,
            text="Wartości można edytować przed treningiem lub analizą pojedynczego pacjenta.",
            style="CardMuted.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        threshold_grid = ttk.Frame(thresholds_card, style="Card.TFrame")
        threshold_grid.grid(row=1, column=0, sticky="ew")

        r, c = 0, 0
        for key, var in self.threshold_vars.items():
            ttk.Label(threshold_grid, text=f"{key}:", style="Card.TLabel").grid(
                row=r,
                column=c,
                sticky="w",
                padx=(0, 6),
                pady=4,
            )
            ttk.Entry(threshold_grid, textvariable=var, width=8).grid(
                row=r,
                column=c + 1,
                sticky="w",
                padx=(0, 22),
                pady=4,
            )
            c += 2
            if c >= 8:
                c = 0
                r += 1

    def _build_csv_tab(self, parent: ttk.Frame):
        parent.columnconfigure(0, weight=1)

        prediction_card = ttk.LabelFrame(parent, text="Predykcja dla pliku CSV", padding=14)
        prediction_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        prediction_card.columnconfigure(1, weight=1)

        ttk.Button(
            prediction_card,
            text="Wczytaj CSV do predykcji",
            command=self.load_prediction_csv,
            style="Primary.TButton",
        ).grid(row=0, column=0, sticky="w")

        ttk.Label(
            prediction_card,
            textvariable=self.prediction_file_var,
            style="Card.TLabel",
            wraplength=820,
        ).grid(row=0, column=1, sticky="w", padx=(14, 0))

        button_row = ttk.Frame(prediction_card, style="Card.TFrame")
        button_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(16, 0))

        ttk.Button(
            button_row,
            text="Uruchom predykcję z CSV",
            command=self.predict_file,
            style="Accent.TButton",
        ).grid(row=0, column=0, padx=(0, 8))

        ttk.Button(
            button_row,
            text="Zapisz raport TXT",
            command=self.save_report,
        ).grid(row=0, column=1)

        hint_card = ttk.LabelFrame(parent, text="Jak używać", padding=14)
        hint_card.grid(row=1, column=0, sticky="ew")

        ttk.Label(
            hint_card,
            text=(
                "Najpierw wytrenuj model albo wczytaj zapisany plik .joblib. "
                "Następnie wybierz plik CSV z parametrami CBC i uruchom predykcję. "
                "Aplikacja zapisze wynikowy plik CSV z przewidywaniami i prawdopodobieństwami."
            ),
            style="Card.TLabel",
            wraplength=980,
            justify="left",
        ).grid(row=0, column=0, sticky="w")

    def _build_patient_tab(self, parent: ttk.Frame):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        form_card = ttk.LabelFrame(parent, text="Pojedyncze dane pacjenta", padding=14)
        form_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        form_card.columnconfigure(0, weight=1)

        ttk.Label(
            form_card,
            text="Wpisz wartości parametrów CBC. Dozwolony jest przecinek albo kropka jako separator dziesiętny.",
            style="CardMuted.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        manual_grid = ttk.Frame(form_card, style="Card.TFrame")
        manual_grid.grid(row=1, column=0, sticky="ew")

        r, c = 0, 0
        for col, var in self.manual_input_vars.items():
            ttk.Label(manual_grid, text=f"{col}:", style="Card.TLabel").grid(
                row=r,
                column=c,
                sticky="w",
                padx=(0, 5),
                pady=4,
            )
            ttk.Entry(manual_grid, textvariable=var, width=9).grid(
                row=r,
                column=c + 1,
                sticky="w",
                padx=(0, 20),
                pady=4,
            )
            c += 2
            if c >= 8:
                c = 0
                r += 1

        manual_buttons = ttk.Frame(form_card, style="Card.TFrame")
        manual_buttons.grid(row=2, column=0, sticky="w", pady=(14, 0))

        ttk.Button(
            manual_buttons,
            text="Analizuj pacjenta",
            command=self.predict_single_patient,
            style="Accent.TButton",
        ).grid(row=0, column=0, padx=(0, 8))

        ttk.Button(
            manual_buttons,
            text="Wypełnij przykładem",
            command=self.fill_example_single_input,
        ).grid(row=0, column=1, padx=8)

        ttk.Button(
            manual_buttons,
            text="Wyczyść formularz",
            command=self.clear_single_input,
        ).grid(row=0, column=2, padx=8)

        result_card = ttk.LabelFrame(parent, text="Wynik analizy pacjenta", padding=14)
        result_card.grid(row=1, column=0, sticky="nsew")
        result_card.columnconfigure(0, weight=1)
        result_card.rowconfigure(0, weight=1)

        self.single_prediction_text = self._create_text_area(result_card, height=11)
        self.single_prediction_text.grid(row=0, column=0, sticky="nsew")

    def _build_report_tab(self, parent: ttk.Frame):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        info_card = ttk.LabelFrame(parent, text="Informacje o danych", padding=14)
        info_card.grid(row=0, column=0, sticky="nsew", pady=(0, 12))
        info_card.columnconfigure(0, weight=1)
        info_card.rowconfigure(0, weight=1)

        self.data_info_text = self._create_text_area(info_card, height=8)
        self.data_info_text.grid(row=0, column=0, sticky="nsew")

        results_card = ttk.LabelFrame(parent, text="Wyniki treningu i raport", padding=14)
        results_card.grid(row=1, column=0, sticky="nsew")
        results_card.columnconfigure(0, weight=1)
        results_card.rowconfigure(0, weight=1)

        self.results_text = self._create_text_area(results_card, height=16)
        self.results_text.grid(row=0, column=0, sticky="nsew")

    def _create_text_area(self, parent, height: int = 10) -> tk.Frame:
        wrapper = ttk.Frame(parent, style="Card.TFrame")
        wrapper.columnconfigure(0, weight=1)
        wrapper.rowconfigure(0, weight=1)

        text = tk.Text(
            wrapper,
            height=height,
            wrap="word",
            state="disabled",
            bg="#FBFDFF",
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            relief="solid",
            bd=1,
            highlightthickness=1,
            highlightbackground=self.colors["border"],
            highlightcolor=self.colors["primary"],
            padx=10,
            pady=8,
            font=("Consolas", 10),
        )
        scrollbar = ttk.Scrollbar(wrapper, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)

        text.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        # Store the actual Text widget on the wrapper so existing logic can use it.
        wrapper.text_widget = text
        return wrapper

    def _get_text_widget(self, widget):
        return getattr(widget, "text_widget", widget)

    def set_status(self, text: str):
        self.status_var.set(text)
        self.root.update_idletasks()

    def write_results(self, text: str):
        text_widget = self._get_text_widget(self.results_text)
        text_widget.configure(state="normal")
        text_widget.delete("1.0", tk.END)
        text_widget.insert("1.0", text)
        text_widget.configure(state="disabled")

    def write_data_info(self, text: str):
        text_widget = self._get_text_widget(self.data_info_text)
        text_widget.configure(state="normal")
        text_widget.delete("1.0", tk.END)
        text_widget.insert("1.0", text)
        text_widget.configure(state="disabled")

    def write_single_prediction(self, text: str):
        text_widget = self._get_text_widget(self.single_prediction_text)
        text_widget.configure(state="normal")
        text_widget.delete("1.0", tk.END)
        text_widget.insert("1.0", text)
        text_widget.configure(state="disabled")

    def load_training_csv(self):
        path = filedialog.askopenfilename(
            title="Wybierz plik CSV z danymi treningowymi",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return

        try:
            df = pd.read_csv(path)
            if df.empty:
                raise ValueError("Plik CSV jest pusty.")

            self.training_df = df
            self.training_path = path
            self.training_file_var.set(path)
            self.write_data_info(self.build_dataset_info(df, source_name=path))
            self.set_status("Wczytano dane treningowe")
        except Exception as exc:
            self.set_status("Błąd wczytywania danych treningowych")
            messagebox.showerror("Błąd", f"Nie udało się wczytać pliku CSV.\n\n{exc}")

    def load_prediction_csv(self):
        path = filedialog.askopenfilename(
            title="Wybierz plik CSV do predykcji",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return

        try:
            df = pd.read_csv(path)
            if df.empty:
                raise ValueError("Plik CSV jest pusty.")

            self.prediction_df = df
            self.prediction_path = path
            self.prediction_file_var.set(path)
            self.write_data_info(self.build_dataset_info(df, source_name=path))
            self.set_status("Wczytano dane do predykcji")
        except Exception as exc:
            self.set_status("Błąd wczytywania danych do predykcji")
            messagebox.showerror("Błąd", f"Nie udało się wczytać pliku CSV.\n\n{exc}")

    @staticmethod
    def build_dataset_info(df: pd.DataFrame, source_name: str) -> str:
        lines = [
            f"Plik: {source_name}",
            f"Liczba wierszy: {len(df)}",
            f"Liczba kolumn: {len(df.columns)}",
            "",
            "Kolumny:",
            ", ".join(df.columns.astype(str).tolist()),
            "",
            "Braki danych na kolumnę:",
            df.isna().sum().to_string(),
            "",
            f"Wiersze całkowicie puste: {int(df.isna().all(axis=1).sum())}",
        ]
        return "\n".join(lines)