"""Tkinter desktop interface for local mammogram research."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from concurrent.futures import ThreadPoolExecutor

from .core import Case, PROFILES, LABELS, LLM_MODELS, EvaluationSession, run_prediction, ask_local

BG = "#F0F4F8"
NAVY = "#142D49"
INK = "#16334C"
MUTED = "#455F76"
ACCENT = "#146C8E"
CARD = "#FFFFFF"


class Application:
    def __init__(self, root, predict=run_prediction, ask=ask_local):
        self.root, self.predict, self.ask = root, predict, ask
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.session = EvaluationSession()
        self.result = None
        self.comparison = None
        self.busy = False
        self.controls = []
        self.side = tk.StringVar(value="")
        self.cc = tk.StringVar()
        self.mlo = tk.StringVar()
        self.confirm = tk.BooleanVar()
        self.profile = tk.StringVar(value="transfer")
        self.cpu = tk.BooleanVar()
        self.test_mode = tk.BooleanVar()
        self.truth = tk.StringVar()
        self.stats_profile = tk.StringVar(value="transfer")
        self.llm = tk.StringVar(value=LLM_MODELS[0])
        self.question = tk.StringVar()
        self.status = tk.StringVar(value="Ready — select at least one DICOM.")
        root.title("Mammogram Research Studio")
        root.geometry("1100x745")
        root.minsize(900, 680)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.styles()
        self.layout()
        self.refresh()

    def styles(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", font=("Arial", 11), foreground=INK, background=BG)
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=CARD)
        s.configure("TLabel", background=BG, foreground=INK)
        s.configure("Card.TLabel", background=CARD, foreground=INK)
        s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Arial", 10))
        s.configure("Heading.TLabel", background=CARD, foreground=NAVY, font=("Arial", 16, "bold"))
        s.configure("Result.TLabel", background=CARD, foreground=ACCENT, font=("Arial", 23, "bold"))
        s.configure("TButton", padding=(12, 8), font=("Arial", 11))
        s.configure("Accent.TButton", background=ACCENT, foreground="white", font=("Arial", 11, "bold"))
        s.map("Accent.TButton", background=[("disabled", "#9CB2C0"), ("active", "#10536E")],
              foreground=[("disabled", "#EEF4F8")])
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", padding=(18, 10), font=("Arial", 11, "bold"))
        s.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
        s.configure("TCheckbutton", background=CARD, foreground=INK)
        s.configure("TEntry", padding=5)
        s.configure("TCombobox", padding=5)

    def layout(self):
        header = tk.Frame(self.root, bg=NAVY, padx=24, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="Mammogram Research Studio", bg=NAVY, fg="white",
                 font=("Arial", 21, "bold")).pack(anchor="w")
        tk.Label(header, text="Local classifier • Research only — not for clinical diagnosis",
                 bg=NAVY, fg="#D2E6F3", font=("Arial", 11)).pack(anchor="w", pady=(3, 0))
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=18, pady=(12, 6))
        self.case_tab = ttk.Frame(self.tabs, padding=10)
        self.evaluation_tab = ttk.Frame(self.tabs, padding=10)
        self.assistant_tab = ttk.Frame(self.tabs, padding=10)
        for tab, name in ((self.case_tab, "Predict & test"), (self.evaluation_tab, "Session evaluation"),
                          (self.assistant_tab, "Local assistant")):
            self.tabs.add(tab, text=name)
        self.case_ui()
        self.evaluation_ui()
        self.assistant_ui()
        ttk.Label(self.root, textvariable=self.status, foreground=MUTED, font=("Arial", 10),
                  anchor="w", padding=(24, 4, 24, 10)).pack(fill="x")

    def card(self, parent):
        return ttk.Frame(parent, style="Card.TFrame", padding=18)

    def label(self, parent, text, style="Card.TLabel", **kwargs):
        return ttk.Label(parent, text=text, style=style, **kwargs)

    def combo(self, parent, var, values, width=18, changed=None):
        combo = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
        if changed:
            combo.bind("<<ComboboxSelected>>", lambda _: changed())
        return combo

    def case_ui(self):
        canvas = tk.Canvas(self.case_tab, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.case_tab, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        top = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=top, anchor="nw")
        top.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-1 if event.delta > 0 else 1, "units"))
        top.columnconfigure(0, weight=1, uniform="columns")
        top.columnconfigure(1, weight=1, uniform="columns")
        top.rowconfigure(0, weight=1)
        form = self.card(top)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        form.columnconfigure(0, weight=1)
        result = self.card(top)
        result.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        result.columnconfigure(0, weight=1)

        self.label(form, "New examination", "Heading.TLabel").grid(row=0, column=0, sticky="w")
        self.label(form, "Select one breast and one or two DICOM views.", "Muted.TLabel",
                   wraplength=390).grid(row=1, column=0, sticky="w", pady=(4, 12))
        self.label(form, "Breast side").grid(row=2, column=0, sticky="w")
        side = self.combo(form, self.side, ("L", "R"), changed=self.side_changed)
        side.grid(row=3, column=0, sticky="ew", pady=(2, 10))
        self.controls.append((side, "readonly"))

        for row, name, var in ((4, "CC view (.dcm)", self.cc), (6, "MLO view (.dcm)", self.mlo)):
            self.label(form, name).grid(row=row, column=0, sticky="w")
            line = ttk.Frame(form, style="Card.TFrame")
            line.grid(row=row + 1, column=0, sticky="ew", pady=(2, 8))
            line.columnconfigure(0, weight=1)
            entry = ttk.Entry(line, textvariable=var, state="readonly", width=18)
            entry.grid(row=0, column=0, sticky="ew")
            browse = ttk.Button(line, text="Browse", command=lambda v=var: self.browse(v))
            browse.grid(row=0, column=1, padx=(6, 0))
            remove = ttk.Button(line, text="Clear", command=lambda v=var: self.remove(v))
            remove.grid(row=0, column=2, padx=(4, 0))
            self.controls.extend(((entry, "readonly"), (browse, "normal"), (remove, "normal")))

        confirm = ttk.Checkbutton(form, text="Files are from the same breast and examination",
                                  variable=self.confirm, command=self.invalidate)
        confirm.grid(row=8, column=0, sticky="w", pady=(0, 10))
        self.controls.append((confirm, "normal"))
        self.label(form, "Model profile").grid(row=9, column=0, sticky="w")
        model = self.combo(form, self.profile, PROFILES, changed=self.invalidate)
        model.grid(row=10, column=0, sticky="ew", pady=(2, 2))
        self.label(form, "Transfer = latest; Hybrid = lighter baseline.", "Muted.TLabel",
                   wraplength=390).grid(row=11, column=0, sticky="w", pady=(0, 7))
        self.controls.append((model, "readonly"))
        for row, text, var in ((12, "Use CPU instead of CUDA", self.cpu),
                               (13, "Test model against a verified reference label", self.test_mode)):
            check = ttk.Checkbutton(form, text=text, variable=var, command=self.invalidate)
            check.grid(row=row, column=0, sticky="w", pady=(0, 4))
            self.controls.append((check, "normal"))
        actions = ttk.Frame(form, style="Card.TFrame")
        actions.grid(row=14, column=0, sticky="ew", pady=(12, 0))
        actions.columnconfigure(0, weight=1)
        self.analyze_button = ttk.Button(actions, text="Analyze breast", style="Accent.TButton", command=self.analyze)
        self.analyze_button.grid(row=0, column=0, sticky="ew")
        reset = ttk.Button(actions, text="New case", command=self.clear_case)
        reset.grid(row=0, column=1, padx=(8, 0))
        self.controls.extend(((self.analyze_button, "normal"), (reset, "normal")))

        self.label(result, "Model result", "Heading.TLabel").grid(row=0, column=0, sticky="w")
        self.result_label = self.label(result, "No prediction", "Result.TLabel")
        self.result_label.grid(row=1, column=0, sticky="w", pady=(14, 10))
        self.result_metrics = self.label(result, "Analyze a case to see the model score.",
                                         wraplength=410, justify="left")
        self.result_metrics.grid(row=2, column=0, sticky="w", pady=(0, 12))
        self.label(result, "Confidence indicator", "Heading.TLabel").grid(row=3, column=0, sticky="w")
        self.confidence = self.label(result, "—", wraplength=410, justify="left")
        self.confidence.grid(row=4, column=0, sticky="w", pady=(5, 4))
        self.label(result, "The score distance is not a calibrated probability. A true confidence percentage is unavailable.",
                   "Muted.TLabel", wraplength=410, justify="left").grid(row=5, column=0, sticky="w")
        ttk.Separator(result).grid(row=6, column=0, sticky="ew", pady=15)

        self.label(result, "Reference comparison", "Heading.TLabel").grid(row=7, column=0, sticky="w")
        self.ref_hint = self.label(result, "Enable Test mode to enter the verified result after prediction.",
                                   "Muted.TLabel", wraplength=410)
        self.ref_hint.grid(row=8, column=0, sticky="w", pady=(5, 8))
        self.truth_combo = self.combo(result, self.truth, LABELS)
        self.truth_combo.grid(row=9, column=0, sticky="ew")
        self.compare_button = ttk.Button(result, text="Compare with reference", command=self.compare)
        self.compare_button.grid(row=10, column=0, sticky="ew", pady=(6, 6))
        self.compare_label = self.label(result, "", wraplength=410)
        self.compare_label.grid(row=11, column=0, sticky="w")
        self.explain_button = ttk.Button(result, text="Explain this result with local DeepSeek", command=self.explain)
        self.explain_button.grid(row=12, column=0, sticky="ew", pady=(12, 0))

    def evaluation_ui(self):
        card = self.card(self.evaluation_tab)
        card.pack(fill="both", expand=True)
        self.label(card, "Session evaluation", "Heading.TLabel").pack(anchor="w")
        self.label(card, "Manual reference comparisons, separated by model profile. Not an independent clinical study.",
                   "Muted.TLabel", wraplength=730).pack(anchor="w", pady=(4, 14))
        filter_row = ttk.Frame(card, style="Card.TFrame")
        filter_row.pack(fill="x")
        self.label(filter_row, "Profile").pack(side="left", padx=(0, 8))
        self.combo(filter_row, self.stats_profile, PROFILES, changed=self.update_stats).pack(side="left")
        reset = ttk.Button(filter_row, text="Reset evaluation session", command=self.reset_session)
        reset.pack(side="right")
        self.controls.append((reset, "normal"))
        self.metric_labels = {}
        tiles = ttk.Frame(card, style="Card.TFrame")
        tiles.pack(fill="x", pady=18)
        for i, (key, title) in enumerate((("total", "Comparisons"), ("accuracy", "Accuracy"),
                                         ("sensitivity", "Sensitivity"), ("specificity", "Specificity"))):
            tile = tk.Frame(tiles, bg=BG, padx=12, pady=14)
            tile.pack(side="left", expand=True, fill="both", padx=4)
            tk.Label(tile, text=title, bg=BG, fg=MUTED, font=("Arial", 11)).pack()
            value = tk.Label(tile, text="—", bg=BG, fg=NAVY, font=("Arial", 22, "bold"))
            value.pack(pady=(6, 0))
            self.metric_labels[key] = value
        self.label(card, "Confusion matrix", "Heading.TLabel").pack(anchor="w", pady=(4, 12))
        self.matrix = ttk.Treeview(card, columns=("reference", "positive", "negative"), show="headings", height=2)
        for col, name in (("reference", "Verified reference"), ("positive", "Predicted malignant"),
                          ("negative", "Predicted nonmalignant")):
            self.matrix.heading(col, text=name)
            self.matrix.column(col, anchor="center", width=180, minwidth=120)
        self.matrix.pack(fill="x")
        self.label(card, "Repeated exact image sets with the same profile are blocked. Different view sets can still "
                         "belong to the same patient. Sessions are not saved.", "Muted.TLabel",
                   wraplength=750).pack(anchor="w", pady=12)

    def assistant_ui(self):
        card = self.card(self.assistant_tab)
        card.pack(fill="both", expand=True)
        self.label(card, "Local DeepSeek assistant", "Heading.TLabel").pack(anchor="w")
        self.label(card, "Ask about program steps or the current numerical result. Do not enter patient information. "
                         "AI explanations may be wrong and are not medical guidance.", "Muted.TLabel",
                   wraplength=800).pack(anchor="w", pady=(4, 12))
        settings = ttk.Frame(card, style="Card.TFrame")
        settings.pack(fill="x", pady=(0, 8))
        self.label(settings, "Ollama model").pack(side="left", padx=(0, 8))
        llm = self.combo(settings, self.llm, LLM_MODELS, width=22)
        llm.pack(side="left")
        self.controls.append((llm, "readonly"))
        self.label(settings, "127.0.0.1 only", "Muted.TLabel").pack(side="right")
        self.answer = tk.Text(card, state="disabled", wrap="word", height=12, bg=BG, fg=INK,
                              font=("Arial", 12), padx=12, pady=12, relief="flat")
        self.answer.pack(fill="both", expand=True, pady=(0, 8))
        self.show_answer("Ask a question, or use “Explain this result” after inference.\n"
                         "If Ollama is not running, see Application/README.md.")
        row = ttk.Frame(card, style="Card.TFrame")
        row.pack(fill="x")
        entry = ttk.Entry(row, textvariable=self.question)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        entry.bind("<Return>", lambda _: self.ask_question())
        send = ttk.Button(row, text="Ask DeepSeek", style="Accent.TButton", command=self.ask_question)
        send.pack(side="right")
        self.controls.extend(((entry, "normal"), (send, "normal")))

    def show_answer(self, text):
        self.answer.configure(state="normal")
        self.answer.delete("1.0", "end")
        self.answer.insert("1.0", text)
        self.answer.configure(state="disabled")

    def browse(self, var):
        path = filedialog.askopenfilename(title="Choose mammogram DICOM",
                                          filetypes=[("DICOM files", "*.dcm *.dicom"), ("All files", "*")])
        if path:
            var.set(path)
            self.confirm.set(False)
            self.invalidate()

    def side_changed(self):
        self.confirm.set(False)
        self.invalidate()

    def remove(self, var):
        var.set("")
        self.confirm.set(False)
        self.invalidate()

    def invalidate(self):
        if self.busy:
            return
        self.result = self.comparison = None
        self.truth.set("")
        self.question.set("")
        self.show_answer("Ask a program question, or analyze a case to explain its result.")
        self.status.set("Ready — analyze the selected examination.")
        self.refresh()

    def clear_case(self):
        self.cc.set("")
        self.mlo.set("")
        self.side.set("")
        self.confirm.set(False)
        self.invalidate()

    def refresh(self):
        for widget, state in self.controls:
            widget.configure(state="disabled" if self.busy else state)
        current = self.result
        if current:
            self.result_label.configure(text=current.label)
            self.result_metrics.configure(text=f"Profile: {current.profile}  |  {current.view_count} view(s)\n"
                                               f"Model score: {current.score:.6g}\n"
                                               f"Decision threshold: {current.threshold:.6g}")
            self.confidence.configure(text=f"Distance to threshold: {current.confidence_indicator:.6g}\n"
                                           "Calibrated confidence: unavailable")
        else:
            self.result_label.configure(text="No prediction")
            self.result_metrics.configure(text="Analyze a case to see the model score.")
            self.confidence.configure(text="—")
        can_compare = (not self.busy and current is not None and self.test_mode.get()
                       and self.comparison is None)
        self.truth_combo.configure(state="readonly" if can_compare else "disabled")
        self.compare_button.configure(state="normal" if can_compare else "disabled")
        self.explain_button.configure(state="normal" if current and not self.busy else "disabled")
        hint = ("Select a verified reference label now." if can_compare else
                "Reference recorded for this result." if self.comparison else
                "Enable Test mode and analyze the case before entering the reference.")
        self.ref_hint.configure(text=hint)
        self.compare_label.configure(text=self.comparison or "")
        self.update_stats()

    def launch(self, work, callback, message):
        if self.busy:
            return
        self.busy = True
        self.status.set(message)
        self.refresh()
        future = self.pool.submit(work)

        def poll():
            if not future.done():
                self.root.after(100, poll)
                return
            self.busy = False
            try:
                callback(future.result())
            except Exception as exc:
                self.status.set("Operation failed. Check the guidance shown.")
                messagebox.showerror("Operation failed", str(exc), parent=self.root)
            finally:
                self.refresh()

        self.root.after(100, poll)

    def analyze(self):
        if self.busy:
            return
        case = Case(self.side.get(), self.cc.get(), self.mlo.get(), self.confirm.get())
        try:
            case.inputs()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Check input", str(exc), parent=self.root)
            return
        profile, cpu = self.profile.get(), self.cpu.get()
        self.invalidate()

        def completed(prediction):
            self.result = prediction
            self.status.set("Prediction complete. " + ("Enter reference result." if self.test_mode.get() else
                                                         "Review the result or ask the local assistant."))

        self.launch(lambda: self.predict(case, profile, cpu), completed, "Preparing DICOM and running model…")

    def compare(self):
        if self.busy or self.result is None or not self.test_mode.get() or self.comparison:
            return
        try:
            code = self.session.add(self.result, self.truth.get())
        except ValueError as exc:
            messagebox.showerror("Reference comparison", str(exc), parent=self.root)
            return
        names = dict(TP="True positive", TN="True negative", FP="False positive", FN="False negative")
        self.comparison = f"{names[code]} ({code}) — reference: {self.truth.get()}"
        self.stats_profile.set(self.result.profile)
        self.status.set("Reference compared; session evaluation updated.")
        self.refresh()

    def update_stats(self):
        data = self.session.summary(self.stats_profile.get())
        for name, label in self.metric_labels.items():
            value = data[name]
            label.configure(text=str(value) if name == "total" else
                            "—" if value is None else f"{value:.1%}")
        for item in self.matrix.get_children():
            self.matrix.delete(item)
        self.matrix.insert("", "end", values=("Malignant", f"TP: {data['TP']}", f"FN: {data['FN']}"))
        self.matrix.insert("", "end", values=("Nonmalignant", f"FP: {data['FP']}", f"TN: {data['TN']}"))

    def reset_session(self):
        if not self.busy and messagebox.askyesno("Reset session?", "Discard all reference comparisons?",
                                                 parent=self.root):
            self.session = EvaluationSession()
            self.comparison = None
            self.truth.set("")
            self.refresh()

    def explain(self):
        self.tabs.select(self.assistant_tab)
        self.question.set("Explain the model result, threshold, confidence indicator and any reference comparison.")
        self.ask_question()

    def ask_question(self):
        if self.busy:
            return
        question = self.question.get().strip()
        if not question or len(question) > 1000:
            messagebox.showerror("Question", "Enter a question of 1–1000 characters; no patient information.",
                                 parent=self.root)
            return
        context = self.result.public_context() if self.result else {}
        profile = self.result.profile if self.result else self.stats_profile.get()
        context["session_evaluation"] = {"profile": profile, **self.session.summary(profile)}
        if self.comparison:
            context["reference_label"] = self.truth.get()
            context["comparison"] = self.comparison
        model = self.llm.get()
        self.show_answer("Waiting for local DeepSeek…")
        self.launch(lambda: self.ask(question, context, model), self.answer_ready, "Requesting a local explanation…")

    def answer_ready(self, text):
        self.show_answer(text)
        self.status.set("Local assistant responded. Verify explanations against the actual model output.")

    def close(self):
        if self.busy:
            messagebox.showinfo("Operation in progress", "Wait for the current local operation to finish.",
                                parent=self.root)
            return
        self.pool.shutdown(wait=False)
        self.root.destroy()


def main():
    root = tk.Tk()
    Application(root)
    root.mainloop()
