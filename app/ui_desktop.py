"""Native Tkinter desktop UI for the RAT Scanner.

This is a *local* application: it opens a native window on Ubuntu (X11/Wayland)
with no web server and no browser.  Everything runs in-process; the scan runs
on a background thread so the log area updates live.

Layout:
  - Folder path entry + "Browse..." (native GTK/Tk folder dialog) + "Scan".
  - "Scan a single file..." button (native file dialog).
  - Live "Scan log" text area (colour-coded INFO / OK / HIT / WARN / ERR).
  - Result banner (trojan / clean) + top-family confidence bars.
  - Per-file results table (Treeview) that fills as the scan runs.
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import config as C
from .core import FolderScanResult, TrojanDetector, iter_capture_files

# ---------------------------------------------------------------------------
# Detector singleton (loaded once, lazily)
# ---------------------------------------------------------------------------
_detector: TrojanDetector | None = None
_detector_lock = threading.Lock()


def get_detector() -> TrojanDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = TrojanDetector(C.PACKAGE_DIR, verbose=True)
        return _detector


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
LEVEL_COLORS = {
    "info": "#1f2937",
    "ok": "#15803d",
    "hit": "#b91c1c",
    "warn": "#b45309",
    "err": "#b91c1c",
}
LEVEL_TAGS = {
    "info": "[INFO]",
    "ok": "[ OK ]",
    "hit": "[HIT ]",
    "warn": "[WARN]",
    "err": "[ERR ]",
}
FAMILY_BAR_COLOR = "#dc2626"


def _fmt_log_line(msg: str, level: str = "info") -> str:
    ts = time.strftime("%H:%M:%S")
    prefix = LEVEL_TAGS.get(level, "[INFO]")
    return f"{ts} {prefix} {msg}"


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class RATScanApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(C.UI_TITLE)
        self.root.geometry("1080x780")
        self.root.minsize(860, 620)

        self.log_lines: list[tuple[str, str]] = []   # (text, level)
        self.live_rows: list[dict] = []
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._scanning = False
        self._result: FolderScanResult | None = None

        self._build_widgets()
        self._poll_queue()
        self._load_model_async()

    # ------------------------------------------------------------------ UI
    def _build_widgets(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        pad = {"padx": 8, "pady": 4}

        # -- header --------------------------------------------------------
        header = ttk.Frame(self.root)
        header.pack(fill="x", **pad)
        ttk.Label(header, text=C.UI_TITLE,
                  font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        ttk.Label(header, text=C.UI_SUBTITLE, wraplength=1020,
                  foreground="#4b5563").pack(anchor="w")

        # -- folder selector ----------------------------------------------
        sel = ttk.Frame(self.root)
        sel.pack(fill="x", **pad)
        ttk.Label(sel, text="Folder:").pack(side="left")
        self.folder_var = tk.StringVar(value=str(C.WORKSPACE_DIR / "data"))
        self.folder_entry = ttk.Entry(sel, textvariable=self.folder_var)
        self.folder_entry.pack(side="left", fill="x", expand=True, padx=6)
        self.browse_btn = ttk.Button(sel, text="Browse...",
                                     command=self._on_browse)
        self.browse_btn.pack(side="left")
        self.scan_btn = ttk.Button(sel, text="Scan folder",
                                   command=self._on_scan_folder)
        self.scan_btn.pack(side="left", padx=(6, 0))
        self.file_btn = ttk.Button(sel, text="Scan file...",
                                   command=self._on_scan_file)
        self.file_btn.pack(side="left", padx=(6, 0))

        # -- status / model info ------------------------------------------
        self.status_var = tk.StringVar(
            value="Loading RATID model ..." if not self._model_ready()
            else "RATID model ready.")
        self.status_lbl = ttk.Label(self.root, textvariable=self.status_var,
                                    foreground="#2563eb")
        self.status_lbl.pack(fill="x", padx=8)

        # -- paned area: results table (top) + log (bottom) ---------------
        paned = ttk.Panedwindow(self.root, orient="vertical")
        paned.pack(fill="both", expand=True, padx=8, pady=6)

        # results frame
        res_frame = ttk.Frame(paned)
        paned.add(res_frame, weight=3)

        self.verdict_var = tk.StringVar(value="No scan yet.")
        self.verdict_lbl = ttk.Label(
            res_frame, textvariable=self.verdict_var,
            font=("TkDefaultFont", 12, "bold"), foreground="#374151")
        self.verdict_lbl.pack(anchor="w")

        # per-file table (Treeview) + scrollbar
        tbl_frame = ttk.Frame(res_frame)
        tbl_frame.pack(fill="both", expand=True, pady=(6, 0))
        cols = ("file", "sessions", "verdict", "family", "confidence", "rat")
        self.tree = ttk.Treeview(tbl_frame, columns=cols, show="headings",
                                 height=10)
        headers = {"file": "File", "sessions": "Sessions",
                   "verdict": "Verdict", "family": "Trojan family",
                   "confidence": "Confidence", "rat": "P(RAT)"}
        widths = {"file": 320, "sessions": 80, "verdict": 90,
                  "family": 160, "confidence": 90, "rat": 90}
        for c in cols:
            self.tree.heading(c, text=headers[c])
            self.tree.column(c, width=widths[c],
                             anchor="w" if c in ("file", "family") else "center")
        vsb = ttk.Scrollbar(tbl_frame, orient="vertical",
                            command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.tag_configure("trojan", background="#fee2e2")
        self.tree.tag_configure("clean", background="#f0fdf4")
        self.tree.tag_configure("skip", background="#fef9c3")

        # family-confidence canvas (bars) under the table
        self.family_canvas = tk.Canvas(res_frame, height=0, bg="#ffffff",
                                       highlightthickness=0)
        self.family_canvas.pack(fill="x", pady=(6, 0))

        # log frame (bottom pane)
        log_frame = ttk.Frame(paned)
        paned.add(log_frame, weight=2)
        ttk.Label(log_frame, text="Scan log").pack(anchor="w")
        log_row = ttk.Frame(log_frame)
        log_row.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_row, height=12, wrap="word",
                                state="disabled", bg="#f8fafc",
                                fg=LEVEL_COLORS["info"], relief="flat")
        log_sb = ttk.Scrollbar(log_row, orient="vertical",
                               command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_sb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_sb.pack(side="right", fill="y")
        for lvl, color in LEVEL_COLORS.items():
            self.log_text.tag_configure(lvl, foreground=color)

        # -- bottom buttons ------------------------------------------------
        btns = ttk.Frame(self.root)
        btns.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(btns, text="Clear log",
                   command=self._on_clear_log).pack(side="left")
        ttk.Button(btns, text="Open results folder",
                   command=self._on_open_results).pack(side="left", padx=6)
        ttk.Label(btns,
                  text=f"Model: RATID CNN (k={C.K_DEFAULT}) - trained on the "
                       f"lab simulated dataset",
                  foreground="#6b7280").pack(side="right")

    # ---------------------------------------------------------- model load
    def _model_ready(self) -> bool:
        return _detector is not None

    def _load_model_async(self):
        def _load():
            try:
                det = get_detector()
                self.root.after(0, self._on_model_loaded, det, None)
            except Exception as e:  # pragma: no cover - defensive
                self.root.after(0, self._on_model_loaded, None, str(e))
        threading.Thread(target=_load, daemon=True).start()

    def _on_model_loaded(self, det, err):
        if err:
            self.status_var.set(f"Model load failed: {err}")
            self.status_lbl.configure(foreground="#b91c1c")
            self._append_log(f"Cannot load packaged model: {err}", "err")
        else:
            self.status_var.set(
                f"RATID model ready (k={det.k}, {len(det.families)} RAT "
                f"families). Select a folder and click 'Scan folder'.")
            self.status_lbl.configure(foreground="#2563eb")

    # ------------------------------------------------------------- log ----
    def _append_log(self, msg: str, level: str = "info"):
        line = _fmt_log_line(msg, level)
        self.log_lines.append((line, level))
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n", (level,))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_log(self, lines: list[tuple[str, str]]):
        """Replace the log text widget contents (used during streaming)."""
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        for line, level in lines:
            self.log_text.insert("end", line + "\n", (level,))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_clear_log(self):
        self.log_lines.clear()
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _on_open_results(self):
        folder = self.folder_var.get().strip()
        if folder and Path(folder).is_dir():
            try:
                import subprocess
                subprocess.Popen(["xdg-open", folder])
            except Exception:
                pass
        else:
            messagebox.showinfo("Open folder", "Folder not found.")

    # ------------------------------------------------------- dialogs ------
    def _on_browse(self):
        initial = self.folder_var.get().strip()
        initialdir = initial if initial and Path(initial).is_dir() \
            else str(C.WORKSPACE_DIR)
        path = filedialog.askdirectory(
            initialdir=initialdir,
            title="Select a folder containing .pcap files to scan")
        if path:
            self.folder_var.set(path)

    def _on_scan_file(self):
        path = filedialog.askopenfilename(
            title="Select a capture file",
            filetypes=[("Packet captures", "*.pcap *.pcapng *.cap"),
                       ("All files", "*.*")])
        if path:
            self._start_single_file(path)

    # ------------------------------------------------------- scan folder --
    def _on_scan_folder(self):
        if self._scanning:
            return
        folder = self.folder_var.get().strip().strip('"').strip("'")
        if not folder:
            messagebox.showwarning("Scan folder", "Enter or browse a folder.")
            return
        p = Path(folder)
        if not p.exists():
            messagebox.showerror("Scan folder", f"Folder does not exist:\n{p}")
            return
        if not p.is_dir():
            messagebox.showerror("Scan folder", f"Not a directory:\n{p}")
            return
        if not self._model_ready():
            messagebox.showinfo("Scan folder",
                                "The model is still loading. Please wait.")
            return

        files = iter_capture_files(p)
        if not files:
            messagebox.showinfo(
                "Scan folder",
                f"No .pcap/.pcapng/.cap files found in:\n{p}")
            return

        self._begin_scan()
        self._append_log(f"Scanning folder: {p}", "info")
        self._append_log(f"Loaded RATID model (k={_detector.k}) with "
                         f"{len(_detector.families)} RAT families.", "info")
        self._append_log(f"Found {len(files)} capture file(s) "
                         f"({', '.join(C.PCAP_EXTENSIONS)}).", "info")

        def cb(event, payload):
            self._q.put((event, payload))

        def worker():
            try:
                res = _detector.scan_folder(p, progress_cb=cb)
                self._q.put(("__result__", res))
            except Exception as e:  # pragma: no cover - defensive
                self._q.put(("fatal", {"message": str(e)}))
            finally:
                self._q.put(("__done__", {}))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------- scan file ----
    def _start_single_file(self, path: str):
        if self._scanning:
            return
        if not self._model_ready():
            messagebox.showinfo("Scan file",
                                "The model is still loading. Please wait.")
            return
        self._begin_scan()
        self._append_log(f"Scanning file: {path}", "info")

        def worker():
            try:
                fr = _detector.scan_bytes(Path(path).read_bytes())
                self._q.put(("file_done", {"fr": fr, "path": path}))
            except Exception as e:  # pragma: no cover - defensive
                self._q.put(("fatal", {"message": str(e)}))
            finally:
                self._q.put(("__done__", {}))

        threading.Thread(target=worker, daemon=True).start()

    # --------------------------------------------------- scan lifecycle ---
    def _begin_scan(self):
        self._scanning = True
        self._result = None
        self.live_rows.clear()
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.family_canvas.delete("all")
        self.family_canvas.configure(height=0)
        self.verdict_var.set("Scanning ...")
        self.verdict_lbl.configure(foreground="#2563eb")
        self.scan_btn.configure(state="disabled")
        self.file_btn.configure(state="disabled")

    def _end_scan(self):
        self._scanning = False
        self.scan_btn.configure(state="normal")
        self.file_btn.configure(state="normal")

    # ------------------------------------------------ queue poll loop -----
    def _poll_queue(self):
        try:
            while True:
                event, payload = self._q.get_nowait()
                self._handle_event(event, payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _handle_event(self, event: str, payload: dict):
        if event == "start":
            pass
        elif event == "error":
            self._append_log(f"  ! {payload['file']}: {payload['message']}",
                             "err")
        elif event == "file":
            self._handle_file_event(payload)
        elif event == "done":
            pass
        elif event == "__result__":
            self._on_scan_result(payload)
        elif event == "file_done":
            self._on_single_file_done(payload)
        elif event == "fatal":
            self._append_log(f"Scan failed: {payload.get('message')}", "err")
            self.verdict_var.set("Scan failed.")
            self.verdict_lbl.configure(foreground="#b91c1c")
            self._end_scan()
        elif event == "__done__":
            self._end_scan()

    def _handle_file_event(self, payload: dict):
        skipped = payload.get("skipped")
        if skipped:
            self._append_log(
                f"  - {payload['file']}: no complete 5-TDP session, skipped",
                "warn")
            row = {"file": payload["file"], "sessions": 0,
                   "verdict": "Skipped", "family": "-", "confidence": "-",
                   "rat": "-"}
            tag = "skip"
        elif payload.get("is_trojan"):
            self._append_log(
                f"  ! {payload['file']}: TROJAN DETECTED - "
                f"family={payload['family']} "
                f"(conf={payload['confidence']:.2%}, "
                f"P(RAT)={payload['rat_prob']:.2%}, "
                f"{payload['trojan_sessions']}/{payload['sessions']} sessions)",
                "hit")
            row = {"file": payload["file"], "sessions": payload["sessions"],
                   "verdict": "TROJAN", "family": payload["family"],
                   "confidence": f"{payload['confidence']:.1%}",
                   "rat": f"{payload['rat_prob']:.1%}"}
            tag = "trojan"
        else:
            self._append_log(
                f"  . {payload['file']}: clean "
                f"({payload['sessions']} sessions, "
                f"P(RAT)={payload['rat_prob']:.2%})", "ok")
            row = {"file": payload["file"], "sessions": payload["sessions"],
                   "verdict": "Clean", "family": "-", "confidence": "-",
                   "rat": f"{payload['rat_prob']:.1%}"}
            tag = "clean"
        self.live_rows.append(row)
        self._insert_tree_row(row, tag)
        self._update_live_verdict()

    def _insert_tree_row(self, row: dict, tag: str):
        self.tree.insert(
            "", "end",
            values=(row["file"], row["sessions"], row["verdict"],
                    row["family"], row["confidence"], row["rat"]),
            tags=(tag,))

    def _update_live_verdict(self):
        n = len(self.live_rows)
        n_troj = sum(1 for r in self.live_rows if r["verdict"] == "TROJAN")
        n_skip = sum(1 for r in self.live_rows if r["verdict"] == "Skipped")
        fams = sorted({r["family"] for r in self.live_rows
                       if r["verdict"] == "TROJAN"})
        if n_troj:
            txt = (f"Scanning ... processed {n} file(s), {n_troj} with trojan"
                   + (f" - families: {', '.join(fams)}" if fams else ""))
            self.verdict_var.set(txt)
            self.verdict_lbl.configure(foreground="#b91c1c")
        else:
            self.verdict_var.set(
                f"Scanning ... processed {n} file(s), none with trojan"
                + (f", {n_skip} skipped" if n_skip else ""))
            self.verdict_lbl.configure(foreground="#2563eb")

    # --------------------------------------------------- final results ----
    def _on_scan_result(self, result: FolderScanResult):
        self._result = result
        if result.has_trojan:
            fams = ", ".join(result.detected_families) or "unknown family"
            best_fam, best_conf = result.top_family
            self._append_log(f"RESULT: TROJAN DETECTED -> family: {fams}",
                             "hit")
            if best_fam:
                self._append_log(f"Most likely family: {best_fam} "
                                 f"(confidence {best_conf:.2%})", "hit")
            self.verdict_var.set(
                f"\u26a0\ufe0f Trojan detected - family: {fams} "
                f"(most likely: {best_fam} {best_conf:.2%})")
            self.verdict_lbl.configure(foreground="#b91c1c")
        else:
            self._append_log("RESULT: No trojan detected. All sessions look "
                             "benign.", "ok")
            self.verdict_var.set("\u2705 No trojan detected - all sessions "
                                 "look benign.")
            self.verdict_lbl.configure(foreground="#15803d")
        self._append_log(
            f"Done: {len(result.file_results)} files, "
            f"{result.total_sessions} sessions, "
            f"{result.trojan_sessions} trojan-positive sessions.", "info")
        self._draw_family_bars(result)

    def _on_single_file_done(self, payload: dict):
        fr = payload["fr"]
        name = Path(payload["path"]).name
        if fr.error:
            self._append_log(f"  {fr.error}", "warn")
            row = {"file": name, "sessions": fr.n_sessions,
                   "verdict": "Skipped", "family": "-", "confidence": "-",
                   "rat": "-"}
            tag = "skip"
        elif fr.is_trojan:
            self._append_log(
                f"  TROJAN DETECTED - family={fr.family} "
                f"(conf={fr.family_confidence:.2%}, "
                f"P(RAT)={fr.rat_prob:.2%})", "hit")
            row = {"file": name, "sessions": fr.n_sessions,
                   "verdict": "TROJAN", "family": fr.family,
                   "confidence": f"{fr.family_confidence:.1%}",
                   "rat": f"{fr.rat_prob:.1%}"}
            tag = "trojan"
        else:
            self._append_log(
                f"  Clean ({fr.n_sessions} sessions, "
                f"P(RAT)={fr.rat_prob:.2%})", "ok")
            row = {"file": name, "sessions": fr.n_sessions,
                   "verdict": "Clean", "family": "-", "confidence": "-",
                   "rat": f"{fr.rat_prob:.1%}"}
            tag = "clean"
        self.live_rows.append(row)
        self._insert_tree_row(row, tag)

        from .core import FolderScanResult
        res = FolderScanResult(folder=Path(payload["path"]).parent,
                               file_results=[fr],
                               total_sessions=fr.n_sessions,
                               trojan_sessions=(fr.n_sessions
                                                if fr.is_trojan else 0))
        self._on_scan_result(res)

    # ------------------------------------------------ family bars canvas --
    def _draw_family_bars(self, result: FolderScanResult | None):
        self.family_canvas.delete("all")
        if result is None or not result.file_results:
            self.family_canvas.configure(height=0)
            return
        entries = [r for r in result.file_results
                   if r.is_trojan and r.family_scores]
        if not entries:
            self.family_canvas.configure(height=0)
            return

        width = max(self.root.winfo_width() - 30, 500)
        row_h = 22
        block_h = 22 + row_h * min(5, len(entries[0].family_scores))
        total_h = block_h * len(entries) + 10
        self.family_canvas.configure(height=min(total_h, 260))

        y = 4
        for r in entries[:4]:
            self.family_canvas.create_text(
                8, y + 8, anchor="w",
                text=f"{r.path.name}  ->  {r.family}",
                fill="#b91c1c", font=("TkDefaultFont", 9, "bold"))
            y += 20
            for fam, score in r.family_scores[:5]:
                pct = max(0.0, min(100.0, score * 100.0))
                self.family_canvas.create_text(
                    8, y + 7, anchor="w", text=fam,
                    fill="#374151", font=("TkDefaultFont", 8))
                x0, x1 = 150, width - 60
                self.family_canvas.create_rectangle(
                    x0, y + 1, x1, y + 13, fill="#e5e7eb", outline="")
                bar_w = int((x1 - x0) * pct / 100.0)
                if bar_w > 0:
                    self.family_canvas.create_rectangle(
                        x0, y + 1, x0 + bar_w, y + 13,
                        fill=FAMILY_BAR_COLOR, outline="")
                self.family_canvas.create_text(
                    x1 + 6, y + 7, anchor="w", text=f"{pct:.1f}%",
                    fill="#374151", font=("TkDefaultFont", 8))
                y += row_h
            y += 6


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    root = tk.Tk()
    RATScanApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
