"""통화 녹음 텍스트 변환기 — Windows용 GUI.

실행:  python app.py
CLI:   python app.py --cli 파일1.m4a 폴더 ... (transcriber.py 옵션과 동일)
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

APP_TITLE = "통화 녹음 텍스트 변환기"

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except Exception:  # 드래그 앤 드롭 라이브러리가 없어도 앱은 동작
    HAS_DND = False


def resource_path(name: str) -> Path:
    """exe 안에 함께 묶인 파일 경로 (개발 중에는 이 파일 옆)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / name


def open_path(p: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(str(p))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


class App:
    def __init__(self, root: tk.Tk):
        import transcriber as T  # 무거운 import는 창을 만든 뒤에
        self.T = T
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.items: dict[str, dict] = {}   # tree iid -> {"path", "status", "result", "error"}
        self.worker: threading.Thread | None = None
        self.cancel_ev = threading.Event()
        self.settings_path = T.app_dir() / "settings.json"

        root.title(APP_TITLE)
        root.geometry("900x780")
        if sys.platform.startswith("win"):
            try:
                root.iconbitmap(str(resource_path("app.ico")))
            except tk.TclError:
                pass
        root.minsize(760, 560)
        self._setup_fonts()
        self._build()
        self._load_settings()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _setup_fonts(self):
        if sys.platform.startswith("win"):
            for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
                try:
                    tkfont.nametofont(name).configure(family="Malgun Gothic", size=10)
                except tk.TclError:
                    pass
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=26)
        style.configure("Accent.TButton", font=(tkfont.nametofont("TkDefaultFont").actual("family"), 11, "bold"))

    def _build(self):
        pad = {"padx": 10, "pady": 6}
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        # --- 파일 목록
        files = ttk.LabelFrame(main, text=" 녹음 파일 ")
        files.pack(fill="both", expand=True, **pad)

        hint = ("여기에 녹음 파일이나 폴더를 끌어다 놓으세요" if HAS_DND
                else "[파일 추가] 또는 [폴더 추가]로 녹음 파일을 넣으세요")
        ttk.Label(files, text=hint, foreground="#555").pack(anchor="w", padx=8, pady=(6, 2))

        tree_wrap = ttk.Frame(files)
        tree_wrap.pack(fill="both", expand=True, padx=8)
        self.tree = ttk.Treeview(tree_wrap, columns=("name", "folder", "status"), show="headings",
                                 selectmode="extended", height=7)
        self.tree.heading("name", text="파일")
        self.tree.heading("folder", text="폴더")
        self.tree.heading("status", text="상태")
        self.tree.column("name", width=300, anchor="w")
        self.tree.column("folder", width=300, anchor="w")
        self.tree.column("status", width=160, anchor="w")
        sb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.tree.bind("<Double-1>", self.on_double)
        self.tree.bind("<Delete>", lambda e: self.remove_selected())

        if HAS_DND:
            for w in (self.tree, self.root):
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", self.on_drop)

        btns = ttk.Frame(files)
        btns.pack(fill="x", padx=8, pady=6)
        ttk.Button(btns, text="파일 추가", command=self.add_files).pack(side="left")
        ttk.Button(btns, text="폴더 추가", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(btns, text="선택 삭제", command=self.remove_selected).pack(side="left", padx=4)
        ttk.Button(btns, text="목록 비우기", command=self.clear_list).pack(side="left")

        # --- 옵션
        opt = ttk.LabelFrame(main, text=" 옵션 ")
        opt.pack(fill="x", **pad)
        row1 = ttk.Frame(opt)
        row1.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(row1, text="정확도").pack(side="left")
        self.model_var = tk.StringVar(value=next(iter(self.T.MODEL_CHOICES)))
        ttk.Combobox(row1, textvariable=self.model_var, values=list(self.T.MODEL_CHOICES),
                     state="readonly", width=26).pack(side="left", padx=(6, 18))
        self.ts_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row1, text="타임스탬프", variable=self.ts_var).pack(side="left", padx=(0, 12))
        self.spk_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row1, text="화자 구분", variable=self.spk_var,
                        command=self._sync_spk).pack(side="left")
        ttk.Label(row1, text="  화자 수").pack(side="left")
        self.nspk_var = tk.StringVar(value=next(iter(self.T.SPEAKER_CHOICES)))
        self.nspk_box = ttk.Combobox(row1, textvariable=self.nspk_var, values=list(self.T.SPEAKER_CHOICES),
                                     state="readonly", width=14)
        self.nspk_box.pack(side="left", padx=6)

        row1b = ttk.Frame(opt)
        row1b.pack(fill="x", padx=8, pady=(2, 2))
        self.info_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row1b, text="이름·상호·전화번호·주소를 찾아 맨 위에 정리",
                        variable=self.info_var).pack(side="left")
        self.vocab_text = ""        # 자주 나오는 단어 (한 줄에 하나)
        self.fix_text = ""          # 자동 교정 (틀린 말 => 바른 말)
        self.vocab_btn = ttk.Button(row1b, text="자주 나오는 단어·교정…", command=self.edit_vocab)
        self.vocab_btn.pack(side="right")

        row1c = ttk.Frame(opt)
        row1c.pack(fill="x", padx=8, pady=(2, 2))
        self.voice_var = tk.BooleanVar(value=True)
        self.voice_chk = ttk.Checkbutton(row1c, text="등록한 내 목소리로 '나 / 상대방' 구분",
                                         variable=self.voice_var)
        self.voice_chk.pack(side="left")
        self.voice_status = tk.StringVar()
        ttk.Label(row1c, textvariable=self.voice_status, foreground="#555").pack(side="left", padx=8)
        ttk.Button(row1c, text="등록 지우기", command=self.clear_voice).pack(side="right")
        ttk.Button(row1c, text="내 목소리 등록…", command=self.enroll_voice).pack(side="right", padx=4)

        row2 = ttk.Frame(opt)
        row2.pack(fill="x", padx=8, pady=(2, 8))
        ttk.Label(row2, text="저장 위치").pack(side="left")
        self.outmode_var = tk.StringVar(value="same")
        ttk.Radiobutton(row2, text="원본과 같은 폴더", value="same", variable=self.outmode_var,
                        command=self._sync_out).pack(side="left", padx=(6, 10))
        ttk.Radiobutton(row2, text="지정 폴더:", value="custom", variable=self.outmode_var,
                        command=self._sync_out).pack(side="left")
        self.outdir_var = tk.StringVar(value="")
        self.outdir_entry = ttk.Entry(row2, textvariable=self.outdir_var, width=40)
        self.outdir_entry.pack(side="left", padx=4, fill="x", expand=True)
        self.outdir_btn = ttk.Button(row2, text="찾아보기", command=self.choose_outdir)
        self.outdir_btn.pack(side="left")

        # --- 실행
        run = ttk.Frame(main)
        run.pack(fill="x", **pad)
        self.start_btn = ttk.Button(run, text="▶  변환 시작", style="Accent.TButton", command=self.start)
        self.start_btn.pack(side="left", ipadx=10, ipady=4)
        self.cancel_btn = ttk.Button(run, text="취소", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6, ipady=4)
        self.progress = ttk.Progressbar(run, mode="determinate", maximum=1000)
        self.progress.pack(side="left", fill="x", expand=True, padx=(10, 0))
        self.status_var = tk.StringVar(value="대기 중")
        ttk.Label(main, textvariable=self.status_var, foreground="#333").pack(anchor="w", padx=12)

        # --- 결과 미리보기
        res = ttk.LabelFrame(main, text=" 결과 미리보기 ")
        res.pack(fill="both", expand=True, **pad)
        self.text = ScrolledText(res, wrap="word", height=12, state="disabled",
                                 font=(tkfont.nametofont("TkTextFont").actual("family"), 10))
        self.text.pack(fill="both", expand=True, padx=8, pady=(6, 4))
        rb = ttk.Frame(res)
        rb.pack(fill="x", padx=8, pady=(0, 6))
        self.open_txt_btn = ttk.Button(rb, text="텍스트 파일 열기", command=self.open_txt, state="disabled")
        self.open_txt_btn.pack(side="left")
        self.open_dir_btn = ttk.Button(rb, text="저장 폴더 열기", command=self.open_dir, state="disabled")
        self.open_dir_btn.pack(side="left", padx=4)
        ttk.Button(rb, text="복사", command=self.copy_text).pack(side="left")

        self._sync_spk()
        self._sync_out()
        self._sync_voice()

    def _sync_voice(self):
        import voice
        n = voice.profile_count()
        if n:
            self.voice_status.set(f"(등록됨: 목소리 조각 {n}개)")
            self.voice_chk.configure(state="normal")
        else:
            self.voice_status.set("(등록 안 됨 — 통화를 하나 변환한 뒤 등록하세요)")
            self.voice_chk.configure(state="disabled")

    # ------------------------------------------------------------ 단어·교정
    def edit_vocab(self):
        win = tk.Toplevel(self.root)
        win.title("자주 나오는 단어 · 자동 교정")
        win.geometry("620x560")
        win.transient(self.root)
        win.grab_set()
        ttk.Label(win, text="자주 나오는 단어 (한 줄에 하나) — 음성 인식이 이 단어로 받아쓰도록 돕습니다.\n"
                            "회사·제품·업무 용어처럼 자꾸 틀리게 나오는 말을 적으세요.\n너무 많으면 역효과가 날 수 있습니다(20개 이내 권장).",
                  justify="left").pack(anchor="w", padx=10, pady=(10, 4))
        t1 = ScrolledText(win, height=10, wrap="word")
        t1.pack(fill="both", expand=True, padx=10)
        t1.insert("1.0", self.vocab_text)
        ttk.Label(win, text="자동 교정 (한 줄에 하나, '틀린 말 => 바른 말') — 결과에서 그대로 바꿔 줍니다.\n"
                            "예)  글로버지협회 => 근로복지협회",
                  justify="left").pack(anchor="w", padx=10, pady=(10, 4))
        t2 = ScrolledText(win, height=8, wrap="word")
        t2.pack(fill="both", expand=True, padx=10)
        t2.insert("1.0", self.fix_text)
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=10, pady=10)

        def save():
            self.vocab_text = t1.get("1.0", "end").strip()
            self.fix_text = t2.get("1.0", "end").strip()
            self._save_settings()
            n1 = len(self.T.parse_vocab(self.vocab_text))
            n2 = len(self.T.parse_corrections(self.fix_text))
            self.status_var.set(f"저장됨 — 단어 {n1}개, 교정 {n2}개 (다음 변환부터 적용)")
            win.destroy()

        ttk.Button(bar, text="저장", command=save).pack(side="right")
        ttk.Button(bar, text="취소", command=win.destroy).pack(side="right", padx=6)

    # ------------------------------------------------------------ 내 목소리
    def enroll_voice(self):
        it = self._current_item()
        if not it or it["result"] is None or not it["result"].lines:
            messagebox.showinfo(APP_TITLE, "먼저 통화를 하나 변환한 뒤, 목록에서 그 파일을 선택하고 눌러 주세요.\n"
                                           "그 통화에서 내가 말한 문장을 골라 목소리를 등록합니다.")
            return
        r = it["result"]
        lines = [ln for ln in r.lines if ln.end - ln.start >= 0.8]
        long = r.duration >= 3600

        win = tk.Toplevel(self.root)
        win.title("내 목소리 등록")
        win.geometry("760x560")
        win.transient(self.root)
        win.grab_set()
        ttk.Label(win, text=f"{r.source.name}\n\n내가 말한 문장을 골라 주세요 (클릭으로 여러 개 선택). "
                            "길고 또렷한 문장 5개 이상이 좋습니다.\n상대방 말이 섞인 줄은 피해 주세요. "
                            "여러 통화에서 나눠 등록하면 더 정확해집니다.",
                  justify="left", wraplength=720).pack(anchor="w", padx=10, pady=(10, 6))
        wrap = ttk.Frame(win)
        wrap.pack(fill="both", expand=True, padx=10)
        lb = tk.Listbox(wrap, selectmode="multiple", activestyle="none",
                        font=(tkfont.nametofont("TkTextFont").actual("family"), 10))
        sb = ttk.Scrollbar(wrap, orient="vertical", command=lb.yview)
        lb.configure(yscrollcommand=sb.set)
        lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        for ln in lines:
            who = f"{ln.speaker}: " if ln.speaker else ""
            lb.insert("end", f"[{self.T.fmt_time(ln.start, long)}] {who}{ln.text}")
        info = tk.StringVar(value="선택: 0개, 0초")

        def on_sel(_e=None):
            sel = lb.curselection()
            secs = sum(lines[i].end - lines[i].start for i in sel)
            info.set(f"선택: {len(sel)}개, {secs:.0f}초" + ("" if secs >= 10 else "  (10초 이상 권장)"))

        lb.bind("<<ListboxSelect>>", on_sel)
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=10, pady=10)
        ttk.Label(bar, textvariable=info).pack(side="left")

        def do_enroll():
            sel = lb.curselection()
            if not sel:
                messagebox.showwarning(APP_TITLE, "내가 말한 문장을 하나 이상 골라 주세요.", parent=win)
                return
            spans = [(lines[i].start, lines[i].end) for i in sel]
            win.configure(cursor="watch")
            win.update()
            try:
                import voice
                n = voice.enroll(r.source, spans)
            except Exception as e:
                win.configure(cursor="")
                messagebox.showerror(APP_TITLE, f"등록하지 못했습니다:\n{e}", parent=win)
                return
            win.destroy()
            self.voice_var.set(True)
            self._sync_voice()
            self._save_settings()
            # 다시 변환할 수 있도록 상태를 돌려 둔다
            for iid, v in self.items.items():
                if v["status"] == "완료":
                    self._set_status(iid, "대기(다시 변환 가능)")
            messagebox.showinfo(APP_TITLE, f"내 목소리를 등록했습니다 (조각 {n}개).\n"
                                           "[변환 시작]을 누르면 '나 / 상대방'으로 다시 변환합니다.")

        ttk.Button(bar, text="등록", command=do_enroll).pack(side="right")
        ttk.Button(bar, text="취소", command=win.destroy).pack(side="right", padx=6)

    def clear_voice(self):
        import voice
        if voice.profile_count() and messagebox.askyesno(APP_TITLE, "등록한 내 목소리를 지울까요?"):
            voice.clear_profile()
            self._sync_voice()

    def _sync_spk(self):
        self.nspk_box.configure(state="readonly" if self.spk_var.get() else "disabled")

    def _sync_out(self):
        st = "normal" if self.outmode_var.get() == "custom" else "disabled"
        self.outdir_entry.configure(state=st)
        self.outdir_btn.configure(state=st)

    # ------------------------------------------------------------ 설정 저장
    def _load_settings(self):
        try:
            s = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if s.get("model") in self.T.MODEL_CHOICES:
            self.model_var.set(s["model"])
        if s.get("num_speakers") in self.T.SPEAKER_CHOICES:
            self.nspk_var.set(s["num_speakers"])
        self.ts_var.set(bool(s.get("timestamps", True)))
        self.spk_var.set(bool(s.get("speakers", True)))
        self.info_var.set(bool(s.get("extract_info", True)))
        self.vocab_text = s.get("vocab", "")
        self.fix_text = s.get("corrections", "")
        self.voice_var.set(bool(s.get("use_voice", True)))
        self.outmode_var.set(s.get("outmode", "same"))
        self.outdir_var.set(s.get("outdir", ""))
        self._sync_spk()
        self._sync_out()
        self._sync_voice()

    def _save_settings(self):
        s = {"model": self.model_var.get(), "num_speakers": self.nspk_var.get(),
             "timestamps": self.ts_var.get(), "speakers": self.spk_var.get(),
             "extract_info": self.info_var.get(),
             "vocab": self.vocab_text, "corrections": self.fix_text, "use_voice": self.voice_var.get(),
             "outmode": self.outmode_var.get(), "outdir": self.outdir_var.get()}
        try:
            self.settings_path.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------ 파일 목록
    def add_paths(self, paths):
        files = self.T.collect_audio_files(paths)
        existing = {str(v["path"]).lower() for v in self.items.values()}
        added = 0
        for f in files:
            if str(f).lower() in existing:
                continue
            iid = self.tree.insert("", "end", values=(f.name, str(f.parent), "대기"))
            self.items[iid] = {"path": f, "status": "대기", "result": None, "error": None}
            added += 1
        if paths and not files:
            self.status_var.set("오디오 파일을 찾지 못했습니다 (지원: " +
                                ", ".join(sorted(self.T.AUDIO_EXTS)) + ")")
        elif added:
            self.status_var.set(f"{added}개 파일 추가됨 — 총 {len(self.items)}개")

    def on_drop(self, event):
        self.add_paths(self.root.tk.splitlist(event.data))
        return event.action

    def add_files(self):
        exts = " ".join(f"*{e}" for e in sorted(self.T.AUDIO_EXTS))
        paths = filedialog.askopenfilenames(title="녹음 파일 선택",
                                            filetypes=[("오디오 파일", exts), ("모든 파일", "*.*")])
        if paths:
            self.add_paths(paths)

    def add_folder(self):
        d = filedialog.askdirectory(title="녹음 파일이 있는 폴더 선택")
        if d:
            self.add_paths([d])

    def remove_selected(self):
        if self.busy:
            return
        for iid in self.tree.selection():
            self.tree.delete(iid)
            self.items.pop(iid, None)

    def clear_list(self):
        if self.busy:
            return
        self.tree.delete(*self.tree.get_children())
        self.items.clear()
        self._show_text("")

    def choose_outdir(self):
        d = filedialog.askdirectory(title="저장할 폴더 선택")
        if d:
            self.outdir_var.set(d)

    def _set_status(self, iid, status):
        if iid in self.items:
            self.items[iid]["status"] = status
            self.tree.set(iid, "status", status)

    # ------------------------------------------------------------ 미리보기
    def _show_text(self, s: str):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", s)
        self.text.configure(state="disabled")

    def _current_item(self):
        sel = self.tree.selection()
        return self.items.get(sel[0]) if sel else None

    def on_select(self, _e=None):
        it = self._current_item()
        if not it:
            return
        r = it["result"]
        if r is not None:
            self._show_text(r.text)
        elif it["error"]:
            self._show_text(f"변환 실패:\n{it['error']}")
        else:
            self._show_text("")
        ok = r is not None and r.output_path is not None
        self.open_txt_btn.configure(state="normal" if ok else "disabled")
        self.open_dir_btn.configure(state="normal" if ok else "disabled")

    def on_double(self, _e=None):
        it = self._current_item()
        if it and it["result"] is not None and it["result"].output_path:
            open_path(it["result"].output_path)

    def open_txt(self):
        it = self._current_item()
        if it and it["result"] and it["result"].output_path:
            open_path(it["result"].output_path)

    def open_dir(self):
        it = self._current_item()
        if it and it["result"] and it["result"].output_path:
            open_path(it["result"].output_path.parent)

    def copy_text(self):
        s = self.text.get("1.0", "end").strip()
        if s:
            self.root.clipboard_clear()
            self.root.clipboard_append(s)
            self.status_var.set("결과를 클립보드에 복사했습니다")

    # ------------------------------------------------------------ 실행
    @property
    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _options(self):
        out_dir = None
        if self.outmode_var.get() == "custom":
            d = self.outdir_var.get().strip()
            if not d:
                messagebox.showwarning(APP_TITLE, "저장할 폴더를 지정해 주세요.")
                return None
            out_dir = Path(d)
        return self.T.Options(
            model=self.T.MODEL_CHOICES[self.model_var.get()],
            timestamps=self.ts_var.get(),
            speakers=self.spk_var.get(),
            num_speakers=self.T.SPEAKER_CHOICES[self.nspk_var.get()],
            output_dir=out_dir,
            extract_info=self.info_var.get(),
            vocab=self.T.parse_vocab(self.vocab_text),
            corrections=self.T.parse_corrections(self.fix_text),
            use_voice=self.voice_var.get(),
        )

    def start(self):
        if self.busy:
            return
        todo = [iid for iid in self.tree.get_children() if self.items[iid]["status"] != "완료"]
        if not todo:
            messagebox.showinfo(APP_TITLE, "변환할 파일이 없습니다. 녹음 파일을 먼저 추가해 주세요.")
            return
        opts = self._options()
        if opts is None:
            return
        self._save_settings()
        self.cancel_ev.clear()
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress["value"] = 0
        for iid in todo:
            self._set_status(iid, "대기")
            self.items[iid]["error"] = None
        self.worker = threading.Thread(target=self._run, args=(todo, opts), daemon=True)
        self.worker.start()

    def cancel(self):
        if self.busy:
            self.cancel_ev.set()
            self.status_var.set("취소하는 중… (현재 단계가 끝나면 멈춥니다)")
            self.cancel_btn.configure(state="disabled")

    def _run(self, todo, opts):
        T = self.T
        n = len(todo)
        for idx, iid in enumerate(todo):
            if self.cancel_ev.is_set():
                break
            path = self.items[iid]["path"]

            def prog(msg, frac, iid=iid, idx=idx):
                self.q.put(("progress", iid, idx, n, msg, frac, opts.speakers))

            self.q.put(("start", iid, idx, n))
            try:
                r = T.transcribe_file(path, opts, prog, self.cancel_ev)
                self.q.put(("done", iid, r))
            except T.Cancelled:
                self.q.put(("cancelled", iid))
                break
            except Exception as e:  # 한 파일이 실패해도 나머지는 계속
                self.q.put(("error", iid, f"{type(e).__name__}: {e}"))
        self.q.put(("finished",))

    def _poll(self):
        try:
            while True:
                self._handle(self.q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _handle(self, m):
        kind = m[0]
        if kind == "start":
            _, iid, idx, n = m
            self._set_status(iid, "준비 중")
            self.tree.see(iid)
        elif kind == "progress":
            _, iid, idx, n, msg, frac, spk = m
            if frac is not None:
                # 파일 안에서의 진행률: 음성 인식 85%, 화자 구분 15%
                if msg.startswith("음성 인식"):
                    f = frac * (0.85 if spk else 1.0)
                elif msg.startswith(("화자 구분", "내 목소리")):
                    f = 0.85 + frac * 0.15
                elif msg == "완료":
                    f = 1.0
                else:
                    f = None
                if f is not None:
                    self.progress["value"] = (idx + f) / n * 1000
                    self._set_status(iid, f"{msg} {int(f * 100)}%")
                else:
                    self._set_status(iid, msg[:20])
            else:
                self._set_status(iid, msg[:20])
            self.status_var.set(f"[{idx + 1}/{n}] {self.items[iid]['path'].name} — {msg}")
        elif kind == "done":
            _, iid, r = m
            self.items[iid]["result"] = r
            self._set_status(iid, "완료")
            self.tree.selection_set(iid)
            self.on_select()
        elif kind == "error":
            _, iid, err = m
            self.items[iid]["error"] = err
            self._set_status(iid, "실패")
            self.tree.selection_set(iid)
            self.on_select()
        elif kind == "cancelled":
            self._set_status(m[1], "취소됨")
        elif kind == "finished":
            self.start_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            vals = [v["status"] for v in self.items.values()]
            ok, bad = vals.count("완료"), vals.count("실패")
            if self.cancel_ev.is_set():
                self.status_var.set(f"취소됨 — 완료 {ok}개")
            else:
                self.progress["value"] = 1000
                self.status_var.set(f"모두 끝났습니다 — 완료 {ok}개" + (f", 실패 {bad}개" if bad else ""))

    def on_close(self):
        if self.busy and not messagebox.askyesno(APP_TITLE, "변환 중입니다. 취소하고 종료할까요?"):
            return
        self.cancel_ev.set()
        self._save_settings()
        self.root.destroy()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        # --windowed 로 빌드된 exe 에서는 콘솔이 없으므로 출력을 버린다
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")
        import transcriber
        sys.exit(transcriber.main_cli(sys.argv[2:]))

    if sys.platform.startswith("win"):
        try:  # 고해상도 모니터에서 글자가 흐려지지 않게
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
