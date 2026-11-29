# -*- coding: utf-8 -*-
"""ЖД-Ассист — тренажёр регламентированных переговоров (РЖД / ИрГУПС).
Запись: sounddevice. Распознавание: faster-whisper (офлайн) / Google (запас).
Озвучка: tts_engine (edge-tts нейро+кэш / Silero / SAPI).
Проверка: по ключевым фразам (key_phrases), переменные части не проверяются.
Роли: студент, преподаватель (импорт студентов из Excel), гость."""

import json
import math
import os
import queue
import re
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from difflib import SequenceMatcher

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import tts_engine

try:
    import pyttsx3
except Exception:
    pyttsx3 = None
try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None
try:
    import speech_recognition as sr
except Exception:
    sr = None
try:
    from num2words import num2words
except Exception:
    num2words = None
try:
    import openpyxl
except Exception:
    openpyxl = None

if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if getattr(sys, "frozen", False):
    try:
        _log = open(os.path.join(BASE_DIR, "log.txt"), "a", encoding="utf-8", buffering=1)
        sys.stdout = _log
        sys.stderr = _log
        print("\n=== запуск", datetime.now(), "===")
    except Exception:
        pass

SCENARIOS_FILE = os.path.join(BASE_DIR, "scenarios.json")
SETTINGS_FILE = os.path.join(BASE_DIR, "settings.json")
STATS_FILE = os.path.join(BASE_DIR, "stats.json")
USERS_FILE = os.path.join(BASE_DIR, "users.json")

C = {
    "bg": "#EEF3FA", "card": "#FFFFFF", "border": "#DCE6F2",
    "primary": "#2E6BE6", "primary_d": "#1D55C4",
    "text": "#1B2B4B", "muted": "#6B7A99", "info_bg": "#E8F1FD",
    "red": "#D64545", "red_bg": "#FDECEC",
    "yellow": "#B7791F", "yellow_bg": "#FFF6E0",
    "green": "#2F9E6E", "green_bg": "#E9F7EF", "tile_bg": "#F4F8FD",
}
FONT = "Segoe UI"
SAMPLE_RATE = 16000
MAX_PHRASE_SEC = 15
KEY_FUZZY = 0.85
ENGINE_LABELS = {"edge": "Нейро Microsoft (интернет)",
                 "silero": "Silero (нейро, офлайн)",
                 "sapi": "Windows SAPI (офлайн)"}


def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        traceback.print_exc()


def clean_obj(o):
    """Обрезает пробелы в ключах и строковых значениях (чинит «кривые» json)."""
    if isinstance(o, dict):
        return {str(k).strip(): clean_obj(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_obj(v) for v in o]
    if isinstance(o, str):
        return o.strip()
    return o


def norm_words(text):
    t = (text or "").lower().replace("ё", "е")
    t = re.sub(r"[^a-zа-я0-9\s]", " ", t)
    if num2words is not None:
        def repl(m):
            try:
                return num2words(int(m.group()), lang="ru")
            except Exception:
                return m.group()
        t = re.sub(r"\d+", repl, t)
    return t.split()


def find_key(got, kw):
    """Ищет ключевую фразу в распознанном тексте: точно или с допуском 85%."""
    if not kw:
        return True, 1.0, None
    n, m = len(got), len(kw)
    if m <= n:
        for i in range(n - m + 1):
            if got[i:i + m] == kw:
                return True, 1.0, (i, i + m)
        best, span = 0.0, None
        for i in range(n - m + 1):
            r = SequenceMatcher(None, kw, got[i:i + m]).ratio()
            if r > best:
                best, span = r, (i, i + m)
        if best >= KEY_FUZZY:
            return True, best, span
        return False, best, None
    r = SequenceMatcher(None, kw, got).ratio()
    return (r >= KEY_FUZZY), r, None


def fmt_time(sec):
    sec = max(0, int(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ЖД-Ассист — тренажёр переговоров")
        self.geometry("1320x840")
        self.minsize(1180, 740)
        ctk.set_appearance_mode("light")
        self.configure(fg_color=C["bg"])

        self.scenarios = clean_obj(load_json(SCENARIOS_FILE, {"scenarios": []})).get("scenarios", [])
        self.settings = load_json(SETTINGS_FILE, {
            "voice_id": "", "rate": 165, "model": "base",
            "strictness": 90, "device": -1})
        self.settings.setdefault("engine", "edge")
        self.settings.setdefault("gender", "male")
        self.history = load_json(STATS_FILE, [])
        self.users = load_json(USERS_FILE, {"teacher_password": "admin", "students": []})
        self.user = None
        self.mode = "Обучение"

        self.session_id = 0
        self.running = False
        self.scenario = None
        self.role = None
        self.line_idx = 0
        self.errors = 0
        self.attempts = 0
        self.completed = 0
        self.session_start = 0.0
        self.error_items = []
        self.error_filter = "Все"
        self.last_ai_text = ""

        self.recording = False
        self.busy = False
        self.model_ready = False
        self.ptt_source = None
        self._frames = []
        self._levels = deque(maxlen=140)
        self._stream = None
        self._rec_start = 0.0
        self._closing = False
        self.whisper = None
        self.recognizer = sr.Recognizer() if sr else None
        self._fit_texts = []
        self._wrap_labels = []

        self.tts_queue = queue.Queue()
        threading.Thread(target=self._tts_loop, daemon=True).start()
        threading.Thread(target=self._load_model, daemon=True).start()
        threading.Thread(target=self._precache_loop, daemon=True).start()

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()
        self.after(150, self._show_login)

    # ================= UI =================
    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=(0, 14), pady=14)
        main.grid_rowconfigure(1, weight=1)
        main.grid_columnconfigure(0, weight=1)
        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.header_title = ctk.CTkLabel(header, text="", font=ctk.CTkFont(FONT, 24, "bold"),
                                         text_color=C["text"])
        self.header_title.pack(anchor="w")
        self.header_sub = ctk.CTkLabel(header, text="", font=ctk.CTkFont(FONT, 13),
                                       text_color=C["muted"])
        self.header_sub.pack(anchor="w")
        right = ctk.CTkFrame(header, fg_color="transparent")
        right.place(relx=1.0, rely=0.0, anchor="ne")
        ctk.CTkButton(right, text="❓  Помощь", width=110, height=34,
                      fg_color=C["card"], hover_color=C["info_bg"], text_color=C["text"],
                      border_width=1, border_color=C["border"],
                      command=self._show_help).pack(side="left", padx=6)
        self.user_chip = ctk.CTkLabel(right, text="👤  не выполнен вход",
                                      font=ctk.CTkFont(FONT, 13, "bold"), text_color=C["text"])
        self.user_chip.pack(side="left", padx=6)
        ctk.CTkButton(right, text="Сменить", width=90, height=34,
                      fg_color=C["card"], hover_color=C["info_bg"], text_color=C["text"],
                      border_width=1, border_color=C["border"],
                      command=self._switch_user).pack(side="left", padx=6)
        self.content = ctk.CTkFrame(main, fg_color="transparent")
        self.content.grid(row=1, column=0, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)
        self.pages = {}
        self.pages["trainer"] = self._build_trainer()
        self.pages["stats"] = self._build_stats()
        self.pages["scenarios"] = self._build_scenarios()
        self.pages["regs"] = self._build_regs()
        self.pages["settings"] = self._build_settings()
        self.pages["students"] = self._build_students()
        self.show_page("trainer")
        self._fix_wraps(self)

    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=232, corner_radius=0, fg_color=C["card"])
        sb.grid(row=0, column=0, sticky="ns")
        sb.grid_propagate(False)
        logo = ctk.CTkFrame(sb, fg_color="transparent")
        logo.pack(fill="x", padx=16, pady=(18, 14))
        ctk.CTkLabel(logo, text="🚆", font=ctk.CTkFont(FONT, 30)).pack(side="left")
        box = ctk.CTkFrame(logo, fg_color="transparent")
        box.pack(side="left", padx=8)
        ctk.CTkLabel(box, text="ЖД-Ассист", font=ctk.CTkFont(FONT, 18, "bold"),
                     text_color=C["text"]).pack(anchor="w")
        ctk.CTkLabel(box, text="Голосовой помощник\nдля учебных переговоров",
                     font=ctk.CTkFont(FONT, 10), text_color=C["muted"],
                     justify="left").pack(anchor="w")
        self.nav_buttons = {}
        items = [("trainer", "🎙", "Тренажёр диалогов"),
                 ("stats", "📊", "Статистика"),
                 ("scenarios", "🗂", "Сценарии"),
                 ("regs", "📖", "Регламенты"),
                 ("settings", "⚙", "Настройки"),
                 ("students", "👥", "Студенты")]
        for key, icon, label in items:
            b = ctk.CTkButton(sb, text=f"  {icon}   {label}", anchor="w", height=42,
                              corner_radius=10, fg_color="transparent",
                              hover_color=C["info_bg"], text_color=C["text"],
                              font=ctk.CTkFont(FONT, 14),
                              command=lambda k=key: self.show_page(k))
            b.pack(fill="x", padx=12, pady=3)
            self.nav_buttons[key] = b
        bottom = ctk.CTkFrame(sb, fg_color="transparent")
        bottom.pack(side="bottom", fill="x", padx=16, pady=16)
        ctk.CTkLabel(bottom, text="ИрГУПС", font=ctk.CTkFont(FONT, 13, "bold"),
                     text_color=C["text"]).pack(anchor="w")
        ctk.CTkLabel(bottom, text="Цифровые технологии\nдля железных дорог",
                     font=ctk.CTkFont(FONT, 10), text_color=C["muted"],
                     justify="left").pack(anchor="w")

    def show_page(self, key):
        if key == "students" and (not self.user or self.user.get("role") != "teacher"):
            return
        for f in self.pages.values():
            f.grid_remove()
        self.pages[key].grid(row=0, column=0, sticky="nsew")
        titles = {
            "trainer": ("Тренажёр диалогов", "Проверка по ключевым фразам регламента; переменные части свободны"),
            "stats": ("Статистика", "История сессий и сводные показатели"),
            "scenarios": ("Сценарии", "Сценарии и ключевые фразы загружаются из scenarios.json"),
            "regs": ("Регламенты", "Нормативные ссылки, используемые в сценариях"),
            "settings": ("Настройки", "Голос, модель распознавания, строгость и микрофон"),
            "students": ("Студенты", "Импорт из Excel, управление списком и паролем преподавателя"),
        }
        self.header_title.configure(text=titles[key][0])
        self.header_sub.configure(text=titles[key][1])
        for k, b in self.nav_buttons.items():
            if k == key:
                b.configure(fg_color=C["primary"], text_color="#FFFFFF",
                            hover_color=C["primary_d"])
            else:
                b.configure(fg_color="transparent", text_color=C["text"],
                            hover_color=C["info_bg"])
        if key == "stats":
            self._refresh_stats_page()
        if key == "scenarios":
            self._refresh_scenarios_page()
        if key == "students":
            self._refresh_students_page()

    def _card(self, parent, title):
        outer = ctk.CTkFrame(parent, fg_color=C["card"], corner_radius=14,
                             border_width=1, border_color=C["border"])
        ctk.CTkLabel(outer, text=title, font=ctk.CTkFont(FONT, 15, "bold"),
                     text_color=C["text"]).pack(anchor="w", padx=16, pady=(14, 6))
        body = ctk.CTkFrame(outer, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        return outer, body

    # ---------------- тренажёр ----------------
    def _build_trainer(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_columnconfigure(1, minsize=392)
        page.grid_rowconfigure(0, weight=1)
        left = ctk.CTkScrollableFrame(page, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = ctk.CTkFrame(page, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")

        card1, b1 = self._card(left, "1.  Выберите сценарий и роль")
        card1.pack(fill="x", pady=(0, 12))
        names = [s["name"] for s in self.scenarios] or ["— нет сценариев —"]
        self.scenario_menu = ctk.CTkOptionMenu(
            b1, values=names, height=42, corner_radius=10,
            fg_color=C["tile_bg"], button_color=C["primary"],
            button_hover_color=C["primary_d"], text_color=C["text"],
            dropdown_fg_color=C["card"], dropdown_text_color=C["text"],
            font=ctk.CTkFont(FONT, 13), command=self._on_scenario_change)
        self.scenario_menu.pack(fill="x")
        self.scenario_info = ctk.CTkLabel(
            b1, text="", font=ctk.CTkFont(FONT, 12), text_color=C["muted"],
            fg_color=C["info_bg"], corner_radius=10, justify="left",
            wraplength=520, anchor="w")
        self.scenario_info.pack(fill="x", pady=10, ipady=8, ipadx=10)
        ctk.CTkLabel(b1, text="Ваша роль:", font=ctk.CTkFont(FONT, 13, "bold"),
                     text_color=C["text"]).pack(anchor="w")
        self.role_seg = ctk.CTkSegmentedButton(
            b1, values=["—"], height=38, corner_radius=10,
            selected_color=C["primary"], selected_hover_color=C["primary_d"],
            unselected_color=C["tile_bg"], unselected_hover_color=C["info_bg"],
            text_color=C["text"], font=ctk.CTkFont(FONT, 13))
        self.role_seg.pack(fill="x", pady=(4, 10))
        ctk.CTkLabel(b1, text="Режим:", font=ctk.CTkFont(FONT, 13, "bold"),
                     text_color=C["text"]).pack(anchor="w")
        self.mode_seg = ctk.CTkSegmentedButton(
            b1, values=["Обучение", "Экзамен"], height=38, corner_radius=10,
            selected_color=C["primary"], selected_hover_color=C["primary_d"],
            unselected_color=C["tile_bg"], unselected_hover_color=C["info_bg"],
            text_color=C["text"], font=ctk.CTkFont(FONT, 13))
        self.mode_seg.set("Обучение")
        self.mode_seg.pack(fill="x", pady=(4, 10))
        self.start_btn = ctk.CTkButton(b1, text="▶   Начать диалог", height=44,
                                       corner_radius=10, fg_color=C["primary"],
                                       hover_color=C["primary_d"],
                                       font=ctk.CTkFont(FONT, 15, "bold"),
                                       command=self.start_session)
        self.start_btn.pack(fill="x")

        card2, b2 = self._card(left, "2.  Произнесите реплику")
        card2.pack(fill="x", pady=(0, 12))
        status_row = ctk.CTkFrame(b2, fg_color="transparent")
        status_row.pack(fill="x")
        self.status_dot = ctk.CTkLabel(status_row, text="●", text_color=C["muted"],
                                       font=ctk.CTkFont(FONT, 12))
        self.status_dot.pack(side="left")
        self.status_label = ctk.CTkLabel(status_row, text="Готов к работе",
                                         font=ctk.CTkFont(FONT, 12), text_color=C["muted"])
        self.status_label.pack(side="left", padx=6)
        ctk.CTkLabel(status_row, text=f"Макс. длительность фразы: {MAX_PHRASE_SEC} с",
                     font=ctk.CTkFont(FONT, 11), text_color=C["muted"]).pack(side="right")
        self.line_body = ctk.CTkFrame(b2, fg_color=C["tile_bg"], corner_radius=10)
        self.line_body.pack(fill="x", pady=10, ipady=6)
        ctk.CTkLabel(self.line_body, text="Выберите сценарий и роль, затем нажмите «Начать диалог».",
                     font=ctk.CTkFont(FONT, 13), text_color=C["muted"],
                     wraplength=520, justify="left").pack(padx=12, pady=10, anchor="w")
        mic_row = ctk.CTkFrame(b2, fg_color="transparent")
        mic_row.pack(pady=4)
        self.mic_btn = ctk.CTkButton(mic_row, text="🎤", width=104, height=104,
                                     corner_radius=52, fg_color=C["primary"],
                                     hover_color=C["primary_d"],
                                     font=ctk.CTkFont(FONT, 38), state="disabled")
        self.mic_btn.pack()
        self.mic_btn.bind("<ButtonPress-1>", lambda e: self.ptt_down("mouse"))
        ctk.CTkLabel(b2, text="Зажмите ПРОБЕЛ или кнопку микрофона и говорите",
                     font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack()
        self.wave = tk.Canvas(b2, height=46, bg=C["card"], highlightthickness=0)
        self.wave.pack(fill="x", pady=(8, 2))
        self.rec_time = ctk.CTkLabel(b2, text="00:00 / 00:15",
                                     font=ctk.CTkFont(FONT, 11), text_color=C["muted"])
        self.rec_time.pack(anchor="e")
        btns = ctk.CTkFrame(b2, fg_color="transparent")
        btns.pack(fill="x", pady=(6, 0))
        self.replay_btn = ctk.CTkButton(btns, text="🔊  Повторить озвучку", height=36,
                                        corner_radius=9, fg_color=C["tile_bg"],
                                        hover_color=C["info_bg"], text_color=C["text"],
                                        border_width=1, border_color=C["border"],
                                        state="disabled", command=self._replay_ai)
        self.replay_btn.pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.abort_btn = ctk.CTkButton(btns, text="⏹  Завершить сессию", height=36,
                                       corner_radius=9, fg_color=C["red_bg"],
                                       hover_color="#F8D7D7", text_color=C["red"],
                                       state="disabled", command=self.abort_session)
        self.abort_btn.pack(side="left", expand=True, fill="x")

        card3, b3 = self._card(left, "3.  Расшифровка диалога")
        card3.pack(fill="x", pady=(0, 4))
        self.transcript = ctk.CTkScrollableFrame(b3, fg_color=C["tile_bg"],
                                                 corner_radius=10, height=210)
        self.transcript.pack(fill="x")
        self.transcript_placeholder = ctk.CTkLabel(
            self.transcript, text="📄\nПосле начала диалога здесь появится текст реплик",
            font=ctk.CTkFont(FONT, 12), text_color=C["muted"], justify="center")
        self.transcript_placeholder.pack(pady=26)

        card4, b4 = self._card(right, "4.  Результаты анализа")
        card4.pack(fill="x", pady=(0, 12))
        self.alert_banner = ctk.CTkLabel(b4, text="Ошибок пока нет",
                                         font=ctk.CTkFont(FONT, 12, "bold"),
                                         text_color=C["green"], fg_color=C["green_bg"],
                                         corner_radius=10, justify="left",
                                         wraplength=330, anchor="w")
        self.alert_banner.pack(fill="x", ipady=8, ipadx=10)
        self.err_filter = ctk.CTkSegmentedButton(
            b4, values=["Все", "Критические", "Рекомендации"], height=32,
            corner_radius=9, selected_color=C["primary"],
            unselected_color=C["tile_bg"], text_color=C["text"],
            font=ctk.CTkFont(FONT, 12), command=self._on_err_filter)
        self.err_filter.set("Все")
        self.err_filter.pack(fill="x", pady=8)
        self.err_list = ctk.CTkScrollableFrame(b4, fg_color="transparent", height=280)
        self.err_list.pack(fill="x")

        card5, b5 = self._card(right, "5.  Статистика текущей сессии")
        card5.pack(fill="x")
        tiles = ctk.CTkFrame(b5, fg_color="transparent")
        tiles.pack(fill="x")
        for i in range(4):
            tiles.grid_columnconfigure(i, weight=1)
        self.tile_errors = self._tile(tiles, 0, "0", "Ошибки", C["red_bg"], C["red"])
        self.tile_phrases = self._tile(tiles, 1, "0", "Всего фраз", C["info_bg"], C["primary"])
        self.tile_acc = self._tile(tiles, 2, "100%", "Соответствие", C["green_bg"], C["green"])
        self.tile_dur = self._tile(tiles, 3, "00:00", "Длительность", C["tile_bg"], C["text"])
        ctk.CTkButton(b5, text="📊  Перейти к полной статистике  →", height=38,
                      corner_radius=9, fg_color=C["tile_bg"], hover_color=C["info_bg"],
                      text_color=C["text"], border_width=1, border_color=C["border"],
                      command=lambda: self.show_page("stats")).pack(fill="x", pady=(10, 0))
        if self.scenarios:
            self._on_scenario_change(self.scenarios[0]["name"])
        return page

    def _tile(self, parent, col, value, caption, bg, fg):
        f = ctk.CTkFrame(parent, fg_color=bg, corner_radius=10)
        f.grid(row=0, column=col, sticky="nsew", padx=3)
        v = ctk.CTkLabel(f, text=value, font=ctk.CTkFont(FONT, 20, "bold"), text_color=fg)
        v.pack(pady=(10, 0))
        ctk.CTkLabel(f, text=caption, font=ctk.CTkFont(FONT, 10),
                     text_color=C["muted"]).pack(pady=(0, 10))
        return v

    # ---------------- прочие страницы ----------------
    def _build_stats(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        card, body = self._card(page, "Сводка")
        card.pack(fill="x", pady=(0, 12))
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x")
        ctk.CTkLabel(row, text="Фильтр:", font=ctk.CTkFont(FONT, 12),
                     text_color=C["muted"]).pack(side="left")
        self.stats_filter = ctk.CTkOptionMenu(row, values=["Все"], height=32, width=260,
                                              fg_color=C["tile_bg"], button_color=C["primary"],
                                              text_color=C["text"], dropdown_fg_color=C["card"],
                                              dropdown_text_color=C["text"],
                                              command=lambda v: self._refresh_stats_page())
        self.stats_filter.pack(side="left", padx=8)
        self.stats_summary = ctk.CTkLabel(body, text="", font=ctk.CTkFont(FONT, 14),
                                          text_color=C["text"], justify="left")
        self.stats_summary.pack(anchor="w", pady=(8, 0))
        card2, body2 = self._card(page, "История сессий")
        card2.pack(fill="both", expand=True)
        self.stats_list = ctk.CTkScrollableFrame(body2, fg_color=C["tile_bg"], corner_radius=10)
        self.stats_list.pack(fill="both", expand=True)
        ctk.CTkButton(body2, text="🗑  Очистить историю", height=34, width=180,
                      corner_radius=9, fg_color=C["red_bg"], hover_color="#F8D7D7",
                      text_color=C["red"], command=self._clear_history).pack(pady=(8, 0), anchor="e")
        return page

    def _build_scenarios(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        card, body = self._card(page, "Сценарии из scenarios.json")
        card.pack(fill="both", expand=True)
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(row, text=f"Файл: {SCENARIOS_FILE}", font=ctk.CTkFont(FONT, 11),
                     text_color=C["muted"]).pack(side="left")
        ctk.CTkButton(row, text="🔄  Обновить из файла", height=32, width=170,
                      corner_radius=9, fg_color=C["primary"], hover_color=C["primary_d"],
                      command=self._reload_scenarios).pack(side="right")
        self.scen_list = ctk.CTkScrollableFrame(body, fg_color="transparent")
        self.scen_list.pack(fill="both", expand=True)
        return page

    def _build_regs(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        card, body = self._card(page, "Нормативные ссылки")
        card.pack(fill="both", expand=True)
        self.regs_list = ctk.CTkScrollableFrame(body, fg_color="transparent")
        self.regs_list.pack(fill="both", expand=True)
        self._refresh_regs()
        return page

    def _build_students(self):
        page = ctk.CTkScrollableFrame(self.content, fg_color="transparent")
        card, body = self._card(page, "Импорт студентов из Excel")
        card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(body, text="Три столбца: Группа | ФИО | Пароль (необязательно). "
                                "Заголовок распознаётся автоматически. Формат .xlsx.",
                     font=ctk.CTkFont(FONT, 12), text_color=C["muted"],
                     justify="left", wraplength=760).pack(anchor="w")
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", pady=8)
        ctk.CTkButton(row, text="📥  Загрузить Excel", height=38, width=180,
                      corner_radius=9, fg_color=C["primary"], hover_color=C["primary_d"],
                      command=self._import_excel).pack(side="left")
        self.import_status = ctk.CTkLabel(row, text="", font=ctk.CTkFont(FONT, 12),
                                          text_color=C["muted"])
        self.import_status.pack(side="left", padx=12)
        card2, body2 = self._card(page, "Добавить вручную")
        card2.pack(fill="x", pady=(0, 12))
        grid = ctk.CTkFrame(body2, fg_color="transparent")
        grid.pack(fill="x")
        for i in range(3):
            grid.grid_columnconfigure(i, weight=1)
        self.add_group = ctk.CTkEntry(grid, placeholder_text="Группа", height=36)
        self.add_group.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.add_name = ctk.CTkEntry(grid, placeholder_text="ФИО", height=36)
        self.add_name.grid(row=0, column=1, sticky="ew", padx=6)
        self.add_pass = ctk.CTkEntry(grid, placeholder_text="Пароль (необязательно)", height=36)
        self.add_pass.grid(row=0, column=2, sticky="ew", padx=(6, 0))
        ctk.CTkButton(body2, text="➕  Добавить студента", height=36, width=180,
                      corner_radius=9, fg_color=C["tile_bg"], hover_color=C["info_bg"],
                      text_color=C["text"], border_width=1, border_color=C["border"],
                      command=self._add_student_manual).pack(anchor="w", pady=(8, 0))
        card3, body3 = self._card(page, "Список студентов")
        card3.pack(fill="x", pady=(0, 12))
        self.students_list = ctk.CTkScrollableFrame(body3, fg_color=C["tile_bg"],
                                                    corner_radius=10, height=260)
        self.students_list.pack(fill="x")
        card4, body4 = self._card(page, "Пароль преподавателя")
        card4.pack(fill="x", pady=(0, 4))
        row4 = ctk.CTkFrame(body4, fg_color="transparent")
        row4.pack(fill="x")
        self.new_tpass = ctk.CTkEntry(row4, placeholder_text="Новый пароль преподавателя",
                                      height=36, show="•")
        self.new_tpass.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(row4, text="Сохранить", height=36, width=120, corner_radius=9,
                      fg_color=C["primary"], hover_color=C["primary_d"],
                      command=self._change_tpass).pack(side="left")
        ctk.CTkLabel(body4, text="По умолчанию: admin", font=ctk.CTkFont(FONT, 11),
                     text_color=C["muted"]).pack(anchor="w", pady=(6, 0))
        return page

    def _build_settings(self):
        page = ctk.CTkScrollableFrame(self.content, fg_color="transparent")
        card, body = self._card(page, "Распознавание речи")
        card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(body, text="Модель Whisper (офлайн). «small» точнее, но дольше загружается.",
                     font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(anchor="w")
        self.model_menu = ctk.CTkOptionMenu(
            body, values=["tiny", "base", "small", "medium"], height=38,
            fg_color=C["tile_bg"], button_color=C["primary"], text_color=C["text"],
            dropdown_fg_color=C["card"], dropdown_text_color=C["text"],
            command=self._on_model_change)
        self.model_menu.set(self.settings.get("model", "base"))
        self.model_menu.pack(fill="x", pady=6)
        ctk.CTkLabel(body, text="Строгость: минимальная доля ключевых фраз "
                                "(если ключей нет — совпадение всей фразы):",
                     font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(anchor="w", pady=(8, 0))
        self.strict_label = ctk.CTkLabel(body, text=f"{self.settings['strictness']}%",
                                         font=ctk.CTkFont(FONT, 13, "bold"), text_color=C["text"])
        self.strict_label.pack(anchor="w")
        self.strict_slider = ctk.CTkSlider(body, from_=70, to=100, number_of_steps=30,
                                           command=self._on_strict_change)
        self.strict_slider.set(self.settings["strictness"])
        self.strict_slider.pack(fill="x", pady=4)
        card2, body2 = self._card(page, "Озвучка")
        card2.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(body2, text="Движок озвучки:", font=ctk.CTkFont(FONT, 12),
                     text_color=C["muted"]).pack(anchor="w")
        self.engine_menu = ctk.CTkOptionMenu(
            body2, values=list(ENGINE_LABELS.values()), height=38,
            fg_color=C["tile_bg"], button_color=C["primary"], text_color=C["text"],
            dropdown_fg_color=C["card"], dropdown_text_color=C["text"],
            command=self._on_engine_change)
        self.engine_menu.set(ENGINE_LABELS.get(self.settings.get("engine", "edge"),
                                               ENGINE_LABELS["edge"]))
        self.engine_menu.pack(fill="x", pady=6)
        ctk.CTkLabel(body2, text="Голос:", font=ctk.CTkFont(FONT, 12),
                     text_color=C["muted"]).pack(anchor="w")
        self.gender_seg = ctk.CTkSegmentedButton(
            body2, values=["Мужской", "Женский"], height=36, corner_radius=9,
            selected_color=C["primary"], unselected_color=C["tile_bg"],
            text_color=C["text"], command=self._on_gender_change)
        self.gender_seg.set("Мужской" if self.settings.get("gender") == "male" else "Женский")
        self.gender_seg.pack(fill="x", pady=4)
        self.engine_hint = ctk.CTkLabel(body2, text="", font=ctk.CTkFont(FONT, 11),
                                        text_color=C["muted"], justify="left", wraplength=700)
        self.engine_hint.pack(anchor="w", pady=(2, 6))
        ctk.CTkLabel(body2, text="Скорость речи:", font=ctk.CTkFont(FONT, 12),
                     text_color=C["muted"]).pack(anchor="w", pady=(8, 0))
        self.rate_slider = ctk.CTkSlider(body2, from_=100, to=230, number_of_steps=26,
                                         command=self._on_rate_change)
        self.rate_slider.set(self.settings["rate"])
        self.rate_slider.pack(fill="x", pady=4)
        ctk.CTkLabel(body2, text="Точный голос SAPI (для движка Windows):",
                     font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(anchor="w")
        self.voice_menu = ctk.CTkOptionMenu(body2, values=["—"], height=38,
                                            fg_color=C["tile_bg"], button_color=C["primary"],
                                            text_color=C["text"], dropdown_fg_color=C["card"],
                                            dropdown_text_color=C["text"],
                                            command=self._on_voice_change)
        self.voice_menu.pack(fill="x", pady=6)
        self.voice_warn = ctk.CTkLabel(body2, text="", font=ctk.CTkFont(FONT, 11),
                                       text_color=C["yellow"], justify="left", wraplength=700)
        self.voice_warn.pack(anchor="w")
        self._fill_voices()
        self._update_engine_hint()
        card3, body3 = self._card(page, "Микрофон")
        card3.pack(fill="x", pady=(0, 12))
        devs = ["По умолчанию"]
        self._dev_indices = [-1]
        try:
            for i, d in enumerate(sd.query_devices()):
                if d.get("max_input_channels", 0) > 0:
                    devs.append(f"{i}: {d['name']}")
                    self._dev_indices.append(i)
        except Exception:
            pass
        self.dev_menu = ctk.CTkOptionMenu(body3, values=devs, height=38,
                                          fg_color=C["tile_bg"], button_color=C["primary"],
                                          text_color=C["text"], dropdown_fg_color=C["card"],
                                          dropdown_text_color=C["text"],
                                          command=self._on_dev_change)
        cur = self.settings.get("device", -1)
        if cur in self._dev_indices:
            self.dev_menu.set(devs[self._dev_indices.index(cur)])
        self.dev_menu.pack(fill="x", pady=6)
        self._dev_names = devs
        return page

    # ================= вход / роли =================
    def _show_login(self):
        win = ctk.CTkToplevel(self)
        win.title("Вход — ЖД-Ассист")
        win.geometry("480x430")
        win.transient(self)
        win.grab_set()
        win.configure(fg_color=C["card"])
        win.protocol("WM_DELETE_WINDOW", self._on_close)
        ctk.CTkLabel(win, text="🚆  ЖД-Ассист", font=ctk.CTkFont(FONT, 22, "bold"),
                     text_color=C["text"]).pack(pady=(20, 2))
        ctk.CTkLabel(win, text="Выберите роль для входа", font=ctk.CTkFont(FONT, 13),
                     text_color=C["muted"]).pack()
        seg = ctk.CTkSegmentedButton(win, values=["Студент", "Преподаватель"], height=38,
                                     selected_color=C["primary"], unselected_color=C["tile_bg"],
                                     text_color=C["text"])
        seg.set("Студент")
        seg.pack(fill="x", padx=30, pady=12)
        body = ctk.CTkFrame(win, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=30)
        stu = ctk.CTkFrame(body, fg_color="transparent")
        groups = sorted({s["group"] for s in self.users["students"]})
        self._lg_group = ctk.CTkOptionMenu(stu, values=groups or ["— нет групп —"], height=38,
                                           fg_color=C["tile_bg"], button_color=C["primary"],
                                           text_color=C["text"], dropdown_fg_color=C["card"],
                                           dropdown_text_color=C["text"],
                                           command=lambda g: self._lg_names(g))
        self._lg_group.pack(fill="x", pady=4)
        self._lg_name = ctk.CTkOptionMenu(stu, values=["— нет студентов —"], height=38,
                                          fg_color=C["tile_bg"], button_color=C["primary"],
                                          text_color=C["text"], dropdown_fg_color=C["card"],
                                          dropdown_text_color=C["text"])
        self._lg_name.pack(fill="x", pady=4)
        self._lg_pass = ctk.CTkEntry(stu, placeholder_text="Пароль (если задан)", height=38, show="•")
        self._lg_pass.pack(fill="x", pady=4)
        if groups:
            self._lg_names(groups[0])
        ctk.CTkButton(stu, text="Продолжить как гость", height=32,
                      fg_color="transparent", hover_color=C["info_bg"],
                      text_color=C["muted"],
                      command=lambda: self._login_apply(
                          {"group": "—", "name": "Гость", "role": "guest"}, win)).pack(pady=(6, 0))
        tea = ctk.CTkFrame(body, fg_color="transparent")
        self._lg_tpass = ctk.CTkEntry(tea, placeholder_text="Пароль преподавателя", height=38, show="•")
        self._lg_tpass.pack(fill="x", pady=4)
        ctk.CTkLabel(tea, text="По умолчанию: admin (меняется на странице «Студенты»)",
                     font=ctk.CTkFont(FONT, 11), text_color=C["muted"]).pack(anchor="w")
        err = ctk.CTkLabel(win, text="", font=ctk.CTkFont(FONT, 12), text_color=C["red"])
        err.pack(pady=(4, 0))

        def switch(mode):
            stu.pack_forget()
            tea.pack_forget()
            if mode == "Студент":
                stu.pack(fill="both", expand=True)
            else:
                tea.pack(fill="both", expand=True)
        seg.configure(command=switch)
        switch("Студент")

        def do_login():
            if seg.get() == "Студент":
                g, n = self._lg_group.get(), self._lg_name.get()
                rec = next((s for s in self.users["students"]
                            if s["group"] == g and s["name"] == n), None)
                if rec is None:
                    err.configure(text="Студенты не загружены. Войдите как гость или "
                                       "попросите преподавателя импортировать Excel.")
                    return
                if rec.get("password") and self._lg_pass.get() != rec["password"]:
                    err.configure(text="Неверный пароль студента.")
                    return
                self._login_apply({"group": g, "name": n, "role": "student"}, win)
            else:
                if self._lg_tpass.get() != self.users.get("teacher_password", "admin"):
                    err.configure(text="Неверный пароль преподавателя.")
                    return
                self._login_apply({"group": "—", "name": "Преподаватель", "role": "teacher"}, win)
        ctk.CTkButton(win, text="Войти", height=42, corner_radius=10,
                      fg_color=C["primary"], hover_color=C["primary_d"],
                      font=ctk.CTkFont(FONT, 15, "bold"), command=do_login).pack(
            fill="x", padx=30, pady=14)

    def _lg_names(self, group):
        names = [s["name"] for s in self.users["students"] if s["group"] == group]
        self._lg_name.configure(values=names or ["— нет студентов —"])
        self._lg_name.set(names[0] if names else "— нет студентов —")

    def _login_apply(self, user, win):
        self.user = user
        win.destroy()
        role_label = {"student": "студент", "teacher": "преподаватель", "guest": "гость"}[user["role"]]
        self.user_chip.configure(text=f"👤  {user['name']} ({user['group']}) • {role_label}")
        if user["role"] == "teacher":
            self.nav_buttons["students"].pack(fill="x", padx=12, pady=3)
        else:
            self.nav_buttons["students"].pack_forget()
        self._refresh_stats_page()
        self.show_page("trainer")

    def _switch_user(self):
        if self.running:
            self.abort_session()
        self._show_login()

    def _user_key(self):
        if not self.user:
            return "Гость"
        return f"{self.user['group']} / {self.user['name']}"

    # ================= студенты / Excel =================
    def _import_excel(self):
        if not self.user or self.user.get("role") != "teacher":
            return
        if openpyxl is None:
            messagebox.showerror("Нет openpyxl", "Установите: pip install openpyxl")
            return
        path = filedialog.askopenfilename(
            title="Выберите Excel со студентами",
            filetypes=[("Excel", "*.xlsx *.xlsm"), ("Все файлы", "*.*")])
        if not path:
            return
        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb.active
            rows = list(ws.iter_rows(values_only=True))
            wb.close()
            if rows:
                first = [str(c).strip().lower() if c is not None else "" for c in rows[0]]
                if any(("групп" in c) or ("фио" in c) or ("парол" in c) for c in first):
                    rows = rows[1:]
            added = 0
            for r in rows:
                if not r or len(r) < 2:
                    continue
                g = str(r[0]).strip() if r[0] is not None else ""
                n = str(r[1]).strip() if r[1] is not None else ""
                p = str(r[2]).strip() if len(r) > 2 and r[2] is not None else ""
                if not g or not n:
                    continue
                rec = next((s for s in self.users["students"]
                            if s["group"] == g and s["name"] == n), None)
                if rec:
                    rec["password"] = p
                else:
                    self.users["students"].append({"group": g, "name": n, "password": p})
                    added += 1
            save_json(USERS_FILE, self.users)
            self.import_status.configure(
                text=f"Обработано строк: {len(rows)}, новых студентов: {added}")
            self._refresh_students_page()
        except Exception as ex:
            traceback.print_exc()
            messagebox.showerror("Ошибка импорта", str(ex))

    def _add_student_manual(self):
        g = self.add_group.get().strip()
        n = self.add_name.get().strip()
        p = self.add_pass.get().strip()
        if not g or not n:
            messagebox.showwarning("Пустые поля", "Заполните группу и ФИО.")
            return
        rec = next((s for s in self.users["students"]
                    if s["group"] == g and s["name"] == n), None)
        if rec:
            rec["password"] = p
        else:
            self.users["students"].append({"group": g, "name": n, "password": p})
        save_json(USERS_FILE, self.users)
        self.add_group.delete(0, "end")
        self.add_name.delete(0, "end")
        self.add_pass.delete(0, "end")
        self._refresh_students_page()

    def _del_student(self, group, name):
        if not messagebox.askyesno("Удалить", f"Удалить студента {name} ({group})?"):
            return
        self.users["students"] = [s for s in self.users["students"]
                                  if not (s["group"] == group and s["name"] == name)]
        save_json(USERS_FILE, self.users)
        self._refresh_students_page()

    def _change_tpass(self):
        v = self.new_tpass.get().strip()
        if not v:
            messagebox.showwarning("Пустой пароль", "Введите новый пароль преподавателя.")
            return
        self.users["teacher_password"] = v
        save_json(USERS_FILE, self.users)
        self.new_tpass.delete(0, "end")
        messagebox.showinfo("Сохранено", "Пароль преподавателя обновлён.")

    def _refresh_students_page(self):
        for w in self.students_list.winfo_children():
            w.destroy()
        studs = sorted(self.users["students"], key=lambda s: (s["group"], s["name"]))
        if not studs:
            ctk.CTkLabel(self.students_list, text="Список пуст. Загрузите Excel или добавьте вручную.",
                         font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(pady=20)
            return
        for s in studs:
            f = ctk.CTkFrame(self.students_list, fg_color=C["card"], corner_radius=9,
                             border_width=1, border_color=C["border"])
            f.pack(fill="x", pady=3, padx=4)
            ctk.CTkLabel(f, text=f"{s['group']}  •  {s['name']}",
                         font=ctk.CTkFont(FONT, 13, "bold"), text_color=C["text"]).pack(
                side="left", padx=12, pady=8)
            ctk.CTkLabel(f, text="пароль: " + ("есть" if s.get("password") else "нет"),
                         font=ctk.CTkFont(FONT, 11), text_color=C["muted"]).pack(side="left")
            ctk.CTkButton(f, text="✖", width=32, height=28, corner_radius=8,
                          fg_color=C["red_bg"], hover_color="#F8D7D7", text_color=C["red"],
                          command=lambda g=s["group"], n=s["name"]: self._del_student(g, n)).pack(
                side="right", padx=8, pady=6)

    # ================= настройки =================
    def _save_settings(self):
        save_json(SETTINGS_FILE, self.settings)

    def _on_model_change(self, value):
        self.settings["model"] = value
        self._save_settings()
        self.model_ready = False
        self.whisper = None
        self.set_status("Загрузка модели распознавания…", C["yellow"])
        threading.Thread(target=self._load_model, daemon=True).start()

    def _on_strict_change(self, value):
        self.settings["strictness"] = int(value)
        self.strict_label.configure(text=f"{int(value)}%")
        self._save_settings()

    def _on_rate_change(self, value):
        self.settings["rate"] = int(value)
        self._save_settings()

    def _on_voice_change(self, value):
        self.settings["voice_id"] = getattr(self, "_voice_ids", {}).get(value, "")
        self._save_settings()

    def _on_engine_change(self, label):
        key = {v: k for k, v in ENGINE_LABELS.items()}[label]
        self.settings["engine"] = key
        self._save_settings()
        self._update_engine_hint()
        if key == "edge":
            threading.Thread(target=self._precache_loop, daemon=True).start()

    def _on_gender_change(self, value):
        self.settings["gender"] = "male" if value == "Мужской" else "female"
        self._save_settings()
        if self.settings.get("engine") == "sapi":
            self._pick_sapi_gender()
        if self.settings.get("engine") == "edge":
            threading.Thread(target=self._precache_loop, daemon=True).start()

    def _pick_sapi_gender(self):
        want = self.settings.get("gender", "male")
        male = ("PAVEL", "ALEKSANDR", "ALEXANDER", "DMITRI", "DMITRY", "EUGENE", "MALE")
        female = ("IRINA", "ANNA", "SVETLANA", "ELENA", "FEMALE", "BAYA", "XENIA")
        marks = male if want == "male" else female
        for name, vid in getattr(self, "_voice_ids", {}).items():
            blob = (name + vid).upper()
            if ("RU" in blob or "RUSSIAN" in blob) and any(m in blob for m in marks):
                self.settings["voice_id"] = vid
                self.voice_menu.set(name)
                self._save_settings()
                return

    def _update_engine_hint(self):
        hints = {
            "edge": "Нейроголоса Microsoft: мужской Dmitry, женский Svetlana. Интернет нужен "
                    "только при первой озвучке фразы; кэш tts_cache дальше работает офлайн.",
            "silero": "Офлайн-нейросеть Silero: мужской aidar, женский baya. Нужен pip install torch "
                      "и интернет при первом запуске (скачивание модели).",
            "sapi": "Голоса Windows (офлайн, качество ниже). Русский голос ставится в ОС или RHVoice.",
        }
        self.engine_hint.configure(text=hints.get(self.settings.get("engine", "edge"), ""))

    def _on_dev_change(self, value):
        idx = self._dev_indices[0]
        for i, name in enumerate(getattr(self, "_dev_names", [])):
            if name == value:
                idx = self._dev_indices[i]
        self.settings["device"] = idx
        self._save_settings()

    def _fill_voices(self):
        self._voice_ids = {}
        names, ru_found = [], False
        if pyttsx3:
            try:
                eng = pyttsx3.init()
                for v in eng.getProperty("voices"):
                    names.append(v.name)
                    self._voice_ids[v.name] = v.id
                    blob = (v.id + " " + v.name).upper()
                    if "RU" in blob or "RUSSIAN" in blob or "IRINA" in blob or "PAVEL" in blob:
                        ru_found = True
                try:
                    eng.stop()
                except Exception:
                    pass
            except Exception:
                traceback.print_exc()
        if not names:
            names = ["— голоса не найдены —"]
        self.voice_menu.configure(values=names)
        saved = self.settings.get("voice_id", "")
        chosen = next((n for n, i in self._voice_ids.items() if i == saved), None)
        if not chosen:
            chosen = next((n for n, i in self._voice_ids.items()
                           if "RU" in (i + n).upper()), names[0])
            self.settings["voice_id"] = self._voice_ids.get(chosen, "")
        self.voice_menu.set(chosen)
        if not ru_found:
            self.voice_warn.configure(
                text="⚠ Русский голос не найден. Добавьте его: Параметры Windows → "
                     "Время и язык → Речь → Добавить голос (Русский), либо установите RHVoice.")

    # ================= сценарии / регламенты =================
    def _on_scenario_change(self, name):
        self.scenario = next((s for s in self.scenarios if s["name"] == name), None)
        if not self.scenario:
            return
        self.scenario_info.configure(
            text=f"ℹ  {self.scenario.get('description', '')}\n"
                 f"Реплик в диалоге: {len(self.scenario['dialogue'])}")
        roles = self.scenario["roles"]
        self.role_seg.configure(values=roles)
        self.role_seg.set(roles[0])

    def _reload_scenarios(self):
        self.scenarios = clean_obj(load_json(SCENARIOS_FILE, {"scenarios": []})).get("scenarios", [])
        names = [s["name"] for s in self.scenarios] or ["— нет сценариев —"]
        self.scenario_menu.configure(values=names)
        self.scenario_menu.set(names[0])
        self._on_scenario_change(names[0])
        self._refresh_scenarios_page()
        self._refresh_regs()

    def _refresh_scenarios_page(self):
        for w in self.scen_list.winfo_children():
            w.destroy()
        if not self.scenarios:
            ctk.CTkLabel(self.scen_list, text="Файл scenarios.json не найден или пуст.",
                         text_color=C["muted"]).pack(pady=20)
            return
        for s in self.scenarios:
            f = ctk.CTkFrame(self.scen_list, fg_color=C["tile_bg"], corner_radius=10)
            f.pack(fill="x", pady=5, padx=4)
            ctk.CTkLabel(f, text=s["name"], font=ctk.CTkFont(FONT, 14, "bold"),
                         text_color=C["text"]).pack(anchor="w", padx=12, pady=(10, 0))
            ctk.CTkLabel(f, text=s.get("description", ""), font=ctk.CTkFont(FONT, 12),
                         text_color=C["muted"], wraplength=760, justify="left").pack(
                anchor="w", padx=12)
            nkeys = sum(len(l.get("key_phrases") or []) for l in s["dialogue"])
            ctk.CTkLabel(f, text="Роли: " + ", ".join(s["roles"]) +
                         f"   •   Реплик: {len(s['dialogue'])}   •   Ключевых фраз: {nkeys}",
                         font=ctk.CTkFont(FONT, 12), text_color=C["primary"]).pack(
                anchor="w", padx=12, pady=(2, 10))
            self._fix_wraps(f)

    def _refresh_regs(self):
        for w in self.regs_list.winfo_children():
            w.destroy()
        refs = {}
        for s in self.scenarios:
            for line in s["dialogue"]:
                r = line.get("regulation")
                if r:
                    refs.setdefault(r, set()).add(s["name"])
        if not refs:
            ctk.CTkLabel(self.regs_list, text="В сценариях нет ссылок на регламенты.",
                         text_color=C["muted"]).pack(pady=20)
            return
        for r, names in sorted(refs.items()):
            f = ctk.CTkFrame(self.regs_list, fg_color=C["tile_bg"], corner_radius=10)
            f.pack(fill="x", pady=4, padx=4)
            ctk.CTkLabel(f, text="📖  " + r, font=ctk.CTkFont(FONT, 13, "bold"),
                         text_color=C["text"]).pack(anchor="w", padx=12, pady=(8, 0))
            ctk.CTkLabel(f, text="Сценарии: " + ", ".join(sorted(names)),
                         font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(
                anchor="w", padx=12, pady=(0, 8))

    def _refresh_stats_page(self):
        teacher = self.user and self.user.get("role") == "teacher"
        if teacher:
            keys = sorted({h.get("user", "Гость") for h in self.history})
            self.stats_filter.configure(values=["Все"] + keys, state="normal")
            cur = self.stats_filter.get()
            if cur not in ["Все"] + keys:
                self.stats_filter.set("Все")
            sel = self.stats_filter.get()
            data = self.history if sel == "Все" else [h for h in self.history
                                                     if h.get("user", "Гость") == sel]
        else:
            me = self._user_key()
            self.stats_filter.configure(values=[me], state="disabled")
            self.stats_filter.set(me)
            data = [h for h in self.history if h.get("user", "Гость") == me]
        n = len(data)
        errs = sum(h.get("errors", 0) for h in data)
        accs = [h.get("accuracy", 0) for h in data]
        avg = round(sum(accs) / n) if n else 0
        self.stats_summary.configure(
            text=f"Сессий: {n}    •    Всего ошибок: {errs}    •    "
                 f"Среднее соответствие регламенту: {avg}%")
        for w in self.stats_list.winfo_children():
            w.destroy()
        if not data:
            ctk.CTkLabel(self.stats_list, text="История пуста. Проведите первую сессию.",
                         text_color=C["muted"]).pack(pady=20)
            return
        for h in reversed(data):
            f = ctk.CTkFrame(self.stats_list, fg_color=C["card"], corner_radius=10,
                             border_width=1, border_color=C["border"])
            f.pack(fill="x", pady=4, padx=4)
            ctk.CTkLabel(f, text=f"{h.get('date', '')}   •   {h.get('user', 'Гость')}   •   "
                                 f"{h.get('scenario', '')}   •   роль: {h.get('role', '')}   •   "
                                 f"режим: {h.get('mode', 'Обучение')}",
                         font=ctk.CTkFont(FONT, 12, "bold"), text_color=C["text"]).pack(
                anchor="w", padx=12, pady=(8, 0))
            ctk.CTkLabel(f, text=f"Ошибки: {h.get('errors', 0)}   •   Попытки: {h.get('attempts', 0)}"
                                 f"   •   Соответствие: {h.get('accuracy', 0)}%"
                                 f"   •   Длительность: {fmt_time(h.get('duration', 0))}",
                         font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(
                anchor="w", padx=12, pady=(0, 8))

    def _clear_history(self):
        if messagebox.askyesno("Очистить историю", "Удалить все сохранённые сессии?"):
            self.history = []
            save_json(STATS_FILE, self.history)
            self._refresh_stats_page()

    # ================= сессия =================
    def start_session(self):
        if not self.scenario:
            messagebox.showwarning("Нет сценария", "Добавьте сценарии в scenarios.json.")
            return
        self.role = self.role_seg.get()
        self.mode = self.mode_seg.get()
        self.session_id += 1
        self.running = True
        self.line_idx = 0
        self.errors = 0
        self.attempts = 0
        self.completed = 0
        self.error_items = []
        self.session_start = time.time()
        self.last_ai_text = ""
        for w in self.transcript.winfo_children():
            w.destroy()
        self._render_errors()
        self._update_tiles()
        self.start_btn.configure(state="disabled")
        self.scenario_menu.configure(state="disabled")
        self.role_seg.configure(state="disabled")
        self.mode_seg.configure(state="disabled")
        self.abort_btn.configure(state="normal")
        self._process_line()

    def _process_line(self):
        if not self.running:
            return
        if self.line_idx >= len(self.scenario["dialogue"]):
            self.finish_session()
            return
        line = self.scenario["dialogue"][self.line_idx]
        for w in self.line_body.winfo_children():
            w.destroy()
        is_user = line["role"] == self.role
        exam_live = self.mode == "Экзамен"
        chip_bg = C["info_bg"] if is_user else C["tile_bg"]
        chip_fg = C["primary"] if is_user else C["muted"]
        head = ctk.CTkLabel(self.line_body,
                            text=("👤  Ваша реплика — " if is_user else "🤖  Собеседник — ")
                                 + line["role"],
                            font=ctk.CTkFont(FONT, 12, "bold"), text_color=chip_fg,
                            fg_color=chip_bg, corner_radius=8)
        head.pack(anchor="w", padx=12, pady=(10, 4), ipadx=8, ipady=3)
        if is_user and exam_live:
            ctk.CTkLabel(self.line_body,
                         text="🎤 Произнесите реплику. Текст и ключевые фразы скрыты до конца экзамена.",
                         font=ctk.CTkFont(FONT, 13), text_color=C["muted"],
                         wraplength=520, justify="left").pack(padx=12, pady=(0, 10), anchor="w")
        else:
            self._colored_text(self.line_body, [(line["text"], "ok")], size=14)
            keys = line.get("key_phrases") or []
            if is_user and keys:
                ctk.CTkLabel(self.line_body, text="Ключевые фразы (обязательны):",
                             font=ctk.CTkFont(FONT, 11, "bold"),
                             text_color=C["muted"]).pack(anchor="w", padx=12)
                self._colored_text(self.line_body, [(" • ".join(keys), "key")], size=12)
        if is_user:
            self._set_mic_enabled(True)
            self.set_status("Экзамен: зажмите пробел и произнесите реплику" if exam_live
                            else "Зажмите пробел и произнесите реплику", C["primary"])
        else:
            self._set_mic_enabled(False)
            self.last_ai_text = line["text"]
            self.replay_btn.configure(state="normal")
            self.set_status("Озвучивание реплики собеседника…", C["yellow"])
            self.tts_queue.put((line["text"], self.session_id, self._after_ai_line))

    def _after_ai_line(self):
        if not self.running:
            return
        self.completed += 1
        self._add_transcript(self.scenario["dialogue"][self.line_idx]["role"],
                             self.scenario["dialogue"][self.line_idx]["text"], True)
        self.line_idx += 1
        self._update_tiles()
        self._process_line()

    def _replay_ai(self):
        if self.last_ai_text:
            self.tts_queue.put((self.last_ai_text, self.session_id, None))

    def abort_session(self):
        if self.recording:
            self._stop_recording(discard=True)
        self.finish_session(aborted=True)

    def finish_session(self, aborted=False):
        if not self.running:
            return
        self.running = False
        self.session_id += 1
        self._set_mic_enabled(False)
        self.replay_btn.configure(state="disabled")
        self.abort_btn.configure(state="disabled")
        self.start_btn.configure(state="normal")
        self.scenario_menu.configure(state="normal")
        self.role_seg.configure(state="normal")
        self.mode_seg.configure(state="normal")
        dur = time.time() - self.session_start
        acc = round(100 * (self.attempts - self.errors) / self.attempts) if self.attempts else 100
        self._update_tiles()
        self._render_errors()
        self.history.append({
            "date": datetime.now().strftime("%d.%m.%Y %H:%M"),
            "user": self._user_key(),
            "scenario": self.scenario["name"], "role": self.role, "mode": self.mode,
            "errors": self.errors, "attempts": self.attempts,
            "accuracy": acc, "duration": int(dur), "aborted": aborted,
        })
        save_json(STATS_FILE, self.history)
        self.set_status("Сессия завершена", C["green"])
        self._show_results(acc, dur, aborted)

    def _show_results(self, acc, dur, aborted):
        win = ctk.CTkToplevel(self)
        win.title("Результаты сессии")
        win.geometry("560x560")
        win.transient(self)
        win.grab_set()
        win.configure(fg_color=C["card"])
        ctk.CTkLabel(win, text="🏁  Диалог завершён" if not aborted else "⏹  Сессия прервана",
                     font=ctk.CTkFont(FONT, 22, "bold"), text_color=C["text"]).pack(pady=(20, 4))
        ctk.CTkLabel(win, text=f"{self.user_chip.cget('text')}\n{self.scenario['name']}  •  "
                               f"роль: {self.role}  •  режим: {self.mode}",
                     font=ctk.CTkFont(FONT, 12), text_color=C["muted"],
                     justify="center").pack()
        box = ctk.CTkFrame(win, fg_color=C["tile_bg"], corner_radius=12)
        box.pack(fill="x", padx=30, pady=12)
        ctk.CTkLabel(box, text=f"Ошибок: {self.errors}\nПопыток: {self.attempts}\n"
                               f"Соответствие регламенту: {acc}%\nДлительность: {fmt_time(dur)}",
                     font=ctk.CTkFont(FONT, 14), text_color=C["text"],
                     justify="left").pack(padx=20, pady=12, anchor="w")
        if self.error_items:
            ctk.CTkLabel(win, text="Ошибки сессии:", font=ctk.CTkFont(FONT, 14, "bold"),
                         text_color=C["text"]).pack(anchor="w", padx=30)
            lst = ctk.CTkScrollableFrame(win, fg_color=C["tile_bg"], height=150)
            lst.pack(fill="x", padx=30, pady=(4, 8))
            for e in self.error_items:
                f = ctk.CTkFrame(lst, fg_color=C["red_bg"] if e["critical"] else C["yellow_bg"],
                                 corner_radius=8)
                f.pack(fill="x", pady=2)
                ctk.CTkLabel(f, text=f"{e['n']}. {'🔴' if e['critical'] else '🟡'} {e['time']}",
                             font=ctk.CTkFont(FONT, 11, "bold"),
                             text_color=C["red"] if e["critical"] else C["yellow"]).pack(
                    anchor="w", padx=8, pady=(4, 0))
                if e.get("missing"):
                    ctk.CTkLabel(f, text="Пропущено: " + "; ".join(e["missing"]),
                                 font=ctk.CTkFont(FONT, 11), text_color=C["red"],
                                 wraplength=460, justify="left").pack(anchor="w", padx=8)
                ctk.CTkLabel(f, text="Сказано: " + e["spoken"], font=ctk.CTkFont(FONT, 11),
                             text_color=C["text"], wraplength=460, justify="left").pack(
                    anchor="w", padx=8, pady=(0, 4))
            self._fix_wraps(win)
        verdict = ("Отличная работа! Регламент соблюдён." if acc >= 90 else
                   "Хороший результат, но есть над чем поработать." if acc >= 70 else
                   "Продолжайте тренироваться — регламент требует точности.")
        if self.mode == "Экзамен":
            verdict = f"Экзамен завершён. Ошибок: {self.errors}. Протокол выше и в карточке 4."
        ctk.CTkLabel(win, text=verdict, font=ctk.CTkFont(FONT, 12, "bold"),
                     text_color=C["green"] if acc >= 90 else C["yellow"]).pack(pady=(4, 0))
        row = ctk.CTkFrame(win, fg_color="transparent")
        row.pack(pady=12)
        ctk.CTkButton(row, text="🔄  Ещё раз", width=140, height=40, corner_radius=10,
                      fg_color=C["primary"], hover_color=C["primary_d"],
                      command=lambda: (win.destroy(), self.start_session())).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Закрыть", width=120, height=40, corner_radius=10,
                      fg_color=C["tile_bg"], hover_color=C["info_bg"], text_color=C["text"],
                      command=win.destroy).pack(side="left", padx=6)

    # ================= push-to-talk =================
    def _bind_keys(self):
        self.bind_all("<KeyPress-space>", self._space_down)
        self.bind_all("<KeyRelease-space>", self._space_up)
        self.bind_all("<ButtonRelease-1>", lambda e: self.ptt_up("mouse"))

    def _focus_is_text(self):
        try:
            f = self.focus_get()
        except Exception:
            return False
        return isinstance(f, (ctk.CTkEntry, ctk.CTkTextbox, tk.Text, tk.Entry))

    def _space_down(self, event):
        if self._focus_is_text():
            return
        self.ptt_down("space")
        return "break"

    def _space_up(self, event):
        self.ptt_up("space")

    def _can_record(self):
        return (self.running and not self.recording and not self.busy
                and self.model_ready
                and self.line_idx < len(self.scenario["dialogue"])
                and self.scenario["dialogue"][self.line_idx]["role"] == self.role)

    def _set_mic_enabled(self, on):
        self.mic_btn.configure(state="normal" if on else "disabled")

    def ptt_down(self, source):
        if not self._can_record():
            return
        self.ptt_source = source
        self._frames = []
        self._levels.clear()
        try:
            dev = self.settings.get("device", -1)
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                device=dev if dev >= 0 else None, blocksize=1024,
                callback=self._audio_callback)
            self._stream.start()
        except Exception as ex:
            traceback.print_exc()
            msg = str(ex)
            self.set_status("Ошибка микрофона: " + msg, C["red"])
            self._stream = None
            return
        self.recording = True
        self._rec_start = time.time()
        self.mic_btn.configure(fg_color=C["red"], hover_color="#B93A3A")
        self.set_status("● Запись… говорите", C["red"])

    def ptt_up(self, source):
        if self.recording and self.ptt_source == source:
            self._stop_recording()

    def _audio_callback(self, indata, frames, time_info, status):
        self._frames.append(indata.copy())
        rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2))) / 32768.0
        self._levels.append(rms)

    def _stop_recording(self, discard=False):
        self.recording = False
        self.mic_btn.configure(fg_color=C["primary"], hover_color=C["primary_d"])
        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
        except Exception:
            traceback.print_exc()
        self._stream = None
        if discard:
            self._frames = []
            return
        frames = self._frames
        self._frames = []
        if not frames:
            self.set_status("Запись пуста. Попробуйте ещё раз.", C["yellow"])
            return
        audio = np.concatenate(frames).astype(np.float32).flatten() / 32768.0
        dur = len(audio) / SAMPLE_RATE
        if dur < 0.35:
            self.set_status("Слишком короткая запись. Зажмите пробел дольше.", C["yellow"])
            return
        if float(np.sqrt(np.mean(audio ** 2))) < 0.004:
            self.set_status("Речь не обнаружена (слишком тихо). Проверьте микрофон.", C["yellow"])
            return
        self.busy = True
        self._set_mic_enabled(False)
        self.set_status("Распознавание речи…", C["yellow"])
        threading.Thread(target=self._recognize_worker, args=(audio,), daemon=True).start()

    # ================= распознавание =================
    def _load_model(self):
        if WhisperModel is None:
            self.model_ready = True
            self.root_after(lambda: self.set_status(
                "Офлайн-модель не установлена — используется онлайн-распознавание Google.",
                C["yellow"]))
            return
        name = self.settings.get("model", "base")
        self.root_after(lambda: self.set_status(
            f"Загрузка модели Whisper «{name}» (первый запуск скачивает модель)…", C["yellow"]))
        try:
            local = os.path.join(BASE_DIR, "models", name)
            source = local if os.path.isdir(local) else name
            model = WhisperModel(source, device="cpu", compute_type="int8")
            self.whisper = model
            self.model_ready = True
            self.root_after(lambda: self.set_status("Модель загружена. Готов к записи.", C["green"]))
        except Exception:
            traceback.print_exc()
            self.whisper = None
            self.model_ready = True
            self.root_after(lambda: self.set_status(
                "Не удалось загрузить Whisper — запасной вариант Google (нужен интернет).",
                C["yellow"]))

    def _recognize_worker(self, audio):
        text = ""
        err = ""
        try:
            if self.whisper is not None:
                segments, _info = self.whisper.transcribe(
                    audio, language="ru", beam_size=5, vad_filter=True,
                    condition_on_previous_text=False)
                text = " ".join(s.text.strip() for s in segments).strip()
            elif self.recognizer is not None:
                data = (audio * 32767).astype(np.int16).tobytes()
                ad = sr.AudioData(data, SAMPLE_RATE, 2)
                text = self.recognizer.recognize_google(ad, language="ru-RU")
            else:
                err = "Нет доступного движка распознавания."
        except Exception as ex:
            traceback.print_exc()
            err = str(ex)
        self.root_after(lambda: self._on_recognized(text, err))

    def _on_recognized(self, text, err):
        self.busy = False
        if not self.running:
            return
        if err or not text:
            line = self.scenario["dialogue"][self.line_idx]
            keys = line.get("key_phrases") or []
            self.attempts += 1
            self.errors += 1
            self._add_error("(речь не распознана)", [],
                            [(k + "   ", "bad") for k in keys], line, 0.0,
                            missing=list(keys), keys_mode=bool(keys))
            self._update_tiles()
            if self.mode == "Экзамен":
                self.line_idx += 1
                self.set_status("Реплика записана. Экзамен: идём дальше.", C["primary"])
                self._process_line()
            else:
                self.set_status("Не удалось распознать речь. Повторите фразу.", C["red"])
                self._set_mic_enabled(True)
            return
        self._evaluate(text)

    def _evaluate(self, spoken):
        line = self.scenario["dialogue"][self.line_idx]
        got = norm_words(spoken)
        keys = line.get("key_phrases") or []
        missing = []
        if keys:
            spans, found_n, exp_seg = [], 0, []
            for k in keys:
                ok, _r, span = find_key(got, norm_words(k))
                if ok:
                    found_n += 1
                    if span:
                        spans.append(span)
                    exp_seg.append((k + "   ", "ok"))
                else:
                    missing.append(k)
                    exp_seg.append((k + "   ", "bad"))
            ratio = found_n / len(keys)
            got_seg = []
            for i, w in enumerate(got):
                tag = "ok" if any(a <= i < b for a, b in spans) else "dim"
                if got_seg and got_seg[-1][1] == tag:
                    got_seg[-1] = (got_seg[-1][0] + w + " ", tag)
                else:
                    got_seg.append((w + " ", tag))
            keys_mode = True
        else:
            exp = norm_words(line["text"])
            sm = SequenceMatcher(None, exp, got)
            ratio = sm.ratio()
            got_seg, exp_seg = [], []
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    got_seg.append((" ".join(got[j1:j2]) + " ", "ok"))
                    exp_seg.append((" ".join(exp[i1:i2]) + " ", "ok"))
                else:
                    if j2 > j1:
                        got_seg.append((" ".join(got[j1:j2]) + " ", "bad"))
                    if i2 > i1:
                        exp_seg.append((" ".join(exp[i1:i2]) + " ", "bad"))
            keys_mode = False
        self.attempts += 1
        accepted = ratio >= self.settings["strictness"] / 100.0
        if accepted:
            self.completed += 1
            self._add_transcript(self.role, " ".join(got), True)
        else:
            self.errors += 1
            self._add_transcript(self.role, " ".join(got), False)
            self._add_error(" ".join(got), got_seg, exp_seg, line, ratio,
                            missing=missing, keys_mode=keys_mode)
        self._update_tiles()
        if accepted or self.mode == "Экзамен":
            self.line_idx += 1
            if self.mode == "Экзамен":
                self.set_status("Реплика записана. Экзамен: идём дальше.", C["primary"])
            else:
                self.set_status("✔ Верно! Ключевые фразы приняты.", C["green"])
            self._process_line()
        else:
            self.set_status(f"✖ Ключевых фраз: {round(ratio * 100)}% — нужно ≥ "
                            f"{self.settings['strictness']}%. Повторите фразу.", C["red"])
            self._set_mic_enabled(True)

    # ================= отрисовка =================
    def _colored_text(self, parent, segments, size=13):
        t = tk.Text(parent, wrap="word", bg=C["tile_bg"], relief="flat",
                    highlightthickness=0, font=(FONT, size), padx=12, pady=6,
                    cursor="arrow", width=1, height=1)
        for text, tag in segments:
            t.insert("end", text, tag)
        t.tag_config("ok", foreground=C["text"])
        t.tag_config("bad", foreground=C["red"], font=(FONT, size, "bold"))
        t.tag_config("key", foreground=C["primary"], font=(FONT, size, "bold"))
        t.tag_config("dim", foreground=C["muted"])
        t.configure(state="disabled")
        t.pack(fill="x", padx=12, pady=(0, 10))
        self._fit_texts.append(t)
        return t

    def _auto_wrap(self, label, pad=24):
        try:
            label.pack_configure(fill="x")
        except Exception:
            pass
        self._wrap_labels.append((label, pad))
        return label

    def _fix_wraps(self, widget):
        for child in widget.winfo_children():
            if isinstance(child, ctk.CTkLabel):
                try:
                    wl = int(child.cget("wraplength") or 0)
                except Exception:
                    wl = 0
                if wl > 0:
                    self._auto_wrap(child)
            self._fix_wraps(child)

    def _refit(self):
        for t in list(self._fit_texts):
            try:
                if not t.winfo_exists():
                    self._fit_texts.remove(t)
                    continue
                if not t.winfo_ismapped():
                    continue
                n = t.count("1.0", "end-1c", "displaylines")
                lines = max(1, n[0] if isinstance(n, tuple) else int(n or 1))
                if int(t.cget("height")) != lines:
                    t.configure(height=lines)
            except Exception:
                try:
                    self._fit_texts.remove(t)
                except Exception:
                    pass
        for item in list(self._wrap_labels):
            label, pad = item
            try:
                if not label.winfo_exists():
                    self._wrap_labels.remove(item)
                    continue
                w = label.winfo_width()
                if w <= 1:
                    continue
                wl = max(60, w - pad)
                if int(label.cget("wraplength") or 0) != wl:
                    label.configure(wraplength=wl)
            except Exception:
                try:
                    self._wrap_labels.remove(item)
                except Exception:
                    pass

    def _add_transcript(self, role, text, ok):
        if self.transcript_placeholder.winfo_exists():
            self.transcript_placeholder.destroy()
        exam_live = self.running and self.mode == "Экзамен"
        f = ctk.CTkFrame(self.transcript, fg_color=C["card"], corner_radius=9,
                         border_width=1, border_color=C["border"])
        f.pack(fill="x", pady=3, padx=4)
        mark = "•" if exam_live else ("✔" if ok else "✖")
        color = C["muted"] if exam_live else (C["green"] if ok else C["red"])
        ctk.CTkLabel(f, text=f"{mark}  {role}", font=ctk.CTkFont(FONT, 12, "bold"),
                     text_color=color).pack(anchor="w", padx=10, pady=(6, 0))
        lbl = ctk.CTkLabel(f, text=text, font=ctk.CTkFont(FONT, 12), text_color=C["text"],
                           wraplength=500, justify="left")
        lbl.pack(anchor="w", padx=10, pady=(0, 6))
        self._auto_wrap(lbl, pad=30)
        self.transcript._parent_canvas.yview_moveto(1.0)

    def _add_error(self, spoken, got_seg, exp_seg, line, ratio, missing=None, keys_mode=False):
        critical = ratio < 0.65
        self.error_items.append({
            "n": len(self.error_items) + 1,
            "critical": critical,
            "time": fmt_time(time.time() - self.session_start),
            "spoken": spoken, "got_seg": got_seg, "exp_seg": exp_seg,
            "expected": line["text"], "reg": line.get("regulation", ""),
            "missing": missing or [], "keys_mode": keys_mode,
        })
        self._render_errors()

    def _on_err_filter(self, value):
        self.error_filter = value
        self._render_errors()

    def _render_errors(self):
        if self.running and self.mode == "Экзамен":
            for w in self.err_list.winfo_children():
                w.destroy()
            self.alert_banner.configure(
                text="🕓 Экзамен идёт. Ошибки и рекомендации будут показаны после завершения.",
                text_color=C["muted"], fg_color=C["tile_bg"])
            return
        for w in self.err_list.winfo_children():
            w.destroy()
        n = len(self.error_items)
        crit = sum(1 for e in self.error_items if e["critical"])
        if n == 0:
            self.alert_banner.configure(text="Ошибок пока нет", text_color=C["green"],
                                        fg_color=C["green_bg"])
        else:
            self.alert_banner.configure(
                text=f"⚠ Обнаружено ошибок: {n} (критических: {crit}). "
                     f"Проверьте детали и рекомендации.",
                text_color=C["red"], fg_color=C["red_bg"])
        shown = [e for e in self.error_items
                 if self.error_filter == "Все"
                 or (self.error_filter == "Критические") == e["critical"]]
        if not shown:
            ctk.CTkLabel(self.err_list, text="Нет записей в этой категории.",
                         font=ctk.CTkFont(FONT, 12), text_color=C["muted"]).pack(pady=14)
            return
        for e in shown:
            bg = C["red_bg"] if e["critical"] else C["yellow_bg"]
            fg = C["red"] if e["critical"] else C["yellow"]
            title = "Нарушение регламента" if e["critical"] else "Неточная формулировка"
            f = ctk.CTkFrame(self.err_list, fg_color=bg, corner_radius=10)
            f.pack(fill="x", pady=4)
            head = ctk.CTkFrame(f, fg_color="transparent")
            head.pack(fill="x", padx=10, pady=(8, 0))
            ctk.CTkLabel(head, text=f"{'🔴' if e['critical'] else '🟡'}  {e['n']}. {title}",
                         font=ctk.CTkFont(FONT, 12, "bold"), text_color=fg).pack(side="left")
            ctk.CTkLabel(head, text=e["time"], font=ctk.CTkFont(FONT, 11),
                         text_color=C["muted"]).pack(side="right")
            ctk.CTkLabel(f, text="Произнесено:", font=ctk.CTkFont(FONT, 11, "bold"),
                         text_color=C["muted"]).pack(anchor="w", padx=10)
            self._colored_text(f, e["got_seg"] or [(e["spoken"], "bad")], size=12)
            ctk.CTkLabel(f, text="Ключевые фразы:" if e.get("keys_mode")
                         else "Правильная формулировка:",
                         font=ctk.CTkFont(FONT, 11, "bold"),
                         text_color=C["muted"]).pack(anchor="w", padx=10)
            self._colored_text(f, e["exp_seg"] or [(e["expected"], "ok")], size=12)
            if e.get("missing"):
                ctk.CTkLabel(f, text="Пропущено: " + "; ".join(e["missing"]),
                             font=ctk.CTkFont(FONT, 11, "bold"), text_color=C["red"],
                             wraplength=330, justify="left").pack(anchor="w", padx=10, pady=(0, 4))
            if e["reg"]:
                ctk.CTkLabel(f, text="📖  " + e["reg"], font=ctk.CTkFont(FONT, 11),
                             text_color=C["primary"]).pack(anchor="w", padx=10, pady=(0, 8))
        self.err_list._parent_canvas.yview_moveto(0.0)

    def _update_tiles(self):
        exam_live = self.running and self.mode == "Экзамен"
        self.tile_errors.configure(text="—" if exam_live else str(self.errors))
        self.tile_phrases.configure(text=str(self.completed))
        acc = round(100 * (self.attempts - self.errors) / self.attempts) if self.attempts else 100
        self.tile_acc.configure(text="—" if exam_live else f"{acc}%")

    # ================= служебное =================
    def set_status(self, text, color):
        self.status_label.configure(text=text, text_color=color)
        self.status_dot.configure(text_color=color)

    def root_after(self, fn):
        if not self._closing:
            try:
                self.after(0, fn)
            except Exception:
                pass

    def _tick(self):
        if self._closing:
            return
        try:
            if self.running:
                self.tile_dur.configure(text=fmt_time(time.time() - self.session_start))
            if self.recording:
                el = time.time() - self._rec_start
                self.rec_time.configure(text=f"{fmt_time(el)} / {fmt_time(MAX_PHRASE_SEC)}")
                if el >= MAX_PHRASE_SEC:
                    self._stop_recording()
            self._draw_wave()
            self._refit()
        except Exception:
            pass
        self.after(120, self._tick)

    def _draw_wave(self):
        w = self.wave.winfo_width()
        h = self.wave.winfo_height()
        if w < 10:
            return
        self.wave.delete("all")
        mid = h / 2
        n = 140
        levels = list(self._levels)
        if not levels:
            self.wave.create_line(0, mid, w, mid, fill=C["border"], width=2)
            return
        bw = w / n
        for i in range(n):
            lv = levels[i - n] if i >= n - len(levels) else 0.0
            bh = max(2, min(h - 4, lv * h * 6))
            x = i * bw + bw / 2
            self.wave.create_line(x, mid - bh / 2, x, mid + bh / 2,
                                  fill=C["primary"], width=max(1, int(bw - 1)))

    def _tts_loop(self):
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass
        while not self._closing:
            try:
                item = self.tts_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            text, token, cb = item
            try:
                tts_engine.speak(text, self.settings, BASE_DIR,
                                 status=lambda m: self.root_after(
                                     lambda: self.set_status(m, C["yellow"])))
            except Exception:
                traceback.print_exc()
                self.root_after(lambda: self.set_status(
                    "Ошибка озвучки (подробности в log.txt).", C["yellow"]))
            if cb and token == self.session_id:
                self.root_after(cb)

    def _precache_loop(self):
        if self.settings.get("engine", "edge") != "edge":
            return
        def prog(d, n):
            if not self.running:
                self.root_after(lambda: self.set_status(
                    f"Предзагрузка нейро-озвучки: {d}/{n}", C["muted"]))
        try:
            tts_engine.precache(self.scenarios, self.settings, BASE_DIR, prog)
        except Exception:
            traceback.print_exc()

    def _show_help(self):
        win = ctk.CTkToplevel(self)
        win.title("Помощь")
        win.geometry("560x520")
        win.transient(self)
        win.configure(fg_color=C["card"])
        ctk.CTkLabel(win, text="Как пользоваться тренажёром",
                     font=ctk.CTkFont(FONT, 20, "bold"), text_color=C["text"]).pack(pady=(20, 10))
        text = (
            "Вход: студент (группа + ФИО, пароль если задан), преподаватель (admin по умолчанию) "
            "или гость. Преподаватель импортирует студентов из Excel (Группа, ФИО, Пароль).\n\n"
            "1. Выберите сценарий, роль и режим, нажмите «Начать диалог».\n"
            "   Обучение — диалог ждёт правильную реплику.\n"
            "   Экзамен — диалог идёт до конца, текст и ошибки скрыты до финала.\n\n"
            "2. Проверка идёт по КЛЮЧЕВЫМ ФРАЗАМ регламента (синий список под репликой). "
            "Номера поездов, фамилии, станции и пути — переменные: их можно говорить своими "
            "значениями, они не проверяются. Ключевая фраза засчитывается при точном совпадении "
            "или с допуском 85% (ошибки распознавания).\n\n"
            "3. Ваша реплика: зажмите ПРОБЕЛ или кнопку микрофона, скажите фразу, отпустите.\n\n"
            "4. Пропущенные ключевые фразы показываются красным в карточке 4 и в финальном "
            "протоколе; порог доли ключевых фраз настраивается (по умолчанию 90%).\n\n"
            "5. Ключевые фразы редактируются в scenarios.json (поле key_phrases каждой реплики) "
            "без пересборки программы.\n\n"
            "Распознавание офлайн (models). Нейро-озвучка кэшируется в tts_cache и после "
            "первого онлайн-прогона работает офлайн."
        )
        box = ctk.CTkTextbox(win, fg_color=C["tile_bg"], text_color=C["text"],
                             font=ctk.CTkFont(FONT, 13), wrap="word")
        box.pack(fill="both", expand=True, padx=24, pady=(0, 20))
        box.insert("1.0", text)
        box.configure(state="disabled")

    def _on_close(self):
        self._closing = True
        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self.tts_queue.put(None)
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()