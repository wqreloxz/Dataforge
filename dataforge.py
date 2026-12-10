
import ast
import contextlib
import hashlib
import html
import http.server
import json
import math
import os
import queue
import random
import re
import shutil
import sys
import threading
import time
import traceback
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import uuid
import xml.etree.ElementTree as ET
import zipfile
from array import array
from collections import Counter, defaultdict, deque
from heapq import heapify, heappop, heappush
from html.parser import HTMLParser
from pathlib import Path

import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, simpledialog, ttk

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

    class nn:
        Module = object


LANG = "ru"

I18N = {
    "title": ("DataForge: датасеты и обучение (бета)", "DataForge: datasets and training (beta)"),
    "lang": ("Язык", "Language"),
    "project": ("Проект", "Project"),
    "name": ("Название", "Name"),
    "root": ("Папка проектов", "Projects folder"),
    "browse": ("Обзор", "Browse"),
    "sources": ("Источники данных", "Data sources"),
    "src_folder": ("Папка с текстами", "Folder with texts"),
    "src_web": ("Интернет по теме (Википедия)", "Internet by topic (Wikipedia)"),
    "topic": ("Тема", "Topic"),
    "wiki_lang": ("Язык", "Language"),
    "articles": ("Статей", "Articles"),
    "src_urls": ("Ссылки (по одной в строке)", "URLs (one per line)"),
    "training": ("Обучение", "Training"),
    "minutes": ("Время обучения, мин", "Training time, min"),
    "size": ("Размер модели", "Model size"),
    "size_auto": ("Авто", "Auto"),
    "size_nano": ("Нано", "Nano"),
    "size_tiny": ("Малая", "Tiny"),
    "size_small": ("Небольшая", "Small"),
    "size_medium": ("Средняя", "Medium"),
    "size_large": ("Большая", "Large"),
    "device": ("Устройство", "Device"),
    "btn_start": ("Собрать датасет и обучить", "Build dataset and train"),
    "btn_data": ("Только датасет", "Dataset only"),
    "btn_stop": ("Остановить", "Stop"),
    "log": ("Журнал", "Log"),
    "try": ("Проверка модели", "Try the model"),
    "prompt": ("Начало текста", "Prompt"),
    "generate": ("Сгенерировать", "Generate"),
    "st_ready": ("Готово к работе", "Ready"),
    "st_collect": ("Сбор данных", "Collecting data"),
    "st_dataset": ("Построение датасета", "Building the dataset"),
    "st_tok": ("Токенизатор", "Tokenizer"),
    "st_bench": ("Замер скорости", "Speed benchmark"),
    "st_train": ("Обучение: шаг {}, осталось {}", "Training: step {}, left {}"),
    "st_done": ("Завершено", "Finished"),
    "st_stopped": ("Остановлено", "Stopped"),
    "st_error": ("Ошибка, см. журнал", "Error, see the log"),
    "err_title": ("Проверьте настройки", "Check the settings"),
    "err_name": ("Укажите название проекта", "Enter a project name"),
    "err_root": ("Укажите папку проектов", "Enter the projects folder"),
    "err_source": ("Выберите хотя бы один источник данных", "Select at least one data source"),
    "err_folder": ("Папка с текстами не найдена", "Folder with texts not found"),
    "err_topic": ("Укажите тему", "Enter a topic"),
    "err_urls": ("Список ссылок пуст", "The URL list is empty"),
    "err_num": ("Время и число статей должны быть числами", "Time and article count must be numbers"),
    "m_files": ("Найдено файлов: {}", "Files found: {}"),
    "m_read_fail": ("Не удалось прочитать {}: {}", "Could not read {}: {}"),
    "m_no_pdf": ("PDF пропущены: установите pypdf (pip install pypdf)", "PDF skipped: install pypdf (pip install pypdf)"),
    "m_wiki_search": ("Поиск статей Википедии ({}) по теме: {}", "Searching Wikipedia ({}) for: {}"),
    "m_wiki_found": ("Найдено статей: {}", "Articles found: {}"),
    "m_net_err": ("Ошибка сети: {}", "Network error: {}"),
    "m_net_abort": ("Слишком много ошибок подряд, источник пропущен", "Too many errors in a row, source skipped"),
    "m_urls": ("Загрузка ссылок: {}", "Fetching URLs: {}"),
    "m_url_pdf": ("Пропущено, PDF по ссылке не поддерживается: {}", "Skipped, PDF links are not supported: {}"),
    "m_collected": ("Собрано документов: {}, символов: {}", "Documents collected: {}, characters: {}"),
    "m_no_docs": ("Нет данных: проверьте источники", "No data collected: check the sources"),
    "m_empty": ("После очистки не осталось текста", "No text left after cleaning"),
    "m_dataset": (
        "Датасет готов: абзацев {} (обучение {}, проверка {}), символов {}. Удалено дублей {}, мусора {}",
        "Dataset ready: {} paragraphs (train {}, validation {}), {} characters. Removed duplicates {}, junk {}",
    ),
    "m_dataset_path": ("Файлы датасета: {}", "Dataset files: {}"),
    "m_small": (
        "Мало данных (меньше 100 тысяч символов): модель будет в основном запоминать текст",
        "Little data (under 100 thousand characters): the model will mostly memorize the text",
    ),
    "m_no_torch": (
        "Для обучения нужен PyTorch: pip install torch. Сбор датасета работает и без него.",
        "Training needs PyTorch: pip install torch. Dataset building works without it.",
    ),
    "m_hw": ("Устройство: {} ({}), ядер CPU: {}", "Device: {} ({}), CPU cores: {}"),
    "m_trunc": ("Обучающий текст обрезан до {} символов ради скорости", "Training text truncated to {} characters for speed"),
    "m_tok": (
        "Токенизатор готов: словарь {}, токенов {}, символов на токен {:.2f}, {} с",
        "Tokenizer ready: vocabulary {}, tokens {}, characters per token {:.2f}, {} s",
    ),
    "m_few": ("Слишком мало данных для обучения (меньше 4000 токенов)", "Too little data to train (under 4000 tokens)"),
    "m_speed": ("Замер скорости: {:.0f} GFLOPS", "Speed benchmark: {:.0f} GFLOPS"),
    "m_plan": (
        "Автонастройка: модель {} ({:.2f} млн параметров), контекст {}, батч {}, lr {:.1e}, dropout {}, около {:.1f} эпох, время {} мин",
        "Auto-tune: model {} ({:.2f}M parameters), context {}, batch {}, lr {:.1e}, dropout {}, about {:.1f} epochs, time {} min",
    ),
    "m_overfit": (
        "Модель велика для такого объёма данных, возможно переобучение",
        "The model is large for this amount of data, overfitting is possible",
    ),
    "m_step": (
        "шаг {} | обуч. {:.3f} | пров. {:.3f} | ppl {:.1f} | |grad| {:.2f} | lr {:.1e} | {:.0f} ток/с | прошло {} | осталось {}",
        "step {} | train {:.3f} | val {:.3f} | ppl {:.1f} | |grad| {:.2f} | lr {:.1e} | {:.0f} tok/s | elapsed {} | left {}",
    ),
    "m_early": (
        "Ошибка на проверке перестала падать: ранняя остановка",
        "Validation loss stopped improving: early stop",
    ),
    "m_nan": ("Потеря стала NaN: обучение остановлено", "Loss became NaN: training stopped"),
    "m_saved": ("Модель сохранена: {}", "Model saved: {}"),
    "m_sample": ("Пример генерации:\n{}", "Sample generation:\n{}"),
    "m_runner_fail": ("Не удалось создать run_model.py: {}", "Could not create run_model.py: {}"),
    "m_final": ("Готово. Запуск модели: python \"{}\"", "Done. Run the model: python \"{}\""),
    "stopped": ("Остановлено пользователем", "Stopped by the user"),
    "no_model": ("Модель не найдена. Сначала обучите её.", "Model not found. Train it first."),
    "tab_data": ("Данные", "Data"),
    "tab_train": ("Обучение", "Training"),
    "tab_run": ("Ход работы", "Progress"),
    "tab_view": ("Датасет", "Dataset"),
    "tab_model": ("Модель", "Model"),
    "src_add": ("Добавить", "Add"),
    "src_edit": ("Изменить", "Edit"),
    "src_remove": ("Удалить", "Remove"),
    "col_kind": ("Тип", "Type"),
    "col_source": ("Источник", "Source"),
    "col_weight": ("Вес, %", "Weight, %"),
    "mix": ("Смешивать по весам", "Mix by weights"),
    "kind_folder": ("Папка с файлами", "Folder with files"),
    "kind_wikipedia": ("Википедия по теме", "Wikipedia by topic"),
    "kind_wikisource": ("Викитека по теме", "Wikisource by topic"),
    "kind_gutenberg": ("Проект Гутенберг", "Project Gutenberg"),
    "kind_rss": ("RSS-лента", "RSS feed"),
    "kind_site": ("Обход сайта", "Site crawl"),
    "kind_urls": ("Список ссылок", "URL list"),
    "dlg_title": ("Источник данных", "Data source"),
    "dlg_kind": ("Тип", "Type"),
    "dlg_path": ("Папка", "Folder"),
    "dlg_topic": ("Тема или запрос", "Topic or query"),
    "dlg_url": ("Адрес", "Address"),
    "dlg_urls": ("Ссылки, по одной в строке", "URLs, one per line"),
    "dlg_lang": ("Язык", "Language"),
    "dlg_count": ("Сколько (статей, книг, записей, страниц)", "How many (articles, books, items, pages)"),
    "dlg_weight": ("Вес, %", "Weight, %"),
    "dlg_ok": ("Готово", "OK"),
    "dlg_cancel": ("Отмена", "Cancel"),
    "cleaning": ("Очистка данных", "Data cleaning"),
    "cl_lang": ("Язык текста", "Text language"),
    "cl_any": ("Любой", "Any"),
    "cl_near": ("Убирать почти одинаковые абзацы", "Remove near-duplicate paragraphs"),
    "cl_minlen": ("Мин. длина абзаца", "Min paragraph length"),
    "cl_include": ("Только с ключевыми словами", "Only with keywords"),
    "cl_exclude": ("Без ключевых слов", "Without keywords"),
    "cl_hint": ("Слова через запятую, совпадение по части слова", "Comma separated, matches word parts"),
    "mode": ("Режим", "Mode"),
    "mode_scratch": ("Обучить с нуля", "Train from scratch"),
    "mode_finetune": ("Дообучить готовую модель (LoRA)", "Fine-tune a pretrained model (LoRA)"),
    "base_model": ("Базовая модель", "Base model"),
    "resume": ("Продолжить прошлое обучение", "Continue the previous training"),
    "view_reload": ("Показать выборку", "Show a sample"),
    "view_filter": ("Фильтр по тексту", "Text filter"),
    "view_stats": (
        "Документов {}, абзацев {} (обучение {}, проверка {}), символов {}. Удалено: дублей {}, мусора {}",
        "Documents {}, paragraphs {} (train {}, validation {}), characters {}. Removed: duplicates {}, junk {}",
    ),
    "view_none": ("Датасет проекта ещё не построен", "The project dataset is not built yet"),
    "export": ("Экспорт в архив", "Export to zip"),
    "temperature": ("Температура", "Temperature"),
    "tokens": ("Токенов", "Tokens"),
    "err_value": ("Заполните поле источника", "Fill in the source field"),
    "m_gut_search": ("Поиск книг Проекта Гутенберг ({}): {}", "Searching Project Gutenberg ({}): {}"),
    "m_gut_found": ("Найдено книг: {}", "Books found: {}"),
    "m_rss": ("Чтение RSS: {}", "Reading RSS: {}"),
    "m_rss_items": ("Записей в ленте: {}", "Feed items: {}"),
    "m_crawl": ("Обход сайта {} (до {} страниц)", "Crawling {} (up to {} pages)"),
    "m_crawl_robots": ("robots.txt запрещает: {}", "Blocked by robots.txt: {}"),
    "m_reuse": (
        "Источники не заданы, используется готовый датасет проекта",
        "No sources given, using the existing project dataset",
    ),
    "m_clean": (
        "Очистка: мусор {}, язык {}, ключевые слова {}, исключённые {}, дубли {}, почти дубли {}",
        "Cleaning: junk {}, language {}, keywords {}, excluded {}, duplicates {}, near-duplicates {}",
    ),
    "m_near_full": (
        "Индекс почти дублей заполнен, дальше проверяются только точные дубли",
        "Near-duplicate index is full, only exact duplicates are checked from here",
    ),
    "m_mix": (
        "Смешивание: источник {} использован на {:.0f}% (повторов {:.1f}x), доля в датасете {:.0f}%",
        "Mixing: source {} used at {:.0f}% (repeats {:.1f}x), share of the dataset {:.0f}%",
    ),
    "m_resume": (
        "Продолжение обучения: загружены веса и токенизатор прошлого запуска",
        "Continuing training: loaded weights and tokenizer from the previous run",
    ),
    "m_resume_fail": (
        "Не удалось продолжить обучение ({}), начинаем с нуля",
        "Could not continue training ({}), starting from scratch",
    ),
    "m_no_hf": (
        "Для дообучения нужны transformers и peft: pip install transformers peft",
        "Fine-tuning needs transformers and peft: pip install transformers peft",
    ),
    "m_base": ("Базовая модель: {}", "Base model: {}"),
    "m_base_fail": (
        "Не удалось загрузить базовую модель {}: {}. При первом запуске нужен интернет или локальная папка модели.",
        "Could not load the base model {}: {}. The first run needs internet, or give a local model folder.",
    ),
    "m_ft_tokens": ("Токенов для дообучения: {}", "Tokens for fine-tuning: {}"),
    "m_ft_plan": (
        "Дообучение LoRA: ранг {}, контекст {}, батч {}, lr {:.1e}, обучаемых параметров {:.2f} млн, время {} мин",
        "LoRA fine-tuning: rank {}, context {}, batch {}, lr {:.1e}, trainable parameters {:.2f}M, time {} min",
    ),
    "m_merged": ("Адаптер объединён с базовой моделью: {}", "Adapter merged into the base model: {}"),
    "m_export_done": ("Архив модели: {}", "Model archive: {}"),
    "chart_train": ("обучение", "train"),
    "chart_val": ("проверка", "validation"),
    "res_title": ("Ресурсы", "Resources"),
    "res_level": ("Нагрузка на ПК", "PC load"),
    "res_eco": ("Щадящая", "Eco"),
    "res_balanced": ("Сбалансированная", "Balanced"),
    "res_max": ("Максимальная", "Maximum"),
    "precision": ("Точность", "Precision"),
    "prec_auto": ("Авто", "Auto"),
    "prec_fp32": ("FP32", "FP32"),
    "prec_bf16": ("BF16", "BF16"),
    "autosave": ("Автосохранение, мин (0 выкл.)", "Autosave, min (0 = off)"),
    "recover": ("Продолжить прерванный запуск", "Recover an interrupted run"),
    "lr_trial": ("Быстрый подбор learning rate", "Quick learning rate trial"),
    "compile": ("torch.compile (экспериментально)", "torch.compile (experimental)"),
    "chat": ("Режим диалога (учить отвечать на вопросы)", "Dialog mode (teach the model to answer)"),
    "estimate": ("Оценить заранее", "Estimate in advance"),
    "btn_pause": ("Пауза", "Pause"),
    "btn_resume": ("Продолжить", "Resume"),
    "notify": ("Уведомить о завершении", "Notify when finished"),
    "m_resources": (
        "Ресурсы: режим {}, потоков {}, нагрузка до {}%",
        "Resources: mode {}, threads {}, load up to {}%",
    ),
    "m_paused": ("Пауза: чекпоинт сохранён", "Paused: checkpoint saved"),
    "m_resumed": ("Продолжаем", "Resumed"),
    "m_recovered": (
        "Восстановлено из чекпоинта: шаг {}, прошло {}",
        "Recovered from a checkpoint: step {}, elapsed {}",
    ),
    "m_autosave": ("Автосохранение: шаг {}", "Autosave: step {}"),
    "m_lr_probe": ("Пробный прогон: lr {:.1e}, потеря {:.3f}", "Trial run: lr {:.1e}, loss {:.3f}"),
    "m_lr_pick": ("Выбран learning rate {:.1e}", "Chosen learning rate {:.1e}"),
    "m_lr_skip": ("Подбор lr пропущен: мало времени", "LR trial skipped: not enough time"),
    "m_run_saved": ("Запуск записан в историю: {}", "Run saved to history: {}"),
    "m_compile_fail": ("torch.compile недоступен: {}", "torch.compile unavailable: {}"),
    "tab_runs": ("Запуски", "Runs"),
    "col_time": ("Время", "Time"),
    "col_mode": ("Режим", "Mode"),
    "col_params": ("Параметры", "Params"),
    "col_steps": ("Шаги", "Steps"),
    "col_val": ("Потеря (пров.)", "Val loss"),
    "col_ppl": ("Перплексия", "Perplexity"),
    "col_bpc": ("Бит/символ", "Bits/char"),
    "col_min": ("Мин", "Min"),
    "runs_compare": ("Сравнить выбранные", "Compare selected"),
    "runs_eval": ("Оценить текущую модель", "Evaluate the current model"),
    "runs_refresh": ("Обновить список", "Refresh list"),
    "eval_result": (
        "Потеря {:.3f}, перплексия {:.1f}, бит на символ {:.3f}, токенов {}",
        "Loss {:.3f}, perplexity {:.1f}, bits per character {:.3f}, tokens {}",
    ),
    "eval_none": ("Нет модели или проверочных данных", "No model or validation data"),
    "m_est": (
        "Оценка: {} ({}), модель {} ({:.2f} млн параметров), примерно {:.1f} млн токенов за {} мин{}",
        "Estimate: {} ({}), model {} ({:.2f}M parameters), about {:.1f}M tokens in {} min{}",
    ),
    "m_est_epochs": (", около {:.1f} эпох", ", about {:.1f} epochs"),
    "m_est_ft": (
        "Оценка: дообучение {} за {} мин, скорость определится при запуске",
        "Estimate: fine-tuning {} for {} min, speed is measured at the start",
    ),
    "details": ("Параметры обучения", "Training settings"),
    "live": ("Градиентный спуск", "Gradient descent"),
    "d_optimizer": ("Оптимизатор", "Optimizer"),
    "d_schedule": ("Расписание lr", "LR schedule"),
    "d_loss": ("Функция потерь", "Loss function"),
    "d_init": ("Инициализация весов", "Weight init"),
    "d_decay": ("Weight decay", "Weight decay"),
    "d_clip": ("Ограничение градиента", "Gradient clipping"),
    "d_batch": ("Батч", "Batch"),
    "d_precision": ("Точность", "Precision"),
    "d_params": ("Параметры", "Parameters"),
    "d_dropout": ("Dropout", "Dropout"),
    "d_threads": ("Потоки и нагрузка", "Threads and load"),
    "d_optimizer_val": ("AdamW, betas 0.9 и 0.95", "AdamW, betas 0.9 and 0.95"),
    "d_schedule_val": (
        "прогрев {:.0f}%, затем косинус от {:.1e} до {:.1e}",
        "warmup {:.0f}%, then cosine from {:.1e} to {:.1e}",
    ),
    "d_loss_val": ("кросс-энтропия по следующему токену", "next-token cross-entropy"),
    "d_init_val": (
        "нормальное N(0, 0.02), остаточные слои масштабируются на 1/sqrt(2L)",
        "normal N(0, 0.02), residual layers scaled by 1/sqrt(2L)",
    ),
    "d_init_ft": (
        "веса базовой модели, LoRA: A случайно, B нули",
        "base model weights, LoRA: A random, B zeros",
    ),
    "d_decay_val": ("{} для матриц, 0 для смещений и норм", "{} for matrices, 0 for biases and norms"),
    "d_clip_val": ("норма не более 1.0", "norm at most 1.0"),
    "d_batch_val": ("{} x {} токенов, накопление {}", "{} x {} tokens, accumulation {}"),
    "d_params_val": (
        "{:.2f} млн всего, обучаемых {:.2f} млн",
        "{:.2f}M total, {:.2f}M trainable",
    ),
    "d_threads_val": ("{} потоков, нагрузка до {}%", "{} threads, load up to {}%"),
    "live_line": (
        "шаг {} | эпоха {:.2f} | потеря {:.3f} / {:.3f} | перплексия {:.1f} | |градиент| {:.2f} | |веса| {:.1f} | lr {:.1e}",
        "step {} | epoch {:.2f} | loss {:.3f} / {:.3f} | perplexity {:.1f} | |grad| {:.2f} | |weights| {:.1f} | lr {:.1e}",
    ),
    "chart_loss": ("Потеря", "Loss"),
    "chart_grad": ("Норма градиента", "Gradient norm"),
    "chart_lr": ("Learning rate", "Learning rate"),
    "chart_gnorm": ("градиент", "gradient"),
    "chart_lr_s": ("lr", "lr"),
    "ds_options": ("Параметры датасета", "Dataset options"),
    "append": ("Добавить к существующему датасету", "Add to the existing dataset"),
    "synth": ("Синтетические данные", "Synthetic data"),
    "synth_none": ("нет", "none"),
    "synth_qa": ("вопросы к абзацам", "questions for paragraphs"),
    "synth_para": ("перефразирование", "paraphrasing"),
    "synth_count": ("Сколько абзацев", "How many paragraphs"),
    "synth_model": ("Модель", "Model"),
    "versions": ("Версии датасета", "Dataset versions"),
    "restore": ("Восстановить версию", "Restore version"),
    "export_ds": ("Экспорт датасета", "Export dataset"),
    "m_ds_archived": ("Прежняя версия датасета сохранена: {}", "Previous dataset version saved: {}"),
    "m_ds_append": ("Добавление к датасету: уже есть абзацев {}", "Appending to the dataset: paragraphs already there {}"),
    "m_ds_restored": ("Восстановлена версия {}", "Restored version {}"),
    "m_ds_exported": ("Датасет экспортирован: {}", "Dataset exported: {}"),
    "m_no_parquet": ("Parquet пропущен: установите pyarrow", "Parquet skipped: install pyarrow"),
    "m_chat_pairs": ("Диалоги: найдено пар {}", "Dialogs: pairs found {}"),
    "m_chat_none": (
        "Пар для диалога не найдено, обучение на обычном тексте",
        "No dialog pairs found, training on plain text",
    ),
    "m_chat_data": (
        "Данные диалога: пар на обучение {}, на проверку {}",
        "Dialog data: pairs for training {}, for validation {}",
    ),
    "m_synth_start": (
        "Синтетические данные ({}): модель {}, абзацев {}",
        "Synthetic data ({}): model {}, paragraphs {}",
    ),
    "m_synth_done": ("Синтетика готова: записей {}", "Synthetic data ready: records {}"),
    "m_synth_fail": ("Синтетика не удалась: {}", "Synthetic data failed: {}"),
    "chat_title": ("Диалог", "Chat"),
    "chat_send": ("Отправить", "Send"),
    "chat_clear": ("Очистить", "Clear"),
    "chat_format": ("Формат диалога", "Dialog format"),
    "you": ("Вы", "You"),
    "bot": ("Модель", "Model"),
    "server": ("Локальный сервер (OpenAI API)", "Local server (OpenAI API)"),
    "port": ("Порт", "Port"),
    "srv_start": ("Запустить", "Start"),
    "srv_stop": ("Остановить", "Stop"),
    "srv_off": ("Сервер выключен", "Server is off"),
    "srv_on": ("Сервер: {}", "Server: {}"),
    "int8": ("Быстрый запуск на CPU (int8)", "Fast CPU inference (int8)"),
    "m_int8_fail": ("int8 недоступен: {}", "int8 unavailable: {}"),
    "preset": ("Пресет", "Preset"),
    "preset_save": ("Сохранить", "Save"),
    "preset_delete": ("Удалить", "Delete"),
    "preset_name": ("Название пресета", "Preset name"),
    "res_line": ("ЦП {}%  ОЗУ {} МБ{}", "CPU {}%  RAM {} MB{}"),
    "res_gpu": ("  GPU {} из {} МБ", "  GPU {} of {} MB"),
    "notify_done": ("Работа завершена", "Work finished"),
}


def T(key, *args):
    text = I18N[key][0 if LANG == "ru" else 1]
    return text.format(*args) if args else text


class Stopped(Exception):
    pass


class Reporter:
    def __init__(self, q):
        self.q = q
        self.file = None
        self.last = 0.0

    def open_log(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")

    def log(self, message):
        line = time.strftime("%H:%M:%S ") + message
        self.q.put(("log", line))
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()

    def progress(self, frac, status=""):
        self.last = max(self.last, min(max(frac, 0.0), 1.0))
        self.q.put(("progress", self.last, status))

    def metric(self, row):
        self.q.put(("metric", row))

    def settings(self, lines):
        self.q.put(("settings", lines))

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


def fmt_time(seconds):
    seconds = max(0, int(seconds))
    return "%02d:%02d" % (seconds // 60, seconds % 60)


def safe_name(name):
    return re.sub(r"[^\w\-. ]+", "_", name).strip(" .") or "project"


def write_utf8(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


USER_AGENT = "DataForge/0.3 (dataset builder; local desktop tool)"
WIKI_LANGS = ["ru", "en", "de", "fr", "es", "uk"]
WIKI_STOP = {
    "see also", "references", "external links", "further reading", "notes", "sources", "bibliography",
    "примечания", "ссылки", "литература", "источники", "см. также", "внешние ссылки",
    "weblinks", "einzelnachweise", "literatur", "siehe auch", "voir aussi", "liens externes",
    "referencias", "enlaces externos", "véase también",
}
WIKI_HEAD = re.compile(r"^=+\s*(.*?)\s*=+$")

TEXT_EXT = {".txt", ".md", ".text", ".rst", ".log"}
HTML_EXT = {".html", ".htm", ".xhtml"}
EXTS = TEXT_EXT | HTML_EXT | {".docx", ".pdf", ".json", ".jsonl"}

MIN_PARAGRAPH = 20
VAL_FRACTION = 0.05
MAX_TRAIN_CHARS = 30_000_000
BPE_SAMPLE_CHARS = 8_000_000

CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200d\u2060\ufeff\u00ad]")
SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
BLOCKS = re.compile(r"\n\s*\n")


def cyrillic_share(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("а" <= c <= "я" or c == "ё" for c in letters) / len(letters)


def decode_bytes(raw, hint=None):
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if hint:
        try:
            return raw.decode(hint)
        except (LookupError, UnicodeDecodeError):
            pass
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    candidates = [raw.decode(enc, errors="replace") for enc in ("cp1251", "cp866", "koi8-r")]
    best = max(candidates, key=cyrillic_share)
    if cyrillic_share(best) >= 0.6:
        return best
    return raw.decode("cp1252", errors="replace")


class TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "svg", "iframe"}
    BLOCK = {"p", "div", "li", "tr", "td", "section", "article", "blockquote", "pre",
             "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "br":
            self.parts.append("\n")
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(source):
    parser = TextExtractor()
    try:
        parser.feed(source)
        parser.close()
    except Exception:
        pass
    return "".join(parser.parts)


def read_docx(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n\n", xml)
    xml = re.sub(r"<w:tab/>|<w:br/>", " ", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def read_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def json_strings(obj, out, min_len=40):
    if isinstance(obj, str):
        if len(obj) >= min_len:
            out.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            json_strings(value, out, min_len)
    elif isinstance(obj, list):
        for value in obj:
            json_strings(value, out, min_len)


def read_file(path):
    ext = path.suffix.lower()
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pdf":
        return read_pdf(path)
    text = decode_bytes(path.read_bytes())
    if ext in HTML_EXT:
        return html_to_text(text)
    if ext in (".json", ".jsonl"):
        out = []
        if ext == ".json":
            json_strings(json.loads(text), out)
        else:
            for line in text.splitlines():
                if line.strip():
                    json_strings(json.loads(line), out)
        return "\n\n".join(out)
    return text


def noop_progress(frac):
    return None


def read_folder(folder, rep, stop, prog=noop_progress):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    rep.log(T("m_files", len(files)))
    docs = []
    pdf_skipped = False
    for i, path in enumerate(files):
        if stop.is_set():
            raise Stopped()
        try:
            text = read_file(path)
        except Exception as e:
            rep.log(T("m_read_fail", path.name, e))
            continue
        if text is None:
            pdf_skipped = True
        elif text.strip():
            docs.append((str(path.relative_to(folder)), text))
        prog((i + 1) / len(files))
    if pdf_skipped:
        rep.log(T("m_no_pdf"))
    return docs


def http_get(url, timeout=25, limit=8_000_000):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(limit)
        return raw, r.headers.get_content_charset(), r.headers.get_content_type()


def wiki_api(lang, project="wikipedia", **params):
    params["format"] = "json"
    url = "https://%s.%s.org/w/api.php?%s" % (lang, project, urllib.parse.urlencode(params))
    raw, _, _ = http_get(url)
    return json.loads(raw.decode("utf-8"))


def clean_wiki(text):
    out = []
    for line in text.split("\n"):
        m = WIKI_HEAD.match(line.strip())
        if m:
            if m.group(1).casefold() in WIKI_STOP:
                break
            continue
        out.append(line)
    return "\n".join(out)


def fetch_wikipedia(topic, lang, limit, rep, stop, prog=noop_progress, project="wikipedia"):
    rep.log(T("m_wiki_search", lang, topic))
    titles, offset = [], 0
    try:
        while len(titles) < limit:
            if stop.is_set():
                raise Stopped()
            data = wiki_api(lang, project, action="query", list="search", srsearch=topic,
                            srlimit=min(50, limit - len(titles)), sroffset=offset)
            hits = data.get("query", {}).get("search", [])
            titles += [h["title"] for h in hits]
            if not hits or "continue" not in data:
                break
            offset = data["continue"]["sroffset"]
    except (OSError, ValueError, KeyError) as e:
        rep.log(T("m_net_err", e))
        return []
    rep.log(T("m_wiki_found", len(titles)))
    docs, fails = [], 0
    for i, title in enumerate(titles):
        if stop.is_set():
            raise Stopped()
        try:
            data = wiki_api(lang, project, action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
            page = next(iter(data["query"]["pages"].values()))
            text = clean_wiki(page.get("extract", ""))
            fails = 0
        except (OSError, ValueError, KeyError, StopIteration) as e:
            fails += 1
            rep.log(T("m_net_err", e))
            if fails >= 3:
                rep.log(T("m_net_abort"))
                break
            continue
        if text.strip():
            docs.append(("%s:%s:%s" % (project, lang, title), text))
        prog((i + 1) / len(titles))
        time.sleep(0.1)
    return docs


def fetch_urls(urls, rep, stop, prog=noop_progress):
    rep.log(T("m_urls", len(urls)))
    docs, fails = [], 0
    for i, url in enumerate(urls):
        if stop.is_set():
            raise Stopped()
        if not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        try:
            raw, charset, ctype = http_get(url)
            fails = 0
        except (OSError, ValueError) as e:
            fails += 1
            rep.log(T("m_net_err", "%s (%s)" % (e, url)))
            if fails >= 3:
                rep.log(T("m_net_abort"))
                break
            continue
        if ctype == "application/pdf":
            rep.log(T("m_url_pdf", url))
            continue
        text = decode_bytes(raw, charset)
        if "html" in ctype or "<html" in text[:2000].lower():
            text = html_to_text(text)
        if text.strip():
            docs.append((url, text))
        prog((i + 1) / len(urls))
    return docs


GUT_START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
GUT_END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG", re.I)
SKIP_LINK_EXT = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".pdf", ".zip", ".rar", ".gz", ".mp3", ".mp4",
                 ".avi", ".css", ".js", ".ico", ".xml", ".exe", ".docx", ".xlsx", ".epub")


def strip_gutenberg(text):
    m = GUT_START.search(text)
    if m:
        text = text[m.end():]
    m = GUT_END.search(text)
    if m:
        text = text[:m.start()]
    return text


def fetch_gutenberg(query, lang, limit, rep, stop, prog=noop_progress):
    rep.log(T("m_gut_search", lang, query))
    url = "https://gutendex.com/books?" + urllib.parse.urlencode({"search": query, "languages": lang})
    books = []
    try:
        while url and len(books) < limit:
            if stop.is_set():
                raise Stopped()
            data = json.loads(http_get(url)[0].decode("utf-8"))
            books += data.get("results", [])
            url = data.get("next")
    except (OSError, ValueError) as e:
        rep.log(T("m_net_err", e))
        return []
    books = books[:limit]
    rep.log(T("m_gut_found", len(books)))
    docs = []
    for i, book in enumerate(books):
        if stop.is_set():
            raise Stopped()
        link = next((v for k, v in book.get("formats", {}).items()
                     if k.startswith("text/plain") and not v.lower().endswith(".zip")), None)
        if link:
            try:
                raw, charset, _ = http_get(link)
                text = strip_gutenberg(decode_bytes(raw, charset))
                if text.strip():
                    docs.append(("gutenberg:%s" % book.get("title", "?"), text))
            except (OSError, ValueError) as e:
                rep.log(T("m_net_err", e))
        prog((i + 1) / len(books))
        time.sleep(0.3)
    return docs


def strip_ns(tag):
    return tag.rsplit("}", 1)[-1]


def parse_feed(raw):
    root = ET.fromstring(raw)
    items = []
    for el in root.iter():
        if strip_ns(el.tag) not in ("item", "entry"):
            continue
        rec = {"title": "", "content": "", "summary": "", "link": ""}
        for ch in el:
            name = strip_ns(ch.tag)
            if name == "title":
                rec["title"] = (ch.text or "").strip()
            elif name in ("encoded", "content"):
                rec["content"] = ch.text or ""
            elif name in ("description", "summary"):
                rec["summary"] = ch.text or ""
            elif name == "link" and not rec["link"]:
                rec["link"] = (ch.get("href") or ch.text or "").strip()
        rec["body"] = rec["content"] or rec["summary"]
        items.append(rec)
    return items


def fetch_rss(url, limit, rep, stop, prog=noop_progress):
    rep.log(T("m_rss", url))
    try:
        items = parse_feed(http_get(url)[0])
    except (OSError, ValueError, ET.ParseError) as e:
        rep.log(T("m_net_err", e))
        return []
    items = items[:limit]
    rep.log(T("m_rss_items", len(items)))
    docs = []
    for i, item in enumerate(items):
        if stop.is_set():
            raise Stopped()
        text = html_to_text(item["body"]).strip()
        if len(text) < 500 and item["link"].lower().startswith(("http://", "https://")):
            try:
                raw, charset, ctype = http_get(item["link"])
                page = html_to_text(decode_bytes(raw, charset)).strip()
                if len(page) > len(text):
                    text = page
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        if text:
            docs.append((item["link"] or url, (item["title"] + "\n\n" + text) if item["title"] else text))
        prog((i + 1) / len(items))
    return docs


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def load_robots(start):
    parts = urllib.parse.urlsplit(start)
    rp = urllib.robotparser.RobotFileParser()
    try:
        raw, charset, _ = http_get("%s://%s/robots.txt" % (parts.scheme, parts.netloc), timeout=10)
        rp.parse(decode_bytes(raw, charset).splitlines())
    except OSError:
        rp.parse([])
    return rp


def crawl_site(start, pages, rep, stop, prog=noop_progress):
    if not start.lower().startswith(("http://", "https://")):
        start = "https://" + start
    host = urllib.parse.urlsplit(start).netloc
    rp = load_robots(start)
    delay = max(1.0, float(rp.crawl_delay(USER_AGENT) or 0))
    rep.log(T("m_crawl", start, pages))
    todo, seen, docs, fails = deque([start]), {start}, [], 0
    while todo and len(docs) < pages:
        if stop.is_set():
            raise Stopped()
        url = todo.popleft()
        if not rp.can_fetch(USER_AGENT, url):
            rep.log(T("m_crawl_robots", url))
            continue
        try:
            raw, charset, ctype = http_get(url)
            fails = 0
        except (OSError, ValueError) as e:
            fails += 1
            rep.log(T("m_net_err", "%s (%s)" % (e, url)))
            if fails >= 3:
                rep.log(T("m_net_abort"))
                break
            continue
        if "html" not in ctype:
            continue
        page = decode_bytes(raw, charset)
        text = html_to_text(page)
        if text.strip():
            docs.append((url, text))
        parser = LinkParser()
        try:
            parser.feed(page)
        except Exception:
            pass
        for href in parser.links:
            link = urllib.parse.urldefrag(urllib.parse.urljoin(url, href))[0]
            parts = urllib.parse.urlsplit(link)
            if parts.scheme not in ("http", "https") or parts.netloc != host or len(link) > 300:
                continue
            if parts.path.lower().endswith(SKIP_LINK_EXT) or link in seen:
                continue
            seen.add(link)
            todo.append(link)
        prog(len(docs) / pages)
        time.sleep(delay)
    return docs


def collect_source(src, rep, stop, prog=noop_progress):
    kind, value = src["kind"], src["value"]
    count, lang = int(src.get("count", 40)), src.get("lang", "ru")
    if kind == "folder":
        return read_folder(Path(value).expanduser(), rep, stop, prog)
    if kind in ("wikipedia", "wikisource"):
        return fetch_wikipedia(value, lang, count, rep, stop, prog, kind)
    if kind == "gutenberg":
        return fetch_gutenberg(value, lang, count, rep, stop, prog)
    if kind == "rss":
        return fetch_rss(value, count, rep, stop, prog)
    if kind == "site":
        return crawl_site(value, count, rep, stop, prog)
    if kind == "urls":
        return fetch_urls([u.strip() for u in value.splitlines() if u.strip()], rep, stop, prog)
    return []


def split_paragraphs(text):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = URL_RE.sub(" ", CONTROL.sub("", text))
    out = []
    for block in BLOCKS.split(text):
        lines = [SPACES.sub(" ", ln).strip() for ln in block.split("\n")]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        if len(lines) > 1 and sum(map(len, lines)) / len(lines) > 45 and max(map(len, lines)) < 140:
            lines = [" ".join(lines)]
        out.extend(lines)
    return out


STOPWORDS = {
    "en": set("the of and to in is that it for was on with as by at from this be are".split()),
    "de": set("der die und in den von zu das mit sich des auf für ist im dem nicht ein eine".split()),
    "fr": set("le la les de des et en un une du que est pour qui dans ce il pas sur".split()),
    "es": set("el la los de que y en un una por con para es del las se no su al lo".split()),
}
LATIN_LANGS = set(STOPWORDS)
MAX_REPEAT = 4.0
NEAR_INDEX_LIMIT = 150_000


def script_shares(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0, 0.0
    cyr = sum("\u0400" <= c <= "\u04ff" for c in letters) / len(letters)
    lat = sum(c.isascii() or "\u00c0" <= c <= "\u024f" for c in letters) / len(letters)
    return cyr, lat


def detect_lang(text):
    cyr, lat = script_shares(text)
    if cyr >= 0.6:
        low = text.casefold()
        uk = sum(low.count(c) for c in "іїєґ")
        ru = sum(low.count(c) for c in "ыэъё")
        return "uk" if uk > ru else "ru"
    if lat >= 0.6:
        words = re.findall(r"[^\W\d_]+", text.casefold())
        scores = {lang: sum(1 for w in words if w in sw) for lang, sw in STOPWORDS.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "latin"
    return "other"


def lang_ok(text, want):
    if want == "any":
        return True
    if len(text) < 60:
        cyr, lat = script_shares(text)
        return cyr >= 0.5 if want in ("ru", "uk") else lat >= 0.7
    found = detect_lang(text)
    return found == want or (found == "latin" and want in LATIN_LANGS)


def split_keywords(text):
    return [k.strip().casefold() for k in text.split(",") if k.strip()]


class ParagraphFilter:
    def __init__(self, clean):
        self.min_len = int(clean.get("min_len", MIN_PARAGRAPH))
        self.lang = clean.get("lang", "any")
        self.include = [k.casefold() for k in clean.get("include", [])]
        self.exclude = [k.casefold() for k in clean.get("exclude", [])]

    def reject(self, p):
        if len(p) < self.min_len or sum(c.isalpha() for c in p) < 0.4 * len(p):
            return "junk"
        if not lang_ok(p, self.lang):
            return "lang"
        low = p.casefold()
        if self.include and not any(k in low for k in self.include):
            return "keyword"
        if self.exclude and any(k in low for k in self.exclude):
            return "excluded"
        return None


class NearDup:
    def __init__(self, threshold=0.85, size=48):
        self.threshold = threshold
        self.size = size
        self.index = defaultdict(list)
        self.sketches = []
        self.full = False

    def sketch(self, text):
        words = re.findall(r"\w+", text.casefold())
        if len(words) < 12:
            return None
        grams = {hash(" ".join(words[i:i + 3])) for i in range(len(words) - 2)}
        return sorted(grams)[:self.size]

    def similar(self, a, b):
        sa, sb = set(a), set(b)
        union = sorted(sa | sb)[:self.size]
        return sum(1 for x in union if x in sa and x in sb) / len(union) >= self.threshold

    def seen(self, text):
        sk = self.sketch(text)
        if sk is None:
            return False
        for key in sk[:3]:
            for j in self.index.get(key, ()):
                if self.similar(sk, self.sketches[j]):
                    return True
        if len(self.sketches) < NEAR_INDEX_LIMIT:
            self.sketches.append(sk)
            for key in sk[:3]:
                self.index[key].append(len(self.sketches) - 1)
        else:
            self.full = True
        return False


def group_blocks(rows):
    blocks, last = [], None
    for row in rows:
        if row[2] != last:
            blocks.append([])
            last = row[2]
        blocks[-1].append(row)
    return blocks


def block_chars(block):
    return sum(len(r[1]) for r in block)


DATASET_FILES = ("train.txt", "val.txt", "dataset.jsonl", "meta.json", "chat.jsonl", "chat_train.txt", "chat_val.txt")
CHAT_USER, CHAT_BOT, CHAT_END = "<|user|>", "<|assistant|>", "<|end|>"
DASH_LINE = re.compile(r"^\s*[\u2014\u2013-]\s+(.+)$")
QA_BLOCK = re.compile(
    r"(?:^|\n)\s*(?:Вопрос|Question|Q)\s*[:.]\s*(.+?)\n+\s*(?:Ответ|Answer|A)\s*[:.]\s*(.+?)"
    r"(?=\n\s*\n|\n\s*(?:Вопрос|Question|Q)\s*[:.]|\Z)", re.S | re.I)
SYNTH_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYNTH_PROMPTS = {
    "ru": {"qa": "Прочитай текст и задай один короткий вопрос, на который этот текст отвечает. "
                 "Выведи только вопрос.\n\nТекст:\n{}",
           "paraphrase": "Перепиши текст своими словами, сохранив смысл и факты. "
                         "Выведи только новый текст.\n\nТекст:\n{}"},
    "en": {"qa": "Read the text and write one short question that this text answers. "
                 "Output only the question.\n\nText:\n{}",
           "paraphrase": "Rewrite the text in your own words, keeping the meaning and facts. "
                         "Output only the new text.\n\nText:\n{}"},
}


def md5key(text):
    return hashlib.md5(text.casefold().encode("utf-8")).digest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def snapshot_dataset(data_dir, keep=5):
    if not (data_dir / "train.txt").exists():
        return None
    versions = data_dir / "versions"
    versions.mkdir(exist_ok=True)
    nums = [int(p.name[1:4]) for p in versions.iterdir() if p.name[:1] == "v" and p.name[1:4].isdigit()]
    name = "v%03d-%s" % (max(nums, default=0) + 1, time.strftime("%Y%m%d-%H%M%S"))
    target = versions / name
    target.mkdir()
    for fname in DATASET_FILES:
        if (data_dir / fname).exists():
            shutil.copy2(data_dir / fname, target / fname)
    for old in sorted(p for p in versions.iterdir() if p.is_dir())[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return name


def list_versions(data_dir):
    versions = data_dir / "versions"
    out = []
    if versions.is_dir():
        for path in sorted(p for p in versions.iterdir() if p.is_dir()):
            meta = read_json(path / "meta.json")
            out.append({"name": path.name, "paragraphs": meta.get("paragraphs", 0),
                        "characters": meta.get("characters", 0)})
    return out


def restore_version(data_dir, name):
    source = data_dir / "versions" / name
    if not (source / "train.txt").exists():
        raise FileNotFoundError(name)
    snapshot_dataset(data_dir)
    for fname in DATASET_FILES:
        if (source / fname).exists():
            shutil.copy2(source / fname, data_dir / fname)
        elif (data_dir / fname).exists():
            (data_dir / fname).unlink()
    return name


def export_dataset(proj, rep):
    data_dir = proj / "dataset"
    if not (data_dir / "dataset.jsonl").exists():
        rep.log(T("m_no_docs"))
        return None
    out = proj / "export" / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "validation": []}
    for row in read_jsonl(data_dir / "dataset.jsonl"):
        rows["validation" if row.get("split") == "val" else "train"].append(
            {"text": row.get("text", ""), "source": row.get("source", "")})
    for split, items in rows.items():
        write_utf8(out / ("%s.jsonl" % split), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        for split, items in rows.items():
            pq.write_table(pa.Table.from_pylist(items), str(out / ("%s.parquet" % split)))
    except ImportError:
        rep.log(T("m_no_parquet"))
    if (data_dir / "chat.jsonl").exists():
        shutil.copy2(data_dir / "chat.jsonl", out / "chat.jsonl")
    card = ("---\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n    path: train.jsonl\n"
            "  - split: validation\n    path: validation.jsonl\n---\n\n# %s\n\nBuilt with DataForge. "
            "Train rows: %d, validation rows: %d.\n" % (proj.name, len(rows["train"]), len(rows["validation"])))
    write_utf8(out / "README.md", card)
    rep.log(T("m_ds_exported", out))
    return out


def extract_dialogs(text, min_len=8):
    pairs = []
    for m in QA_BLOCK.finditer(text):
        q, a = " ".join(m.group(1).split()), " ".join(m.group(2).split())
        if len(q) >= min_len and len(a) >= min_len:
            pairs.append((q, a))
    run = []
    for line in text.replace("\r", "").split("\n") + [None]:
        dash = DASH_LINE.match(line) if line is not None else None
        if dash:
            run.append(dash.group(1).strip())
        elif line is None or line.strip():
            for a, b in zip(run, run[1:]):
                if len(a) >= min_len and len(b) >= min_len:
                    pairs.append((a, b))
            run = []
    return pairs


def pairs_from_record(rec):
    out = []
    if not isinstance(rec, dict):
        return out
    user = rec.get("instruction") or rec.get("question") or rec.get("prompt")
    bot = rec.get("output") or rec.get("answer") or rec.get("response") or rec.get("completion")
    if isinstance(user, str) and isinstance(bot, str) and user.strip() and bot.strip():
        extra = rec.get("input")
        if rec.get("instruction") and isinstance(extra, str) and extra.strip():
            user = user + "\n" + extra
        out.append((user.strip(), bot.strip()))
    msgs = rec.get("messages") or rec.get("conversations")
    if isinstance(msgs, list):
        turns = [((m.get("role") or m.get("from") or "").lower(), m.get("content") or m.get("value") or "")
                 for m in msgs if isinstance(m, dict)]
        for (r1, t1), (r2, t2) in zip(turns, turns[1:]):
            if r1 in ("user", "human") and r2 in ("assistant", "gpt", "bot") and t1.strip() and t2.strip():
                out.append((t1.strip(), t2.strip()))
    return out


def chat_pairs_from_folder(folder):
    pairs = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".json", ".jsonl"):
            continue
        try:
            text = decode_bytes(path.read_bytes())
            if path.suffix.lower() == ".jsonl":
                records = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            else:
                data = json.loads(text)
                records = data if isinstance(data, list) else [data]
        except ValueError:
            continue
        for rec in records:
            pairs += pairs_from_record(rec)
    return pairs


def render_pair(user, bot):
    return "%s\n%s\n%s\n%s\n%s\n\n" % (CHAT_USER, user.strip(), CHAT_BOT, bot.strip(), CHAT_END)


def chat_prompt(history, message, max_chars=1200):
    blocks = []
    for user, bot in list(history) + [(message, None)]:
        block = "%s\n%s\n%s\n" % (CHAT_USER, user.strip(), CHAT_BOT)
        if bot is not None:
            block += "%s\n%s\n\n" % (bot.strip(), CHAT_END)
        blocks.append(block)
    while len(blocks) > 1 and sum(map(len, blocks)) > max_chars:
        blocks.pop(0)
    return "".join(blocks)


def cut_reply(text):
    for marker in (CHAT_END, CHAT_USER, CHAT_BOT):
        text = text.split(marker)[0]
    return text.strip()


def prompt_from_messages(messages):
    history, pending = [], None
    for m in messages:
        role, content = m.get("role"), m.get("content", "")
        if role == "user":
            if pending is not None:
                history.append((pending, ""))
            pending = content
        elif role == "assistant" and pending is not None:
            history.append((pending, content))
            pending = None
    return chat_prompt(history, pending if pending is not None else "")


def write_chat_pairs(data_dir, pairs):
    seen, rows = set(), []
    for user, bot in pairs:
        key = md5key(user + "\x00" + bot)
        if key in seen or len(user) < 5 or len(bot) < 5:
            continue
        seen.add(key)
        rows.append({"user": user, "assistant": bot})
    write_utf8(data_dir / "chat.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return len(rows)


def build_chat_dataset(data_dir, rep, plain_share=0.3):
    path = data_dir / "chat.jsonl"
    pairs = [(r["user"], r["assistant"]) for r in read_jsonl(path)] if path.exists() else []
    if not pairs:
        rep.log(T("m_chat_none"))
        return None
    rng = random.Random(1337)
    rng.shuffle(pairs)
    cut = max(1, int(len(pairs) * VAL_FRACTION)) if len(pairs) >= 20 else 0
    val, train = pairs[:cut], pairs[cut:]
    blocks = [render_pair(u, b) for u, b in train]
    want = sum(map(len, blocks)) * plain_share / (1 - plain_share)
    if plain_share > 0 and (data_dir / "train.txt").exists():
        paragraphs = (data_dir / "train.txt").read_text(encoding="utf-8").split("\n\n")
        rng.shuffle(paragraphs)
        acc = 0
        for p in paragraphs:
            if acc >= want:
                break
            blocks.append(p.strip() + "\n\n")
            acc += len(p)
    rng.shuffle(blocks)
    write_utf8(data_dir / "chat_train.txt", "".join(blocks))
    write_utf8(data_dir / "chat_val.txt", "".join(render_pair(u, b) for u, b in val))
    rep.log(T("m_chat_data", len(train), len(val)))
    return {"train": len(train), "val": len(val)}


def synthesize(proj, cfg, rep, stop):
    spec = cfg.get("synth") or {}
    kind = spec.get("kind", "none")
    if kind not in ("qa", "paraphrase"):
        return [], []
    if not HAS_TORCH:
        rep.log(T("m_no_torch"))
        return [], []
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        rep.log(T("m_no_hf"))
        return [], []
    data_dir = proj / "dataset"
    paragraphs = [p.strip() for p in (data_dir / "train.txt").read_text(encoding="utf-8").split("\n\n")
                  if 200 <= len(p.strip()) <= 1500]
    random.Random(1337).shuffle(paragraphs)
    paragraphs = paragraphs[:max(1, int(spec.get("count", 30)))]
    if not paragraphs:
        return [], []
    model_id = spec.get("model") or SYNTH_MODEL
    lang = "ru" if cyrillic_share("".join(paragraphs[:20])) >= 0.5 else "en"
    rep.log(T("m_synth_start", kind, model_id, len(paragraphs)))
    hw = detect_hw()
    dev = hw["device"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16 if dev == "cuda" and hw["bf16"] else torch.float32).to(dev).eval()
    except Exception as e:
        rep.log(T("m_synth_fail", e))
        return [], []
    pairs, docs, rows = [], [], []
    for i, p in enumerate(paragraphs):
        if stop.is_set():
            break
        try:
            chat = [{"role": "user", "content": SYNTH_PROMPTS[lang][kind].format(p)}]
            text_in = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            enc = tokenizer(text_in, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=64 if kind == "qa" else 400, do_sample=True,
                                     temperature=0.7, top_p=0.9,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            reply = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except Exception as e:
            rep.log(T("m_synth_fail", e))
            break
        rep.progress(0.2 + 0.05 * (i + 1) / len(paragraphs))
        if len(reply) < 10:
            continue
        rows.append({"kind": kind, "source": p[:80], "text": reply})
        if kind == "qa":
            pairs.append((reply, p))
        else:
            docs.append(("synthetic:paraphrase", reply))
    write_utf8(data_dir / "synthetic.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    rep.log(T("m_synth_done", len(rows)))
    return pairs, docs


def ids_tensor(ids):
    return torch.frombuffer(ids, dtype={2: torch.int16, 4: torch.int32, 8: torch.int64}[ids.itemsize])


def eval_windows(loss_fn, ids, block, batch, device="cpu", max_batches=40):
    data = ids_tensor(ids)
    starts = list(range(0, ((len(ids) - 1) // block) * block, block))[:max_batches * batch]
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            chunk = starts[i:i + batch]
            x = torch.stack([data[s:s + block] for s in chunk]).long().to(device)
            y = torch.stack([data[s + 1:s + 1 + block] for s in chunk]).long().to(device)
            total += to_float(loss_fn(x, y)) * len(chunk)
            count += len(chunk)
    return total / max(1, count), count * block


def evaluate_model(proj, rep):
    model_dir, data_dir = proj / "model", proj / "dataset"
    info = read_json(model_dir / "config.json")
    names = ("chat_val.txt", "val.txt") if info.get("chat") else ("val.txt",)
    text = ""
    for name in names:
        if (data_dir / name).exists():
            text = (data_dir / name).read_text(encoding="utf-8")
            if len(text) > 2000:
                break
    if not info or not HAS_TORCH or len(text) < 2000:
        rep.log(T("eval_none"))
        return None
    text = text[:600000]
    dev = detect_hw()["device"]
    if info.get("mode") == "finetune":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "merged"))
        model = AutoModelForCausalLM.from_pretrained(str(model_dir / "merged")).to(dev).eval()
        ids = hf_encode(tokenizer, text, len(text))
        max_pos = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", 512)
        block = min(128, max_pos)
        loss, tokens = eval_windows(lambda x, y: model(input_ids=x, labels=x).loss, ids, block, 8, dev)
    else:
        model, tok, dev = load_model(model_dir)
        ids = tok.encode(text)
        block = model.c["block_size"]
        loss, tokens = eval_windows(lambda x, y: model(x, y)[1], ids, block, 16, dev)
    cpt = len(text) / max(1, len(ids))
    result = {"loss": loss, "ppl": math.exp(min(20.0, loss)), "bpc": loss / math.log(2) / cpt, "tokens": tokens}
    rep.log(T("eval_result", result["loss"], result["ppl"], result["bpc"], result["tokens"]))
    return result


def build_dataset(groups, out_dir, rep, clean=None, weights=None, append=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = clean or {}
    rng = random.Random(1337)
    flt = ParagraphFilter(clean)
    near = NearDup() if clean.get("near_dup") else None
    exact = set()
    stats = Counter()
    old_train, old_val = [], []
    jsonl = out_dir / "dataset.jsonl"
    if append and jsonl.exists():
        for row in read_jsonl(jsonl):
            text = row.get("text", "")
            exact.add(md5key(text))
            if near is not None:
                near.seen(text)
            (old_val if row.get("split") == "val" else old_train).append((row.get("source", ""), text, -1))
        rep.log(T("m_ds_append", len(old_train) + len(old_val)))
    elif jsonl.exists():
        archived = snapshot_dataset(out_dir)
        if archived:
            rep.log(T("m_ds_archived", archived))
    n_docs = 0
    per_group = []
    for docs in groups:
        docs = list(docs)
        n_docs += len(docs)
        rng.shuffle(docs)
        rows = []
        for di, (source, text) in enumerate(docs):
            for p in split_paragraphs(text):
                reason = flt.reject(p)
                if reason:
                    stats[reason] += 1
                    continue
                key = md5key(p)
                if key in exact:
                    stats["dup"] += 1
                    continue
                if near is not None and near.seen(p):
                    stats["near"] += 1
                    continue
                exact.add(key)
                rows.append((source, p, di))
        per_group.append(rows)
    if near is not None and near.full:
        rep.log(T("m_near_full"))
    rep.log(T("m_clean", stats["junk"], stats["lang"], stats["keyword"], stats["excluded"], stats["dup"], stats["near"]))
    if not any(per_group):
        rep.log(T("m_empty"))
        return None

    train_rows, val_rows = [], []
    for rows in per_group:
        chars = sum(len(r[1]) for r in rows)
        cut, acc = len(rows), 0
        while cut > 1 and acc < chars * VAL_FRACTION:
            cut -= 1
            acc += len(rows[cut][1])
        train_rows.append(rows[:cut])
        val_rows.append(rows[cut:])
    avail = [sum(len(r[1]) for r in rows) for rows in train_rows]
    if weights is None:
        share = [float(a) for a in avail]
    else:
        share = [float(w) if avail[i] > 0 else 0.0 for i, w in enumerate(weights)]
    total_share = sum(share)
    active = [i for i in range(len(avail)) if avail[i] > 0 and share[i] > 0]
    if not active or total_share <= 0:
        rep.log(T("m_empty"))
        return None
    share = [s / total_share for s in share]
    budget = min(min(avail[i] * MAX_REPEAT / share[i] for i in active), float(sum(avail)))
    blocks, mix_info = [], []
    for i in active:
        target = budget * share[i]
        source_blocks = group_blocks(train_rows[i])
        taken, acc = [], 0
        while acc < target and source_blocks:
            for b in source_blocks:
                taken.append(b)
                acc += block_chars(b)
                if acc >= target:
                    break
        blocks += taken
        mix_info.append({"group": i, "available": avail[i], "used": acc, "repeat": acc / avail[i], "share": share[i]})
        if weights is not None:
            rep.log(T("m_mix", i + 1, 100.0 * min(1.0, acc / avail[i]), acc / avail[i], 100.0 * share[i]))
    blocks += [[r] for r in old_train]
    rng.shuffle(blocks)
    train = [r for b in blocks for r in b]
    val = old_val + [r for rows in val_rows for r in rows]
    write_utf8(out_dir / "train.txt", "\n\n".join(r[1] for r in train) + "\n")
    write_utf8(out_dir / "val.txt", "\n\n".join(r[1] for r in val) + ("\n" if val else ""))
    with open(jsonl, "w", encoding="utf-8", newline="\n") as f:
        for split, part in (("train", train), ("val", val)):
            for source, p, _ in part:
                f.write(json.dumps({"source": source, "split": split, "text": p}, ensure_ascii=False) + "\n")
    total_chars = sum(len(r[1]) for r in train) + sum(len(r[1]) for r in val)
    meta = {
        "documents": n_docs, "paragraphs": len(train) + len(val), "train_paragraphs": len(train),
        "val_paragraphs": len(val), "characters": total_chars, "duplicates_removed": stats["dup"] + stats["near"],
        "junk_removed": stats["junk"] + stats["lang"] + stats["keyword"] + stats["excluded"], "mix": mix_info,
        "appended": bool(append), "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_utf8(out_dir / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
    rep.log(T("m_dataset", meta["paragraphs"], len(train), len(val), total_chars,
              meta["duplicates_removed"], meta["junk_removed"]))
    rep.log(T("m_dataset_path", out_dir))
    if total_chars < 100_000:
        rep.log(T("m_small"))
    return meta


PRE_PATTERN = r"\s?[^\W\d_]+|\s?\d+|\s?[^\s\w]+|\s?_+|\s+(?!\S)|\s+"
PRE = re.compile(PRE_PATTERN)


def merge_word(word, a, b):
    out, i, n = [], 0, len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, alphabet, merges):
        self.alphabet = list(alphabet)
        self.merges = [tuple(m) for m in merges]
        self.vocab = self.alphabet + [a + b for a, b in self.merges]
        self.t2i = {t: i for i, t in enumerate(self.vocab)}
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.alpha_set = set(self.alphabet)
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def to_dict(self):
        return {"alphabet": self.alphabet, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["alphabet"], d["merges"])

    def normalize(self, text):
        extra = set(text) - self.alpha_set
        if extra:
            text = text.translate({ord(c): "\ufffd" for c in extra})
        return text

    def encode_word(self, word):
        ids = self.cache.get(word)
        if ids is None:
            syms = list(word)
            while len(syms) > 1:
                best, best_rank = None, None
                for pair in zip(syms, syms[1:]):
                    r = self.rank.get(pair)
                    if r is not None and (best_rank is None or r < best_rank):
                        best, best_rank = pair, r
                if best is None:
                    break
                syms = merge_word(syms, best[0], best[1])
            ids = [self.t2i[s] for s in syms]
            self.cache[word] = ids
        return ids

    def encode(self, text):
        out = array("h")
        for m in PRE.finditer(self.normalize(text)):
            out.extend(self.encode_word(m.group()))
        return out

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


def train_bpe(text, vocab_size, max_words=50000):
    counts_chars = Counter(text)
    alphabet = sorted(c for c, n in counts_chars.items() if n >= 2 and c != "\ufffd") + ["\ufffd"]
    text = Tokenizer(alphabet, []).normalize(text)
    freq = Counter(m.group() for m in PRE.finditer(text))
    common = freq.most_common(max_words)
    words = [list(w) for w, _ in common]
    weights = [c for _, c in common]
    pair_counts = defaultdict(int)
    where = defaultdict(set)
    for i, w in enumerate(words):
        for pair in zip(w, w[1:]):
            pair_counts[pair] += weights[i]
            where[pair].add(i)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapify(heap)
    merges = []
    target = max(0, vocab_size - len(alphabet))
    while heap and len(merges) < target:
        neg, pair = heappop(heap)
        current = pair_counts.get(pair, 0)
        if current != -neg:
            if current > 0:
                heappush(heap, (-current, pair))
            continue
        if current < 2:
            break
        a, b = pair
        merges.append(pair)
        changed = set()
        for i in where.pop(pair):
            w, weight = words[i], weights[i]
            for q in zip(w, w[1:]):
                pair_counts[q] -= weight
            w = merge_word(w, a, b)
            words[i] = w
            for q in zip(w, w[1:]):
                pair_counts[q] += weight
                where[q].add(i)
                changed.add(q)
        pair_counts.pop(pair, None)
        for q in changed:
            if pair_counts[q] > 0:
                heappush(heap, (-pair_counts[q], q))
    return alphabet, merges


class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        e = c["n_embd"]
        self.n_head = c["n_head"]
        self.drop_p = c["dropout"]
        self.qkv = nn.Linear(e, 3 * e, bias=False)
        self.proj = nn.Linear(e, e, bias=False)
        self.resid = nn.Dropout(c["dropout"])

    def forward(self, x):
        b, t, e = x.shape
        h = self.n_head
        q, k, v = self.qkv(x).split(e, dim=2)
        q = q.view(b, t, h, e // h).transpose(1, 2)
        k = k.view(b, t, h, e // h).transpose(1, 2)
        v = v.view(b, t, h, e // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop_p if self.training else 0.0, is_causal=True)
        return self.resid(self.proj(y.transpose(1, 2).contiguous().view(b, t, e)))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        e = c["n_embd"]
        self.ln1 = nn.LayerNorm(e)
        self.attn = CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(e)
        self.fc1 = nn.Linear(e, 4 * e)
        self.fc2 = nn.Linear(4 * e, e)
        self.drop = nn.Dropout(c["dropout"])

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        e = c["n_embd"]
        self.c = c
        self.wte = nn.Embedding(c["vocab_size"], e)
        self.wpe = nn.Embedding(c["block_size"], e)
        self.drop = nn.Dropout(c["dropout"])
        self.blocks = nn.ModuleList([Block(c) for _ in range(c["n_layer"])])
        self.ln_f = nn.LayerNorm(e)
        self.head = nn.Linear(e, c["vocab_size"], bias=False)
        self.head.weight = self.wte.weight
        self.apply(self.init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c["n_layer"]))

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def generate_text(model, tok, prompt, max_new=200, temperature=0.8, top_k=40, device="cpu", only_new=False):
    model.eval()
    ids = list(tok.encode(prompt)) or [0]
    n_prompt = len(ids)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    block = model.c["block_size"]
    with torch.no_grad():
        for _ in range(max_new):
            logits, _ = model(x[:, -block:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                top, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            x = torch.cat([x, nxt], dim=1)
    out = x[0].tolist()
    return tok.decode(out[n_prompt:] if only_new else out)


SIZES = {"nano": (2, 4, 96), "tiny": (3, 4, 128), "small": (4, 4, 256),
         "medium": (6, 6, 384), "large": (8, 8, 512), "xl": (12, 12, 768)}
SIZE_ORDER = ["nano", "tiny", "small", "medium", "large", "xl"]


def est_params(name, vocab, block):
    layers, _, e = SIZES[name]
    return 12 * layers * e * e + vocab * e + block * e


def pick_vocab(n_chars, gpu):
    v = 500 if n_chars < 300_000 else 1000 if n_chars < 2_000_000 else 2000 if n_chars < 10_000_000 else 4000
    return v if gpu else min(v, 2000)


def cpu_bf16():
    try:
        return bool(torch.cpu._is_avx512_bf16_supported() or torch.cpu._is_amx_tile_supported())
    except Exception:
        return False


def detect_hw():
    hw = {"device": "cpu", "name": "CPU", "cores": os.cpu_count() or 1, "vram": 0.0, "bf16": False}
    if HAS_TORCH:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            hw.update(device="cuda", name=props.name, vram=props.total_memory / 2 ** 30,
                      bf16=bool(torch.cuda.is_bf16_supported()))
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            hw.update(device="mps", name="Apple GPU")
        else:
            hw["bf16"] = cpu_bf16()
    return hw


def amp_device(hw, precision):
    dev = hw["device"]
    if dev not in ("cuda", "cpu") or precision == "fp32":
        return None
    return dev if (precision == "bf16" or hw.get("bf16")) else None


def amp_context(device_type):
    if device_type is None or not HAS_TORCH:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


def bench_flops(device):
    n = 1024
    dtype = torch.float16 if device == "cuda" else torch.float32
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    for _ in range(3):
        a @ b
    sync()
    count, t0 = 0, time.time()
    while time.time() - t0 < 0.6:
        for _ in range(8):
            a @ b
        sync()
        count += 8
    return 2 * n ** 3 * count / (time.time() - t0)


def autotune(n_tokens, vocab, hw, minutes, choice, flops):
    gpu = hw["device"] != "cpu"
    block = 256 if gpu else 128
    while block > 32 and n_tokens < block * 60:
        block //= 2
    batch = 64 if gpu else 32
    if hw["device"] == "cuda" and hw["vram"] < 8:
        batch = 32
    budget = flops * (0.15 if gpu else 0.2) * minutes * 60
    if choice == "auto":
        name = "nano"
        for cand in SIZE_ORDER:
            n = est_params(cand, vocab, block)
            if n <= 3 * n_tokens and budget / (6 * n) >= 5 * n:
                name = cand
    else:
        name = choice
    n_params = est_params(name, vocab, block)
    planned = min(budget / (6 * n_params), 40 * n_tokens)
    epochs = planned / n_tokens
    dropout = 0.0 if epochs <= 1.5 else 0.1 if epochs <= 6 else 0.2
    lr = 2e-3 if n_params < 2e6 else 1e-3 if n_params < 15e6 else 6e-4 if n_params < 60e6 else 3e-4
    layers, heads, e = SIZES[name]
    model_cfg = {"n_layer": layers, "n_head": heads, "n_embd": e, "block_size": block,
                 "dropout": dropout, "vocab_size": vocab}
    train_cfg = {"name": name, "n_params": n_params, "batch": batch, "lr": lr, "epochs": epochs,
                 "max_iters": max(50, int(planned / (batch * block))), "minutes": minutes}
    return model_cfg, train_cfg


def resume_plan(mc, hw, n_tokens, minutes, lr):
    gpu = hw["device"] != "cpu"
    batch = 64 if gpu else 32
    if hw["device"] == "cuda" and hw["vram"] < 8:
        batch = 32
    block = mc["block_size"]
    n_params = 12 * mc["n_layer"] * mc["n_embd"] ** 2 + (mc["vocab_size"] + block) * mc["n_embd"]
    max_iters = max(50, int(40 * n_tokens / (batch * block)))
    return {"name": "resume", "n_params": n_params, "batch": batch, "lr": lr * 0.5, "minutes": minutes,
            "epochs": max_iters * batch * block / max(1, n_tokens), "max_iters": max_iters}


RUNNER_HEAD = '''"""Standalone runner generated by DataForge. Requires: pip install torch

Usage:
    python run_model.py
    python run_model.py --prompt "Some text" --tokens 300 --temperature 0.8
Type /q to leave the interactive mode.
"""
import argparse
import json
import math
import os
import re
from array import array

import torch
import torch.nn as nn
import torch.nn.functional as F

PRE = re.compile(@@PRE@@)
CHAT_USER, CHAT_BOT, CHAT_END = "<|user|>", "<|assistant|>", "<|end|>"

'''

RUNNER_MAIN = '''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--chat", action="store_true", help="dialog format with history")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(here, "model.pt"), map_location="cpu", weights_only=True)
    model = GPT(ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    with open(os.path.join(here, "tokenizer.json"), encoding="utf-8") as f:
        tok = Tokenizer.from_dict(json.load(f))
    history = []

    def answer(text):
        if args.chat:
            prompt = chat_prompt(history, text)
            reply = cut_reply(generate_text(model, tok, prompt, args.tokens, args.temperature, args.top_k, device, True))
            history.append((text, reply))
            return reply
        return generate_text(model, tok, text, args.tokens, args.temperature, args.top_k, device)

    if args.prompt is not None:
        print(answer(args.prompt))
        return
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() == "/q":
            break
        print(answer(text))


if __name__ == "__main__":
    main()
'''


RUNNER_HF = '''"""Standalone runner for the fine-tuned model. Requires: pip install torch transformers

Usage:
    python run_model.py
    python run_model.py --prompt "Some text" --tokens 300 --temperature 0.8
Add --chat for the dialog format with history. Type /q to leave the interactive mode.
"""
import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate(model, tokenizer, prompt, n, temperature, top_k, device):
    enc = tokenizer(prompt or "\\n", return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=True, temperature=max(temperature, 1e-5),
                             top_k=top_k, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(out[0], skip_special_tokens=True)


CHAT_USER, CHAT_BOT, CHAT_END = "<|user|>", "<|assistant|>", "<|end|>"


def chat_prompt(history, message, max_chars=1200):
    blocks = []
    for user, bot in list(history) + [(message, None)]:
        block = "%s\\n%s\\n%s\\n" % (CHAT_USER, user.strip(), CHAT_BOT)
        if bot is not None:
            block += "%s\\n%s\\n\\n" % (bot.strip(), CHAT_END)
        blocks.append(block)
    while len(blocks) > 1 and sum(map(len, blocks)) > max_chars:
        blocks.pop(0)
    return "".join(blocks)


def cut_reply(text):
    for marker in (CHAT_END, CHAT_USER, CHAT_BOT):
        text = text.split(marker)[0]
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--chat", action="store_true")
    args = ap.parse_args()
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "merged")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(here)
    model = AutoModelForCausalLM.from_pretrained(here).to(device).eval()
    history = []

    def answer(text):
        if args.chat:
            prompt = chat_prompt(history, text)
            full = generate(model, tokenizer, prompt, args.tokens, args.temperature, args.top_k, device)
            reply = cut_reply(full[len(tokenizer.decode(tokenizer(prompt)["input_ids"], skip_special_tokens=True)):])
            history.append((text, reply))
            return reply
        return generate(model, tokenizer, text, args.tokens, args.temperature, args.top_k, device)

    if args.prompt is not None:
        print(answer(args.prompt))
        return
    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip() == "/q":
            break
        print(answer(prompt))


if __name__ == "__main__":
    main()
'''


def module_source():
    if getattr(sys, "frozen", False):
        path = Path(getattr(sys, "_MEIPASS", ".")) / "dataforge.py"
    else:
        path = Path(__file__)
    return path.read_text(encoding="utf-8")


def source_of(names):
    text = module_source()
    found = {n.name: ast.get_source_segment(text, n) for n in ast.parse(text).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    return "\n\n\n".join(found[name] for name in names)


def write_runner(path, mode="scratch"):
    if mode == "finetune":
        write_utf8(path, RUNNER_HF)
        return
    names = ("merge_word", "Tokenizer", "CausalSelfAttention", "Block", "GPT", "generate_text", "chat_prompt", "cut_reply")
    head = RUNNER_HEAD.replace("@@PRE@@", repr(PRE_PATTERN))
    write_utf8(path, head + source_of(names) + "\n" + RUNNER_MAIN)


def load_model(model_dir):
    if not HAS_TORCH:
        raise RuntimeError(T("m_no_torch"))
    ck = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model = GPT(ck["config"])
    model.load_state_dict(ck["state_dict"])
    device = detect_hw()["device"]
    model.to(device).eval()
    tok = Tokenizer.from_dict(json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8")))
    return model, tok, device


RESOURCE_LEVELS = {
    "eco": {"threads": 0.5, "load": 0.6, "nice": 10, "accum": 2},
    "balanced": {"threads": 0.75, "load": 0.9, "nice": 5, "accum": 1},
    "max": {"threads": 1.0, "load": 1.0, "nice": 0, "accum": 1},
}


def to_float(x):
    return float(x.item()) if hasattr(x, "item") else float(x)


def weight_norm(model):
    total = 0.0
    for p in model.parameters():
        total += float(p.detach().float().pow(2).sum())
    return math.sqrt(total)


def nap(seconds, stop):
    end = time.time() + seconds
    while time.time() < end and not stop.is_set():
        time.sleep(min(0.2, max(0.0, end - time.time())))


def apply_resources(level, hw, rep):
    cfg = RESOURCE_LEVELS.get(level, RESOURCE_LEVELS["balanced"])
    threads = max(1, int(hw["cores"] * cfg["threads"]))
    state = {"threads": None, "win": False}
    if HAS_TORCH:
        state["threads"] = torch.get_num_threads()
        torch.set_num_threads(threads)
    if cfg["nice"]:
        try:
            if sys.platform.startswith("linux") and hasattr(os, "setpriority") and hasattr(threading, "get_native_id"):
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), cfg["nice"])
            elif sys.platform == "win32":
                import ctypes
                kernel = ctypes.windll.kernel32
                kernel.GetCurrentProcess.restype = ctypes.c_void_p
                kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
                kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
                state["win"] = True
        except (OSError, AttributeError, ValueError):
            pass
    rep.log(T("m_resources", T("res_" + level if level in RESOURCE_LEVELS else "res_balanced"), threads,
              int(cfg["load"] * 100)))
    return threads, cfg, state


def restore_resources(state):
    if HAS_TORCH and state.get("threads"):
        torch.set_num_threads(state["threads"])
    if state.get("win"):
        try:
            import ctypes
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x20)
        except (OSError, AttributeError):
            pass


def describe_settings(mode, mc, tc, extra):
    lines = [
        (T("d_optimizer"), T("d_optimizer_val")),
        (T("d_schedule"), T("d_schedule_val", 100 * extra["warm"], tc["lr"], tc["lr"] * 0.1)),
        (T("d_loss"), T("d_loss_val")),
        (T("d_init"), T("d_init_val") if mode == "scratch" else T("d_init_ft")),
        (T("d_decay"), T("d_decay_val", "0.1" if mode == "scratch" else "0")),
        (T("d_clip"), T("d_clip_val")),
        (T("d_batch"), T("d_batch_val", extra["batch"], extra["block"], extra["accum"])),
        (T("d_dropout"), str(mc.get("dropout", 0.05))),
        (T("d_precision"), extra["precision"]),
        (T("d_params"), T("d_params_val", extra["total"] / 1e6, extra["trainable"] / 1e6)),
        (T("d_threads"), T("d_threads_val", extra["threads"], int(extra["load"] * 100))),
    ]
    return lines


def run_loop(rep, stop, model, opt, loss_fn, get_batch, snapshot, plan, pause=None, checkpoint=None):
    lr_max, warm = plan["lr"], plan.get("warm", 0.04)
    lr_min = lr_max * 0.1
    accum, load = plan.get("accum", 1), plan.get("load", 1.0)
    budget_s, max_iters, tokens_per_iter = plan["minutes"] * 60, plan["max_iters"], plan["tokens_per_iter"]
    n_tokens, autosave_s = plan.get("n_tokens", 0), plan.get("autosave_s", 0)
    start = plan.get("start", {})
    it0, trained_s = start.get("it", 0), start.get("elapsed", 0.0)

    def lr_at(p):
        if p < warm:
            return lr_max * max(p / warm, 0.05)
        return lr_min + (lr_max - lr_min) * 0.5 * (1 + math.cos(math.pi * (p - warm) / (1 - warm)))

    def evaluate(rounds=8):
        model.eval()
        total = 0.0
        with torch.no_grad():
            for _ in range(rounds):
                x, y = get_batch("val")
                total += loss_fn(x, y).item()
        model.train()
        return total / rounds

    interval = min(60.0, max(5.0, budget_s / 30))
    iter_interval = max(50, max_iters // 20)
    best, best_val, bad = None, float("inf"), 0
    t0, paused = time.time(), 0.0

    def clock():
        return trained_s + (time.time() - t0 - paused)

    last_eval, last_eval_it, last_ui, last_save = clock(), it0, clock(), clock()
    it, last_loss, last_gn, history = it0, None, None, []
    model.train()
    while True:
        if pause is not None and pause.is_set() and not stop.is_set():
            if checkpoint:
                checkpoint({"it": it, "elapsed": clock()})
            rep.log(T("m_paused"))
            p0 = time.time()
            while pause.is_set() and not stop.is_set():
                time.sleep(0.2)
            paused += time.time() - p0
            rep.log(T("m_resumed"))
            continue
        elapsed = clock()
        prog = min(1.0, max(elapsed / budget_s, it / max_iters))
        if prog >= 1.0:
            break
        if stop.is_set():
            rep.log(T("stopped"))
            break
        lr = lr_at(prog)
        for g in opt.param_groups:
            g["lr"] = lr
        t_step = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = get_batch("train")
            loss = loss_fn(x, y)
            (loss if accum == 1 else loss / accum).backward()
        last_gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        it += 1
        last_loss = loss.detach()
        if load < 1.0:
            nap((time.time() - t_step) * (1.0 / load - 1.0), stop)
        now = clock()
        left = min(max(0.0, budget_s - now), (max_iters - it) * max(1e-9, now - trained_s) / max(1, it - it0))
        if now - last_ui >= 1.0:
            last_ui = now
            rep.progress(0.25 + 0.75 * prog, T("st_train", it, fmt_time(left)))
        if autosave_s and checkpoint and now - last_save >= autosave_s:
            last_save = now
            checkpoint({"it": it, "elapsed": now})
            rep.log(T("m_autosave", it))
        if now - last_eval >= interval or it - last_eval_it >= iter_interval:
            last_eval, last_eval_it = now, it
            val_loss, train_loss = evaluate(), to_float(last_loss)
            if not math.isfinite(train_loss):
                rep.log(T("m_nan"))
                break
            tps = (it - it0) * tokens_per_iter / max(1e-9, now - trained_s)
            row = {"t": now, "step": it, "train": train_loss, "val": val_loss, "ppl": math.exp(min(20.0, val_loss)),
                   "lr": lr, "gnorm": to_float(last_gn) if last_gn is not None else 0.0,
                   "wnorm": weight_norm(model), "tps": tps, "tokens": it * tokens_per_iter,
                   "epoch": it * tokens_per_iter / n_tokens if n_tokens else 0.0}
            history.append(row)
            rep.metric(row)
            rep.log(T("m_step", it, train_loss, val_loss, row["ppl"], row["gnorm"], lr, tps,
                      fmt_time(now), fmt_time(left)))
            if val_loss < best_val - 1e-4:
                best, best_val, bad = snapshot(), val_loss, 0
            else:
                bad += 1
                if bad >= 6 and prog > 0.3:
                    rep.log(T("m_early"))
                    break
    final_val = evaluate(16)
    if best is None or final_val < best_val:
        best, best_val = snapshot(), final_val
    last_train = to_float(last_loss) if last_loss is not None else float("nan")
    return {"best": best, "best_val": best_val, "steps": it, "history": history, "last_train": last_train,
            "tokens": it * tokens_per_iter, "elapsed": clock()}


def make_optimizer(model, lr):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


def probe_lr(rep, stop, make_trial, batches, base_lr, steps=30):
    results = []
    for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
        if stop.is_set():
            raise Stopped()
        lr = base_lr * mult
        model, opt, loss_fn = make_trial(lr)
        losses = []
        for i in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (i + 1) / 5)
            x, y = batches[i % len(batches)]
            loss = loss_fn(model, x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(to_float(loss.detach()))
        tail = losses[-8:]
        score = sum(tail) / len(tail) if all(math.isfinite(v) for v in tail) else float("inf")
        rep.log(T("m_lr_probe", lr, score))
        results.append((score, lr))
    best = min(results)[1] if any(math.isfinite(s) for s, _ in results) else base_lr
    return best * 0.8


def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_checkpoint(ckpt_dir, weights, opt_state, state, meta):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_atomic({"model": weights, "opt": opt_state, "it": state["it"], "elapsed": state["elapsed"]},
                ckpt_dir / "state.pt")
    meta = dict(meta, it=state["it"], elapsed=state["elapsed"], saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_utf8(ckpt_dir / "meta.json", json.dumps(meta, indent=2))


def load_checkpoint(ckpt_dir, mode, base=None):
    meta = read_json(ckpt_dir / "meta.json")
    if not meta or meta.get("mode") != mode or not (ckpt_dir / "state.pt").exists():
        return None, None
    if base and meta.get("base_model") != base:
        return None, None
    return meta, torch.load(ckpt_dir / "state.pt", map_location="cpu", weights_only=True)


def load_training_texts(data_dir, cfg, rep):
    names = ("train.txt", "val.txt")
    if cfg.get("chat"):
        if (data_dir / "chat_train.txt").exists():
            names = ("chat_train.txt", "chat_val.txt")
        else:
            rep.log(T("m_chat_none"))
    val_path = data_dir / names[1]
    val = val_path.read_text(encoding="utf-8") if val_path.exists() else ""
    return (data_dir / names[0]).read_text(encoding="utf-8"), val


def save_run(proj, record):
    runs = proj / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / time.strftime("run-%Y%m%d-%H%M%S.json")
    write_utf8(path, json.dumps(record, ensure_ascii=False))
    return path


def list_runs(proj):
    out = []
    for path in sorted((proj / "runs").glob("run-*.json")):
        rec = read_json(path)
        if rec:
            rec["file"] = path.name
            out.append(rec)
    return out


def run_record(mode, result, cfg, hw, extra):
    val = result["best_val"]
    cpt = max(1e-9, extra["chars_per_token"])
    keep = ("t", "step", "train", "val", "gnorm", "lr")
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "chat": bool(cfg.get("chat")),
            "base_model": extra.get("base_model", ""), "params": extra["params"], "minutes": cfg["minutes"],
            "steps": result["steps"], "tokens": result["tokens"], "train_loss": result["last_train"],
            "val_loss": val, "ppl": math.exp(min(20.0, val)), "bpc": val / math.log(2) / cpt,
            "lr": extra["lr"], "batch": extra["batch"], "block": extra["block"], "dropout": extra["dropout"],
            "resources": cfg.get("resources", "balanced"), "precision": extra["precision"], "device": hw["device"],
            "chars_per_token": cpt, "curve": [{k: row[k] for k in keep} for row in result["history"]]}


def train_model(proj, cfg, rep, stop):
    if not HAS_TORCH:
        rep.log(T("m_no_torch"))
        return
    hw = detect_hw()
    rep.log(T("m_hw", hw["name"], hw["device"], hw["cores"]))
    threads, rcfg, rstate = apply_resources(cfg.get("resources", "balanced"), hw, rep)
    try:
        train_scratch(proj, cfg, rep, stop, hw, threads, rcfg)
    finally:
        restore_resources(rstate)


def train_scratch(proj, cfg, rep, stop, hw, threads, rcfg):
    dev = hw["device"]
    data_dir, model_dir, ckpt_dir = proj / "dataset", proj / "model", proj / "checkpoint"
    model_dir.mkdir(parents=True, exist_ok=True)
    train_text, val_text = load_training_texts(data_dir, cfg, rep)
    if len(train_text) > MAX_TRAIN_CHARS:
        train_text = train_text[:MAX_TRAIN_CHARS]
        rep.log(T("m_trunc", MAX_TRAIN_CHARS))
    val_text = val_text[: MAX_TRAIN_CHARS // 10]
    prev = read_json(model_dir / "config.json")
    minutes = cfg["minutes"]
    tok, mc, tc, weights, opt_state, start, kind = None, None, None, None, None, {}, "fresh"

    if cfg.get("recover"):
        try:
            meta, state = load_checkpoint(ckpt_dir, "scratch")
            if meta and (ckpt_dir / "tokenizer.json").exists():
                tok = Tokenizer.from_dict(read_json(ckpt_dir / "tokenizer.json"))
                mc, tc = meta["model"], meta["training"]
                weights, opt_state = state["model"], state["opt"]
                start = {"it": state["it"], "elapsed": state["elapsed"]}
                kind = "recover"
                rep.log(T("m_recovered", start["it"], fmt_time(start["elapsed"])))
        except Exception as e:
            rep.log(T("m_resume_fail", e))
            tok, mc, tc, weights, opt_state, start, kind = None, None, None, None, None, {}, "fresh"
    if kind == "fresh" and cfg.get("resume") and prev.get("mode", "scratch") == "scratch" \
            and (model_dir / "model.pt").exists():
        try:
            ck = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
            tok = Tokenizer.from_dict(read_json(model_dir / "tokenizer.json"))
            mc, weights, kind = ck["config"], ck["state_dict"], "resume"
            rep.log(T("m_resume"))
        except Exception as e:
            rep.log(T("m_resume_fail", e))
            tok, mc, weights, kind = None, None, None, "fresh"

    rep.progress(0.2, T("st_tok"))
    t0 = time.time()
    if tok is None:
        alphabet, merges = train_bpe(train_text[:BPE_SAMPLE_CHARS], pick_vocab(len(train_text), dev != "cpu"))
        tok = Tokenizer(alphabet, merges)
    n_chars = len(train_text)
    tr, va = tok.encode(train_text), tok.encode(val_text)
    del train_text
    if len(tr) + len(va) < 4000:
        rep.log(T("m_few"))
        return
    if len(va) < 1000:
        cut = min(max(1000, len(tr) // 20), len(tr) // 4)
        tr, va = tr[:-cut], tr[-cut:]
    chars_per_token = n_chars / max(1, len(tr))
    rep.log(T("m_tok", tok.vocab_size, len(tr), chars_per_token, int(time.time() - t0)))
    if stop.is_set():
        raise Stopped()

    rep.progress(0.25, T("st_bench"))
    if kind == "fresh":
        flops = bench_flops(dev) * rcfg["load"]
        rep.log(T("m_speed", flops / 1e9))
        mc, tc = autotune(len(tr), tok.vocab_size, hw, minutes, cfg["size"], flops)
    elif kind == "resume":
        tc = resume_plan(mc, hw, len(tr), minutes, prev.get("training", {}).get("lr", 6e-4))
    block, max_iters = mc["block_size"], tc["max_iters"]
    accum = rcfg["accum"] if tc["batch"] >= 2 else 1
    micro = max(1, tc["batch"] // accum)
    accum = max(1, tc["batch"] // micro)
    rep.log(T("m_plan", tc["name"], tc["n_params"] / 1e6, block, tc["batch"], tc["lr"], mc["dropout"], tc["epochs"], minutes))
    if tc["n_params"] > 3 * len(tr):
        rep.log(T("m_overfit"))

    train_data = torch.frombuffer(tr, dtype=torch.int16)
    val_data = torch.frombuffer(va, dtype=torch.int16)
    amp_dev = amp_device(hw, cfg.get("precision", "auto"))

    def amp():
        return amp_context(amp_dev)

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block - 1, (micro,)).tolist()
        x = torch.stack([data[i:i + block] for i in ix]).long()
        y = torch.stack([data[i + 1:i + 1 + block] for i in ix]).long()
        return x.to(dev), y.to(dev)

    if kind == "fresh" and cfg.get("lr_trial"):
        if minutes >= 5:
            def make_trial(lr):
                torch.manual_seed(1337)
                trial = GPT(mc).to(dev)

                def trial_loss(m, x, y):
                    with amp():
                        return m(x, y)[1]
                return trial, make_optimizer(trial, lr), trial_loss
            tc["lr"] = probe_lr(rep, stop, make_trial, [get_batch("train") for _ in range(10)], tc["lr"])
            rep.log(T("m_lr_pick", tc["lr"]))
        else:
            rep.log(T("m_lr_skip"))

    torch.manual_seed(1337)
    model = GPT(mc)
    if weights is not None:
        model.load_state_dict(weights)
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_optimizer(model, tc["lr"])
    if opt_state is not None:
        try:
            opt.load_state_dict(opt_state)
        except Exception as e:
            rep.log(T("m_resume_fail", e))
    fwd = model
    if cfg.get("compile"):
        try:
            fwd = torch.compile(model)
        except Exception as e:
            rep.log(T("m_compile_fail", e))

    def loss_fn(x, y):
        with amp():
            return fwd(x, y)[1]

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    autosave_s = int(cfg.get("autosave", 0)) * 60
    pause = cfg.get("pause_ev")
    if autosave_s or pause is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        write_utf8(ckpt_dir / "tokenizer.json", json.dumps(tok.to_dict(), ensure_ascii=False))

    def checkpoint(state):
        write_checkpoint(ckpt_dir, snapshot(), opt.state_dict(), state,
                         {"mode": "scratch", "model": mc, "training": tc})

    warm = 0.02 if kind != "fresh" else 0.04
    precision = "bf16" if amp_dev else "fp32"
    rep.settings(describe_settings("scratch", mc, tc, {
        "warm": warm, "batch": micro, "block": block, "accum": accum, "precision": precision,
        "total": n_params, "trainable": n_params, "threads": threads, "load": rcfg["load"]}))
    plan = {"lr": tc["lr"], "minutes": minutes, "max_iters": max_iters, "tokens_per_iter": micro * accum * block,
            "warm": warm, "accum": accum, "load": rcfg["load"], "n_tokens": len(tr), "autosave_s": autosave_s,
            "start": start}
    result = run_loop(rep, stop, model, opt, loss_fn, get_batch, snapshot, plan, pause, checkpoint)
    model.load_state_dict(result["best"])
    save_atomic({"config": mc, "state_dict": result["best"]}, model_dir / "model.pt")
    write_utf8(model_dir / "tokenizer.json", json.dumps(tok.to_dict(), ensure_ascii=False))
    info = {"mode": "scratch", "model": mc, "training": {k: v for k, v in tc.items() if k != "n_params"},
            "parameters": n_params, "steps": result["steps"] + (prev.get("steps", 0) if kind == "resume" else 0),
            "val_loss": result["best_val"], "device": dev, "chat": bool(cfg.get("chat"))}
    write_utf8(model_dir / "config.json", json.dumps(info, indent=2))
    record = run_record("scratch", result, cfg, hw, {
        "chars_per_token": chars_per_token, "params": n_params, "lr": tc["lr"], "batch": tc["batch"],
        "block": block, "dropout": mc["dropout"], "precision": precision})
    rep.log(T("m_run_saved", save_run(proj, record).name))
    try:
        write_runner(model_dir / "run_model.py")
    except (OSError, TypeError, KeyError) as e:
        rep.log(T("m_runner_fail", e))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    rep.log(T("m_saved", model_dir))
    rep.log(T("m_sample", generate_text(model, tok, "", 200, 0.8, 40, dev)))
    rep.log(T("m_final", model_dir / "run_model.py"))


BASE_MODELS = ["ai-forever/rugpt3small_based_on_gpt2", "Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M",
               "Qwen/Qwen2.5-1.5B"]
LLAMA_LIKE = {"llama", "qwen2", "qwen3", "mistral", "gemma", "gemma2", "phi3"}
FT_RANK, FT_ALPHA = 16, 32


def pick_base_model(hw, ru_share):
    if hw["device"] == "cuda" and hw["vram"] >= 10:
        return BASE_MODELS[3]
    if hw["device"] != "cpu":
        return BASE_MODELS[1]
    return BASE_MODELS[0] if ru_share >= 0.5 else BASE_MODELS[2]


def lora_targets(model_type):
    if model_type == "gpt2":
        return ["c_attn", "c_proj", "c_fc"], True
    if model_type in LLAMA_LIKE:
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], False
    return "all-linear", False


def hf_encode(tokenizer, text, limit_chars):
    text = text[:limit_chars]
    ids = array("i")
    start, n, step = 0, len(text), 20000
    while start < n:
        end = min(n, start + step)
        if end < n:
            cut = text.rfind("\n", start, end)
            if cut > start:
                end = cut + 1
        ids.extend(tokenizer(text[start:end], add_special_tokens=False)["input_ids"])
        start = end
    return ids


def hf_generate(model, tokenizer, prompt, max_new=200, temperature=0.8, top_k=40, device="cpu", only_new=False):
    model.eval()
    enc = tokenizer(prompt or "\n", return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=max(temperature, 1e-5),
                             top_k=top_k, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    ids = out[0][enc["input_ids"].shape[1]:] if only_new else out[0]
    return tokenizer.decode(ids, skip_special_tokens=True)


def finetune_model(proj, cfg, rep, stop):
    if not HAS_TORCH:
        rep.log(T("m_no_torch"))
        return
    try:
        import transformers  # noqa: F401
        import peft  # noqa: F401
    except ImportError:
        rep.log(T("m_no_hf"))
        return
    hw = detect_hw()
    rep.log(T("m_hw", hw["name"], hw["device"], hw["cores"]))
    threads, rcfg, rstate = apply_resources(cfg.get("resources", "balanced"), hw, rep)
    try:
        finetune_run(proj, cfg, rep, stop, hw, threads, rcfg)
    finally:
        restore_resources(rstate)


def finetune_run(proj, cfg, rep, stop, hw, threads, rcfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    dev = hw["device"]
    data_dir, model_dir, ckpt_dir = proj / "dataset", proj / "model", proj / "checkpoint"
    model_dir.mkdir(parents=True, exist_ok=True)
    limit = 20_000_000 if dev != "cpu" else 3_000_000
    train_text, val_text = load_training_texts(data_dir, cfg, rep)
    prev = read_json(model_dir / "config.json")
    ck_meta = read_json(ckpt_dir / "meta.json") if cfg.get("recover") else {}
    recover = bool(ck_meta) and ck_meta.get("mode") == "finetune" and (ckpt_dir / "state.pt").exists()
    resume = (not recover) and bool(cfg.get("resume")) and prev.get("mode") == "finetune" \
        and (model_dir / "adapter").exists()
    base = cfg.get("base_model") or "auto"
    if recover and ck_meta.get("base_model"):
        base = ck_meta["base_model"]
    elif resume and prev.get("base_model"):
        base = prev["base_model"]
    if base == "auto":
        base = pick_base_model(hw, cyrillic_share(train_text[:200000]))
    rep.log(T("m_base", base))
    rep.progress(0.2, T("st_tok"))
    amp_dev = amp_device(hw, cfg.get("precision", "auto"))
    bf16_weights = dev == "cuda" and amp_dev == "cuda"
    try:
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16 if bf16_weights else torch.float32)
    except Exception as e:
        rep.log(T("m_base_fail", base, e))
        return
    if stop.is_set():
        raise Stopped()
    n_chars = len(train_text)
    tr, va = hf_encode(tokenizer, train_text, limit), hf_encode(tokenizer, val_text, limit // 10)
    del train_text
    rep.log(T("m_ft_tokens", len(tr) + len(va)))
    if len(tr) + len(va) < 4000:
        rep.log(T("m_few"))
        return
    if len(va) < 1000:
        cut = min(max(1000, len(tr) // 20), len(tr) // 4)
        tr, va = tr[:-cut], tr[-cut:]
    chars_per_token = min(n_chars, limit) / max(1, len(tr))
    max_pos = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", 512)
    block = min(256 if dev != "cpu" else 128, max_pos)
    while block > 32 and len(tr) < block * 20:
        block //= 2
    batch = 8 if dev == "cpu" or (dev == "cuda" and hw["vram"] < 8) else 16
    accum = rcfg["accum"]
    micro = max(1, batch // accum)
    accum = max(1, batch // micro)
    if resume or recover:
        model = PeftModel.from_pretrained(model, str(model_dir / "adapter"), is_trainable=True) if resume \
            else get_peft_model(model, LoraConfig(r=FT_RANK, lora_alpha=FT_ALPHA, lora_dropout=0.05,
                                                  target_modules=lora_targets(model.config.model_type)[0],
                                                  fan_in_fan_out=lora_targets(model.config.model_type)[1],
                                                  task_type="CAUSAL_LM"))
    else:
        targets, fan_in_out = lora_targets(model.config.model_type)
        model = get_peft_model(model, LoraConfig(r=FT_RANK, lora_alpha=FT_ALPHA, lora_dropout=0.05,
                                                 target_modules=targets, fan_in_fan_out=fan_in_out,
                                                 task_type="CAUSAL_LM"))
    model.to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    lr = 1e-4 if resume else 2e-4
    minutes = cfg["minutes"]
    max_iters = max(50, int(3 * len(tr) / (batch * block)))
    rep.log(T("m_ft_plan", FT_RANK, block, batch, lr, n_train / 1e6, minutes))
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    start = {}
    if recover:
        try:
            meta, state = load_checkpoint(ckpt_dir, "finetune", base)
            model.load_state_dict(state["model"], strict=False)
            opt.load_state_dict(state["opt"])
            start = {"it": state["it"], "elapsed": state["elapsed"]}
            lr = meta.get("training", {}).get("lr", lr)
            rep.log(T("m_recovered", start["it"], fmt_time(start["elapsed"])))
        except Exception as e:
            rep.log(T("m_resume_fail", e))
    train_data = torch.frombuffer(tr, dtype=torch.int32 if tr.itemsize == 4 else torch.int64)
    val_data = torch.frombuffer(va, dtype=torch.int32 if va.itemsize == 4 else torch.int64)

    def amp():
        return amp_context(amp_dev)

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block - 1, (micro,)).tolist()
        x = torch.stack([data[i:i + block] for i in ix]).long().to(dev)
        return x, x

    def loss_fn(x, y):
        with amp():
            return model(input_ids=x, labels=x).loss

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    autosave_s = int(cfg.get("autosave", 0)) * 60
    pause = cfg.get("pause_ev")

    def checkpoint(state):
        write_checkpoint(ckpt_dir, snapshot(), opt.state_dict(), state,
                         {"mode": "finetune", "base_model": base, "training": {"lr": lr}})

    precision = "bf16" if amp_dev else "fp32"
    tc = {"lr": lr}
    rep.settings(describe_settings("finetune", {"dropout": 0.05}, tc, {
        "warm": 0.04, "batch": micro, "block": block, "accum": accum, "precision": precision,
        "total": n_total, "trainable": n_train, "threads": threads, "load": rcfg["load"]}))
    plan = {"lr": lr, "minutes": minutes, "max_iters": max_iters, "tokens_per_iter": micro * accum * block,
            "warm": 0.04, "accum": accum, "load": rcfg["load"], "n_tokens": len(tr), "autosave_s": autosave_s,
            "start": start}
    result = run_loop(rep, stop, model, opt, loss_fn, get_batch, snapshot, plan, pause, checkpoint)
    model.load_state_dict(result["best"], strict=False)
    model.save_pretrained(str(model_dir / "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(str(model_dir / "merged"), safe_serialization=True)
    tokenizer.save_pretrained(str(model_dir / "merged"))
    rep.log(T("m_merged", model_dir / "merged"))
    info = {"mode": "finetune", "base_model": base, "trainable_parameters": n_train,
            "steps": result["steps"] + (prev.get("steps", 0) if resume else 0), "val_loss": result["best_val"],
            "device": dev, "lora": {"r": FT_RANK, "alpha": FT_ALPHA}, "chat": bool(cfg.get("chat"))}
    write_utf8(model_dir / "config.json", json.dumps(info, indent=2))
    record = run_record("finetune", result, cfg, hw, {
        "chars_per_token": chars_per_token, "params": n_total, "lr": lr, "batch": batch, "block": block,
        "dropout": 0.05, "precision": precision, "base_model": base})
    rep.log(T("m_run_saved", save_run(proj, record).name))
    try:
        write_runner(model_dir / "run_model.py", "finetune")
    except OSError as e:
        rep.log(T("m_runner_fail", e))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    rep.log(T("m_saved", model_dir))
    rep.log(T("m_sample", hf_generate(merged, tokenizer, "", 200, 0.8, 40, dev)))
    rep.log(T("m_final", model_dir / "run_model.py"))


def quantize_int8(model):
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def load_generator(model_dir, int8=False):
    info = read_json(model_dir / "config.json")
    if not info:
        raise FileNotFoundError(str(model_dir))
    if not HAS_TORCH:
        raise RuntimeError(T("m_no_torch"))
    if info.get("mode") == "finetune":
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise RuntimeError(T("m_no_hf"))
        dev = detect_hw()["device"]
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "merged"))
        model = AutoModelForCausalLM.from_pretrained(str(model_dir / "merged")).to(dev)
        if int8 and dev == "cpu":
            try:
                model = quantize_int8(model)
            except Exception:
                pass
        return lambda prompt, n, temp, only_new=False: hf_generate(model, tokenizer, prompt, n, temp, 40, dev, only_new)
    model, tok, dev = load_model(model_dir)
    if int8 and dev == "cpu":
        try:
            model = quantize_int8(model)
        except Exception:
            pass
    return lambda prompt, n, temp, only_new=False: generate_text(model, tok, prompt, n, temp, 40, dev, only_new)


def estimate_plan(proj, cfg):
    hw = detect_hw()
    minutes = cfg["minutes"]
    meta = read_json(proj / "dataset" / "meta.json")
    chars = int(meta.get("characters", 0))
    if cfg.get("mode") == "finetune":
        base = cfg.get("base_model") or "auto"
        if base == "auto":
            base = pick_base_model(hw, 0.5)
        return T("m_est_ft", base, minutes)
    if not HAS_TORCH:
        return T("m_no_torch")
    rep = Reporter(queue.Queue())
    threads, rcfg, rstate = apply_resources(cfg.get("resources", "balanced"), hw, rep)
    try:
        flops = bench_flops(hw["device"]) * rcfg["load"]
    finally:
        restore_resources(rstate)
    n_tokens = max(1000, int(chars / 3.5))
    mc, tc = autotune(n_tokens, pick_vocab(chars, hw["device"] != "cpu"), hw, minutes, cfg.get("size", "auto"), flops)
    tokens_m = tc["epochs"] * n_tokens / 1e6
    return T("m_est", hw["name"], hw["device"], tc["name"], tc["n_params"] / 1e6, tokens_m, minutes,
             T("m_est_epochs", tc["epochs"]) if chars else "")


EXPORT_SCRATCH = """DataForge model / Модель DataForge

1. pip install torch
2. python run_model.py
   python run_model.py --prompt "Начало текста" --tokens 300 --temperature 0.8

Files: model.pt (weights), tokenizer.json, config.json, run_model.py
"""

EXPORT_FINETUNE = """DataForge fine-tuned model / Дообученная модель DataForge

1. pip install torch transformers
2. python run_model.py
   python run_model.py --prompt "Начало текста" --tokens 300 --temperature 0.8

merged/ is a regular Hugging Face model (weights with the LoRA adapter already merged).
adapter/ is the LoRA adapter alone.

GGUF for llama.cpp, LM Studio, Ollama: take convert_hf_to_gguf.py from the llama.cpp repository and run
    python convert_hf_to_gguf.py merged --outfile model.gguf
"""


def export_bundle(proj, rep):
    model_dir = proj / "model"
    info = read_json(model_dir / "config.json")
    if not info:
        rep.log(T("no_model"))
        return None
    target = proj / (safe_name(proj.name) + "_model.zip")
    note = EXPORT_FINETUNE if info.get("mode") == "finetune" else EXPORT_SCRATCH
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(model_dir.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(model_dir).as_posix())
        z.writestr("HOW_TO_RUN.txt", note)
    rep.log(T("m_export_done", target))
    return target


def run_pipeline(cfg, rep, stop):
    proj = Path(cfg["root"]).expanduser() / safe_name(cfg["name"])
    proj.mkdir(parents=True, exist_ok=True)
    rep.open_log(proj / "logs" / time.strftime("run-%Y%m%d-%H%M%S.log"))
    rep.progress(0.0, T("st_collect"))
    sources = cfg.get("sources", [])
    data_dir = proj / "dataset"
    pairs = []
    if sources:
        groups = []
        for i, source in enumerate(sources):
            groups.append(collect_source(source, rep, stop, lambda f, i=i: rep.progress(0.15 * (i + f) / len(sources))))
        n_docs = sum(len(g) for g in groups)
        if not n_docs:
            rep.log(T("m_no_docs"))
            return
        rep.log(T("m_collected", n_docs, sum(len(t) for g in groups for _, t in g)))
        if cfg.get("chat"):
            for source in sources:
                if source["kind"] == "folder":
                    pairs += chat_pairs_from_folder(Path(source["value"]).expanduser())
            for group in groups:
                for _, text in group:
                    pairs += extract_dialogs(text)
        rep.progress(0.15, T("st_dataset"))
        weights = [s.get("weight", 100) for s in sources] if cfg.get("mix") else None
        if build_dataset(groups, data_dir, rep, cfg.get("clean"), weights, bool(cfg.get("append"))) is None:
            return
    else:
        rep.log(T("m_reuse"))
        if not (data_dir / "train.txt").exists():
            rep.log(T("m_no_docs"))
            return
    rep.progress(0.2, T("st_dataset"))
    synth_pairs, synth_docs = synthesize(proj, cfg, rep, stop)
    if synth_docs:
        build_dataset([synth_docs], data_dir, rep, cfg.get("clean"), None, True)
    if cfg.get("chat"):
        old = []
        if (cfg.get("append") or not sources) and (data_dir / "chat.jsonl").exists():
            old = [(r["user"], r["assistant"]) for r in read_jsonl(data_dir / "chat.jsonl")]
        total = write_chat_pairs(data_dir, old + pairs + synth_pairs)
        rep.log(T("m_chat_pairs", total))
        build_chat_dataset(data_dir, rep)
    if cfg["train"]:
        if cfg.get("mode") == "finetune":
            finetune_model(proj, cfg, rep, stop)
        else:
            train_model(proj, cfg, rep, stop)


BG, PANEL, FIELD, BORDER = "#1c1e22", "#24272c", "#2b2f35", "#383c44"
FG, MUTED = "#d5d8de", "#8d939e"
ACCENT, ACCENT_HOVER, HOVER, SEL = "#4f7399", "#5d83aa", "#343942", "#3a4c61"
CHART_TRAIN, CHART_VAL = "#6f95bd", "#c2a36b"
CHART_PAD = (52, 14, 14, 26)
SETTINGS_PATH = Path.home() / ".dataforge.json"
LANG_FILTERS = ["any", "ru", "en", "de", "fr", "es", "uk"]
RES_KEYS = ["eco", "balanced", "max"]
PREC_KEYS = ["auto", "fp32", "bf16"]
SYNTH_KEYS = ["none", "qa", "paraphrase"]
SYNTH_LABELS = {"none": "synth_none", "qa": "synth_qa", "paraphrase": "synth_para"}
CHART_COLORS = ["#6f95bd", "#c2a36b", "#8aab8a", "#b58aa5", "#8ea6b4", "#b5876b"]


class ApiServer:
    def __init__(self, gen, name="dataforge", port=8000, host="127.0.0.1"):
        self.gen, self.name, self.port, self.host = gen, name, port, host
        self.lock = threading.Lock()
        self.httpd = None

    def chat_reply(self, messages, max_tokens, temperature):
        prompt = prompt_from_messages(messages)
        with self.lock:
            text = self.gen(prompt, max_tokens, temperature, True)
        return cut_reply(text), prompt

    def completion(self, prompt, max_tokens, temperature):
        with self.lock:
            return self.gen(prompt, max_tokens, temperature, True)

    def start(self):
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return None

            def send_json(self, code, obj):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.split("?")[0].rstrip("/") in ("/v1/models", "/models"):
                    self.send_json(200, {"object": "list", "data": [
                        {"id": server.name, "object": "model", "created": 0, "owned_by": "dataforge"}]})
                else:
                    self.send_json(404, {"error": {"message": "not found"}})

            def stream(self, text):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                cid, created = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())

                def chunk(delta, finish=None):
                    data = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": server.name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                    self.wfile.write(("data: %s\n\n" % json.dumps(data, ensure_ascii=False)).encode("utf-8"))
                    self.wfile.flush()

                chunk({"role": "assistant"})
                for part in re.findall(r"\S+\s*", text):
                    chunk({"content": part})
                chunk({}, "stop")
                self.wfile.write(b"data: [DONE]\n\n")

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                    max_tokens = max(1, min(2000, int(body.get("max_tokens") or 200)))
                    temperature = float(body.get("temperature", 0.8))
                except (ValueError, TypeError):
                    self.send_json(400, {"error": {"message": "bad request"}})
                    return
                path = self.path.split("?")[0].rstrip("/")
                try:
                    if path.endswith("/chat/completions"):
                        text, prompt = server.chat_reply(body.get("messages", []), max_tokens, temperature)
                        if body.get("stream"):
                            self.stream(text)
                            return
                        usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split())}
                        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
                        self.send_json(200, {
                            "id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion",
                            "created": int(time.time()), "model": server.name, "usage": usage,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                         "finish_reason": "stop"}]})
                    elif path.endswith("/completions"):
                        prompt = body.get("prompt", "")
                        prompt = "".join(prompt) if isinstance(prompt, list) else str(prompt)
                        text = server.completion(prompt, max_tokens, temperature)
                        self.send_json(200, {
                            "id": "cmpl-" + uuid.uuid4().hex[:12], "object": "text_completion",
                            "created": int(time.time()), "model": server.name,
                            "choices": [{"index": 0, "text": text, "finish_reason": "length"}]})
                    else:
                        self.send_json(404, {"error": {"message": "not found"}})
                except Exception as e:
                    self.send_json(500, {"error": {"message": str(e)}})

        self.httpd = http.server.ThreadingHTTPServer((self.host, self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    @property
    def url(self):
        return "http://%s:%d/v1" % (self.host, self.port)


def read_cpu_times():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/stat", encoding="utf-8") as f:
                vals = [int(x) for x in f.readline().split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return sum(vals) - idle, sum(vals)
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform == "win32":
        try:
            import ctypes

            class FileTime(ctypes.Structure):
                _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]

            idle, kernel, user = FileTime(), FileTime(), FileTime()
            ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))

            def value(ft):
                return (ft.hi << 32) | ft.lo

            total = value(kernel) + value(user)
            return total - value(idle), total
        except (OSError, AttributeError):
            return None
    return None


def process_rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        pass
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm", encoding="utf-8") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
        if sys.platform == "win32":
            import ctypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                    (name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
            ctypes.windll.psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            return counters.WorkingSetSize / 2 ** 20
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    except (OSError, ValueError, AttributeError, ImportError):
        return None


class ResourceMonitor:
    def __init__(self):
        self.last = read_cpu_times()

    def sample(self):
        cpu, now = None, read_cpu_times()
        if now and self.last and now[1] > self.last[1]:
            cpu = int(100 * (now[0] - self.last[0]) / (now[1] - self.last[1]))
        self.last = now
        gpu = None
        if HAS_TORCH and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                gpu = ((total - free) // 2 ** 20, total // 2 ** 20)
            except Exception:
                gpu = None
        return {"cpu": cpu, "ram": process_rss_mb(), "gpu": gpu}


def format_resources(sample):
    cpu = "?" if sample["cpu"] is None else sample["cpu"]
    ram = "?" if sample["ram"] is None else int(sample["ram"])
    return T("res_line", cpu, ram, T("res_gpu", *sample["gpu"]) if sample["gpu"] else "")


PRESETS_PATH = Path.home() / ".dataforge_presets.json"


def load_settings():
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def chart_polylines(series, w, h, pad=CHART_PAD):
    left, right, top, bottom = pad
    points = [p for s in series for p in s]
    if not points:
        return [], 0.0, 1.0, 1.0
    tmax = max(t for t, _ in points) or 1.0
    lo, hi = min(v for _, v in points), max(v for _, v in points)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    pw, ph = max(1, w - left - right), max(1, h - top - bottom)
    lines = []
    for s in series:
        coords = []
        for t, v in s:
            coords += [left + pw * t / tmax, top + ph * (1 - (v - lo) / (hi - lo))]
        lines.append(coords)
    return lines, lo, hi, tmax


def sample_dataset(path, count, needle=""):
    rng = random.Random()
    needle = needle.casefold()
    picked, seen = [], 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if needle and needle not in row.get("text", "").casefold():
                    continue
                seen += 1
                if len(picked) < count:
                    picked.append(row)
                else:
                    j = rng.randrange(seen)
                    if j < count:
                        picked[j] = row
    except OSError:
        return []
    return picked


def source_label(src):
    if src["kind"] != "urls":
        return src["value"]
    lines = [ln for ln in src["value"].splitlines() if ln.strip()]
    if not lines:
        return ""
    return lines[0] + (" (+%d)" % (len(lines) - 1) if len(lines) > 1 else "")


class LossChart(tk.Canvas):
    def __init__(self, parent, series=(("chart_train", CHART_TRAIN), ("chart_val", CHART_VAL)), height=150):
        super().__init__(parent, bg=FIELD, height=height, highlightthickness=1, highlightbackground=BORDER)
        self.series = list(series)
        self.data = [[] for _ in self.series]
        self.literal = False
        self.bind("<Configure>", lambda e: self.redraw())

    def clear(self):
        self.data = [[] for _ in self.series]
        self.redraw()

    def add(self, t, *values):
        for points, value in zip(self.data, values):
            points.append((t, value))
        self.redraw()

    def set_data(self, labels, data):
        self.series = [(label, CHART_COLORS[i % len(CHART_COLORS)]) for i, label in enumerate(labels)]
        self.data = [list(d) for d in data]
        self.literal = True
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 120 or h < 80 or not any(self.data):
            return
        lines, lo, hi, tmax = chart_polylines(self.data, w, h)
        left, right, top, bottom = CHART_PAD
        fmt = "%.2e" if hi < 0.1 else "%.2f"
        self.create_line(left, top, left, h - bottom, fill=BORDER)
        self.create_line(left, h - bottom, w - right, h - bottom, fill=BORDER)
        self.create_text(left - 6, top, text=fmt % hi, fill=MUTED, anchor="e")
        self.create_text(left - 6, h - bottom, text=fmt % lo, fill=MUTED, anchor="e")
        self.create_text(w - right, h - bottom + 12, text=fmt_time(tmax), fill=MUTED, anchor="e")
        x = left + 12
        for coords, (label, color) in zip(lines, self.series):
            if len(coords) >= 4:
                self.create_line(*coords, fill=color, width=2)
            elif coords:
                self.create_oval(coords[0] - 2, coords[1] - 2, coords[0] + 2, coords[1] + 2, fill=color, outline=color)
            self.create_line(x, 8, x + 18, 8, fill=color, width=2)
            item = self.create_text(x + 24, 8, text=label if self.literal else T(label), fill=MUTED, anchor="w")
            x = self.bbox(item)[2] + 18


class SourceDialog(tk.Toplevel):
    KINDS = ["folder", "wikipedia", "wikisource", "gutenberg", "rss", "site", "urls"]
    LABELS = {"folder": "dlg_path", "wikipedia": "dlg_topic", "wikisource": "dlg_topic", "gutenberg": "dlg_topic",
              "rss": "dlg_url", "site": "dlg_url", "urls": "dlg_urls"}
    WITH_LANG = ("wikipedia", "wikisource", "gutenberg")
    WITH_COUNT = ("wikipedia", "wikisource", "gutenberg", "rss", "site")

    def __init__(self, parent, app, source=None):
        super().__init__(parent)
        self.result = None
        self.configure(bg=BG)
        self.title(T("dlg_title"))
        self.resizable(False, False)
        src = source or {"kind": "folder", "value": "", "lang": "ru", "count": 40, "weight": 100}
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text=T("dlg_kind")).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=4)
        self.kind_cb = ttk.Combobox(body, state="readonly", width=30, values=[T("kind_" + k) for k in self.KINDS])
        self.kind_cb.current(self.KINDS.index(src["kind"]))
        self.kind_cb.grid(row=0, column=1, columnspan=2, sticky="ew", pady=4)
        self.kind_cb.bind("<<ComboboxSelected>>", self.refresh)
        self.value_lbl = ttk.Label(body)
        self.value_var = tk.StringVar(value=src["value"] if src["kind"] != "urls" else "")
        self.value_entry = ttk.Entry(body, textvariable=self.value_var, width=48)
        self.browse_btn = ttk.Button(body, text=T("browse"), command=self.browse)
        self.urls_text = app.make_text(body, 6)
        if src["kind"] == "urls":
            self.urls_text.insert("1.0", src["value"])
        self.lang_lbl = ttk.Label(body, text=T("dlg_lang"))
        self.lang_var = tk.StringVar(value=src.get("lang", "ru"))
        self.lang_cb = ttk.Combobox(body, textvariable=self.lang_var, values=WIKI_LANGS, state="readonly", width=6)
        self.count_lbl = ttk.Label(body, text=T("dlg_count"))
        self.count_var = tk.IntVar(value=int(src.get("count", 40)))
        self.count_sp = ttk.Spinbox(body, from_=1, to=1000, textvariable=self.count_var, width=7)
        self.weight_lbl = ttk.Label(body, text=T("dlg_weight"))
        self.weight_var = tk.IntVar(value=int(src.get("weight", 100)))
        self.weight_sp = ttk.Spinbox(body, from_=1, to=100, textvariable=self.weight_var, width=7)
        buttons = ttk.Frame(body)
        buttons.grid(row=5, column=0, columnspan=3, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text=T("dlg_cancel"), command=self.destroy).pack(side="right")
        ttk.Button(buttons, text=T("dlg_ok"), style="Accent.TButton", command=self.accept).pack(side="right", padx=(0, 8))
        self.refresh()
        self.transient(parent)
        try:
            self.wait_visibility()
            self.grab_set()
        except tk.TclError:
            pass

    def kind(self):
        return self.KINDS[max(0, self.kind_cb.current())]

    def refresh(self, _event=None):
        kind = self.kind()
        for w in (self.value_lbl, self.value_entry, self.browse_btn, self.urls_text, self.lang_lbl, self.lang_cb,
                  self.count_lbl, self.count_sp):
            w.grid_remove()
        self.value_lbl.configure(text=T(self.LABELS[kind]))
        self.value_lbl.grid(row=1, column=0, sticky="nw", padx=(0, 10), pady=4)
        if kind == "urls":
            self.urls_text.grid(row=1, column=1, columnspan=2, sticky="ew", pady=4)
        else:
            self.value_entry.grid(row=1, column=1, sticky="ew", pady=4)
            if kind == "folder":
                self.browse_btn.grid(row=1, column=2, padx=(8, 0))
        if kind in self.WITH_LANG:
            self.lang_lbl.grid(row=2, column=0, sticky="w", padx=(0, 10), pady=4)
            self.lang_cb.grid(row=2, column=1, sticky="w", pady=4)
        if kind in self.WITH_COUNT:
            self.count_lbl.grid(row=3, column=0, sticky="w", padx=(0, 10), pady=4)
            self.count_sp.grid(row=3, column=1, sticky="w", pady=4)
        self.weight_lbl.grid(row=4, column=0, sticky="w", padx=(0, 10), pady=4)
        self.weight_sp.grid(row=4, column=1, sticky="w", pady=4)

    def browse(self):
        chosen = filedialog.askdirectory(parent=self, initialdir=self.value_var.get() or str(Path.home()))
        if chosen:
            self.value_var.set(chosen)

    def accept(self):
        kind = self.kind()
        value = self.urls_text.get("1.0", "end").strip() if kind == "urls" else self.value_var.get().strip()
        if not value:
            messagebox.showwarning(T("err_title"), T("err_value"), parent=self)
            return
        try:
            count, weight = int(self.count_var.get()), int(self.weight_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning(T("err_title"), T("err_num"), parent=self)
            return
        self.result = {"kind": kind, "value": value, "lang": self.lang_var.get(),
                       "count": max(1, count), "weight": min(100, max(1, weight))}
        self.destroy()


def setting(saved, key, default, cast):
    try:
        return cast(saved.get(key, default))
    except (TypeError, ValueError):
        return cast(default)


class App(tk.Tk):
    SIZE_KEYS = ["auto", "nano", "tiny", "small", "medium", "large"]

    def __init__(self):
        super().__init__()
        global LANG
        saved = load_settings()
        LANG = saved.get("lang", "ru") if saved.get("lang") in ("ru", "en") else "ru"
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.pause_ev = threading.Event()
        self.worker = None
        self.registry = []
        self.relabel = []
        self.generator = (None, None)
        self.server = None
        self.history = []
        self.view_rows = []
        self.runs = []
        self.hw = detect_hw()
        self.monitor = ResourceMonitor()
        self.presets = read_json(PRESETS_PATH)
        self.sources = [s for s in saved.get("sources", []) if isinstance(s, dict) and s.get("kind") and s.get("value")]

        def text(key, default):
            return tk.StringVar(value=str(saved.get(key, default)))

        def flag(key, default):
            return tk.BooleanVar(value=bool(saved.get(key, default)))

        self.vars = {
            "name": text("name", "my_model"),
            "root": text("root", str(Path.home() / "DataForge")),
            "mix": flag("mix", False),
            "clean_lang": text("clean_lang", "any"),
            "near_dup": flag("near_dup", False),
            "min_len": tk.IntVar(value=setting(saved, "min_len", MIN_PARAGRAPH, int)),
            "include": text("include", ""),
            "exclude": text("exclude", ""),
            "mode": text("mode", "scratch"),
            "base": text("base", "auto"),
            "resume": flag("resume", False),
            "recover": flag("recover", True),
            "lr_trial": flag("lr_trial", False),
            "compile": flag("compile", False),
            "chat": flag("chat", False),
            "append": flag("append", False),
            "minutes": tk.IntVar(value=setting(saved, "minutes", 20, int)),
            "size": text("size", "auto"),
            "resources": text("resources", "balanced"),
            "precision": text("precision", "auto"),
            "autosave": tk.IntVar(value=setting(saved, "autosave", 5, int)),
            "synth_kind": text("synth_kind", "none"),
            "synth_count": tk.IntVar(value=setting(saved, "synth_count", 30, int)),
            "synth_model": text("synth_model", ""),
            "notify": flag("notify", True),
            "int8": flag("int8", False),
            "chat_format": flag("chat_format", True),
            "port": tk.IntVar(value=setting(saved, "port", 8000, int)),
            "temp": tk.DoubleVar(value=setting(saved, "temp", 0.8, float)),
            "ntok": tk.IntVar(value=setting(saved, "ntok", 250, int)),
        }
        self.geometry("1100x900")
        self.minsize(940, 720)
        self.apply_style()
        self.build()
        self.apply_lang()
        self.on_mode()
        if not HAS_TORCH:
            self.append(self.log, T("m_no_torch") + "\n")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.poll)
        self.after(1000, self.tick_resources)

    def tr(self, widget, key, opt="text"):
        self.registry.append((widget, key, opt))
        return widget

    def apply_style(self):
        self.configure(bg=BG)
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground=FIELD, bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, troughcolor=PANEL, focuscolor=BG, insertcolor=FG)
        s.configure("TLabelframe", background=BG, bordercolor=BORDER)
        s.configure("TLabelframe.Label", background=BG, foreground=MUTED)
        s.configure("Muted.TLabel", foreground=MUTED)
        s.configure("TButton", background=FIELD, foreground=FG, padding=(14, 6), borderwidth=1)
        s.map("TButton", background=[("disabled", BG), ("active", HOVER)], foreground=[("disabled", MUTED)])
        s.configure("Accent.TButton", background=ACCENT, foreground="#f2f5f8")
        s.map("Accent.TButton", background=[("disabled", PANEL), ("active", ACCENT_HOVER)],
              foreground=[("disabled", MUTED)])
        s.configure("TEntry", padding=4, fieldbackground=FIELD, foreground=FG)
        s.map("TEntry", fieldbackground=[("disabled", BG)], foreground=[("disabled", MUTED)])
        s.configure("TCombobox", padding=4, fieldbackground=FIELD, background=FIELD, foreground=FG, arrowcolor=FG)
        s.map("TCombobox", fieldbackground=[("disabled", BG), ("readonly", FIELD)],
              foreground=[("disabled", MUTED), ("readonly", FG)],
              selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", FG)])
        s.configure("TSpinbox", padding=4, fieldbackground=FIELD, background=FIELD, foreground=FG, arrowcolor=FG)
        s.configure("TCheckbutton", background=BG, foreground=FG)
        s.map("TCheckbutton", background=[("active", BG)],
              indicatorcolor=[("selected", ACCENT), ("!selected", FIELD)])
        s.configure("TRadiobutton", background=BG, foreground=FG)
        s.map("TRadiobutton", background=[("active", BG)],
              indicatorcolor=[("selected", ACCENT), ("!selected", FIELD)])
        s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL, bordercolor=BORDER,
                    lightcolor=ACCENT, darkcolor=ACCENT)
        s.configure("Vertical.TScrollbar", background=FIELD, troughcolor=PANEL, bordercolor=BORDER, arrowcolor=FG)
        s.map("Vertical.TScrollbar", background=[("active", HOVER)])
        s.configure("TNotebook", background=BG, bordercolor=BORDER)
        s.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(16, 7), bordercolor=BORDER)
        s.map("TNotebook.Tab", background=[("selected", FIELD)], foreground=[("selected", FG)])
        s.configure("Treeview", background=FIELD, fieldbackground=FIELD, foreground=FG, bordercolor=BORDER,
                    rowheight=24, borderwidth=0)
        s.configure("Treeview.Heading", background=PANEL, foreground=MUTED, relief="flat", padding=(6, 4))
        s.map("Treeview", background=[("selected", SEL)], foreground=[("selected", FG)])
        s.map("Treeview.Heading", background=[("active", HOVER)])
        for opt, val in (("background", FIELD), ("foreground", FG), ("selectBackground", SEL), ("selectForeground", FG)):
            self.option_add("*TCombobox*Listbox." + opt, val)

    def make_text(self, parent, height):
        return tk.Text(parent, height=height, wrap="word", bg=FIELD, fg=FG, insertbackground=FG,
                       selectbackground=SEL, relief="flat", highlightthickness=1, highlightbackground=BORDER,
                       highlightcolor=ACCENT, padx=8, pady=6, font="TkFixedFont")

    def add_tab(self, key):
        frame = ttk.Frame(self.nb, padding=10)
        self.nb.add(frame, text=T(key))
        self.relabel.append(lambda f=frame, k=key: self.nb.tab(f, text=T(k)))
        return frame

    def build(self):
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        head = ttk.Frame(outer)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        title_font = tkfont.nametofont("TkDefaultFont").copy()
        title_font.configure(size=15, weight="bold")
        self.title_font = title_font
        ttk.Label(head, text="DataForge", font=title_font).pack(side="left")
        self.tr(ttk.Label(head), "preset").pack(side="left", padx=(24, 8))
        self.preset_cb = ttk.Combobox(head, state="readonly", width=16)
        self.preset_cb.pack(side="left")
        self.preset_cb.bind("<<ComboboxSelected>>", self.preset_load)
        self.tr(ttk.Button(head, command=self.preset_save), "preset_save").pack(side="left", padx=(8, 0))
        self.tr(ttk.Button(head, command=self.preset_delete), "preset_delete").pack(side="left", padx=(8, 0))
        self.lang_cb = ttk.Combobox(head, values=["Русский", "English"], state="readonly", width=10)
        self.lang_cb.pack(side="right")
        self.lang_cb.bind("<<ComboboxSelected>>", self.on_lang)
        self.tr(ttk.Label(head), "lang").pack(side="right", padx=(0, 8))

        self.nb = ttk.Notebook(outer)
        self.nb.grid(row=1, column=0, sticky="nsew")
        self.tab_data = self.add_tab("tab_data")
        self.tab_train = self.add_tab("tab_train")
        self.tab_run = self.add_tab("tab_run")
        self.tab_view = self.add_tab("tab_view")
        self.tab_runs = self.add_tab("tab_runs")
        self.tab_model = self.add_tab("tab_model")
        self.build_data(self.tab_data)
        self.build_train(self.tab_train)
        self.build_run(self.tab_run)
        self.build_view(self.tab_view)
        self.build_runs(self.tab_runs)
        self.build_model(self.tab_model)

        bar = ttk.Frame(outer)
        bar.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        bar.columnconfigure(4, weight=1)
        self.b_start = self.tr(ttk.Button(bar, style="Accent.TButton", command=lambda: self.start(True)), "btn_start")
        self.b_start.grid(row=0, column=0, padx=(0, 8))
        self.b_data = self.tr(ttk.Button(bar, command=lambda: self.start(False)), "btn_data")
        self.b_data.grid(row=0, column=1, padx=(0, 8))
        self.b_pause = ttk.Button(bar, command=self.toggle_pause, state="disabled")
        self.b_pause.grid(row=0, column=2, padx=(0, 8))
        self.relabel.append(self.label_pause)
        self.b_stop = self.tr(ttk.Button(bar, command=self.stop_ev.set, state="disabled"), "btn_stop")
        self.b_stop.grid(row=0, column=3)
        self.status = tk.StringVar()
        self.res_var = tk.StringVar()
        info = ttk.Frame(bar)
        info.grid(row=0, column=4, sticky="e")
        ttk.Label(info, textvariable=self.res_var, style="Muted.TLabel").pack(side="right", padx=(16, 0))
        ttk.Label(info, textvariable=self.status, style="Muted.TLabel").pack(side="right")
        self.tr(ttk.Checkbutton(bar, variable=self.vars["notify"]), "notify").grid(row=1, column=0, columnspan=3,
                                                                                    sticky="w", pady=(6, 0))
        self.pb = ttk.Progressbar(bar, maximum=100)
        self.pb.grid(row=2, column=0, columnspan=5, sticky="ew", pady=(6, 0))

    def build_data(self, tab):
        v = self.vars
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        pf = ttk.LabelFrame(tab, padding=10)
        self.tr(pf, "project")
        pf.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        pf.columnconfigure(1, weight=1)
        self.tr(ttk.Label(pf), "name").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(pf, textvariable=v["name"]).grid(row=0, column=1, columnspan=2, sticky="ew", pady=3)
        self.tr(ttk.Label(pf), "root").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(pf, textvariable=v["root"]).grid(row=1, column=1, sticky="ew", pady=3)
        self.tr(ttk.Button(pf, command=lambda: self.pick(v["root"])), "browse").grid(row=1, column=2, padx=(8, 0))

        sf = ttk.LabelFrame(tab, padding=10)
        self.tr(sf, "sources")
        sf.grid(row=1, column=0, sticky="nsew", pady=4)
        sf.columnconfigure(0, weight=1)
        sf.rowconfigure(0, weight=1)
        self.src_tree = ttk.Treeview(sf, columns=("kind", "source", "weight"), show="headings", height=5,
                                     selectmode="browse")
        self.src_tree.column("kind", width=190, stretch=False)
        self.src_tree.column("source", width=420, stretch=True)
        self.src_tree.column("weight", width=90, stretch=False)
        self.src_tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(sf, command=self.src_tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.src_tree.configure(yscrollcommand=sb.set)
        self.src_tree.bind("<Double-1>", self.edit_source)
        self.relabel.append(self.label_columns)
        row = ttk.Frame(sf)
        row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.tr(ttk.Button(row, command=self.add_source), "src_add").pack(side="left", padx=(0, 8))
        self.tr(ttk.Button(row, command=self.edit_source), "src_edit").pack(side="left", padx=(0, 8))
        self.tr(ttk.Button(row, command=self.remove_source), "src_remove").pack(side="left")
        self.tr(ttk.Checkbutton(row, variable=v["mix"]), "mix").pack(side="right")

        cf = ttk.LabelFrame(tab, padding=10)
        self.tr(cf, "cleaning")
        cf.grid(row=2, column=0, sticky="ew", pady=4)
        cf.columnconfigure(1, weight=1)
        self.tr(ttk.Label(cf), "cl_lang").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=3)
        line = ttk.Frame(cf)
        line.grid(row=0, column=1, sticky="w")
        self.clean_cb = ttk.Combobox(line, state="readonly", width=10)
        self.clean_cb.pack(side="left", padx=(0, 24))
        self.tr(ttk.Checkbutton(line, variable=v["near_dup"]), "cl_near").pack(side="left", padx=(0, 24))
        self.tr(ttk.Label(line), "cl_minlen").pack(side="left", padx=(0, 8))
        ttk.Spinbox(line, from_=1, to=2000, textvariable=v["min_len"], width=6).pack(side="left")
        self.tr(ttk.Label(cf), "cl_include").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(cf, textvariable=v["include"]).grid(row=1, column=1, sticky="ew", pady=3)
        self.tr(ttk.Label(cf), "cl_exclude").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(cf, textvariable=v["exclude"]).grid(row=2, column=1, sticky="ew", pady=3)
        hint = ttk.Label(cf, style="Muted.TLabel")
        self.tr(hint, "cl_hint")
        hint.grid(row=3, column=1, sticky="w")

    def build_train(self, tab):
        v = self.vars
        tab.columnconfigure(0, weight=1)
        tf = ttk.LabelFrame(tab, padding=10)
        self.tr(tf, "training")
        tf.grid(row=0, column=0, sticky="ew")
        tf.columnconfigure(1, weight=1)
        self.tr(ttk.Label(tf), "mode").grid(row=0, column=0, sticky="nw", padx=(0, 10), pady=3)
        modes = ttk.Frame(tf)
        modes.grid(row=0, column=1, sticky="w", pady=3)
        self.tr(ttk.Radiobutton(modes, variable=v["mode"], value="scratch", command=self.on_mode),
                "mode_scratch").pack(anchor="w")
        self.tr(ttk.Radiobutton(modes, variable=v["mode"], value="finetune", command=self.on_mode),
                "mode_finetune").pack(anchor="w")
        self.tr(ttk.Label(tf), "minutes").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Spinbox(tf, from_=1, to=1440, textvariable=v["minutes"], width=8).grid(row=1, column=1, sticky="w", pady=3)
        self.tr(ttk.Label(tf), "size").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=3)
        self.size_cb = ttk.Combobox(tf, state="readonly", width=16)
        self.size_cb.grid(row=2, column=1, sticky="w", pady=3)
        self.tr(ttk.Label(tf), "base_model").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=3)
        self.base_cb = ttk.Combobox(tf, textvariable=v["base"], values=["auto"] + BASE_MODELS, width=44)
        self.base_cb.grid(row=3, column=1, sticky="w", pady=3)
        checks = ttk.Frame(tf)
        checks.grid(row=4, column=1, sticky="w", pady=3)
        self.tr(ttk.Checkbutton(checks, variable=v["resume"]), "resume").pack(anchor="w")
        self.tr(ttk.Checkbutton(checks, variable=v["recover"]), "recover").pack(anchor="w")
        self.tr(ttk.Checkbutton(checks, variable=v["lr_trial"]), "lr_trial").pack(anchor="w")
        self.tr(ttk.Checkbutton(checks, variable=v["chat"]), "chat").pack(anchor="w")
        self.dev_lbl = ttk.Label(tf, style="Muted.TLabel")
        self.dev_lbl.grid(row=5, column=1, sticky="w", pady=(8, 0))

        rf = ttk.LabelFrame(tab, padding=10)
        self.tr(rf, "res_title")
        rf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        rf.columnconfigure(1, weight=1)
        self.tr(ttk.Label(rf), "res_level").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=3)
        self.res_cb = ttk.Combobox(rf, state="readonly", width=20)
        self.res_cb.grid(row=0, column=1, sticky="w", pady=3)
        self.tr(ttk.Label(rf), "precision").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        self.prec_cb = ttk.Combobox(rf, state="readonly", width=20)
        self.prec_cb.grid(row=1, column=1, sticky="w", pady=3)
        self.tr(ttk.Label(rf), "autosave").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Spinbox(rf, from_=0, to=120, textvariable=v["autosave"], width=8).grid(row=2, column=1, sticky="w", pady=3)
        self.tr(ttk.Checkbutton(rf, variable=v["compile"]), "compile").grid(row=3, column=1, sticky="w", pady=3)
        est = ttk.Frame(rf)
        est.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.tr(ttk.Button(est, command=self.estimate), "estimate").pack(side="left")
        self.est_var = tk.StringVar()
        ttk.Label(est, textvariable=self.est_var, style="Muted.TLabel", wraplength=760, justify="left").pack(
            side="left", padx=(12, 0))

    def build_run(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(4, weight=1)
        charts = ttk.Frame(tab)
        charts.grid(row=0, column=0, sticky="ew")
        for col in range(3):
            charts.columnconfigure(col, weight=1)
        self.chart_loss = LossChart(charts)
        self.chart_grad = LossChart(charts, series=(("chart_gnorm", CHART_VAL),))
        self.chart_lr = LossChart(charts, series=(("chart_lr_s", "#8aab8a"),))
        for col, (key, chart) in enumerate((("chart_loss", self.chart_loss), ("chart_grad", self.chart_grad),
                                            ("chart_lr", self.chart_lr))):
            self.tr(ttk.Label(charts, style="Muted.TLabel"), key).grid(row=0, column=col, sticky="w", padx=4)
            chart.grid(row=1, column=col, sticky="ew", padx=4)
        self.live = tk.StringVar()
        ttk.Label(tab, textvariable=self.live, style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        df_frame = ttk.LabelFrame(tab, padding=6)
        self.tr(df_frame, "details")
        df_frame.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        df_frame.columnconfigure(0, weight=1)
        self.details = self.make_text(df_frame, 6)
        self.details.grid(row=0, column=0, sticky="ew")
        self.details.configure(state="disabled")
        lf = ttk.LabelFrame(tab, padding=6)
        self.tr(lf, "log")
        lf.grid(row=4, column=0, sticky="nsew", pady=(6, 0))
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        self.log = self.make_text(lf, 8)
        self.log.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=sb.set, state="disabled")

    def build_view(self, tab):
        v = self.vars
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(3, weight=1)
        of = ttk.LabelFrame(tab, padding=10)
        self.tr(of, "ds_options")
        of.grid(row=0, column=0, sticky="ew")
        of.columnconfigure(1, weight=1)
        self.tr(ttk.Checkbutton(of, variable=v["append"]), "append").grid(row=0, column=0, columnspan=2, sticky="w")
        self.tr(ttk.Label(of), "synth").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        synth = ttk.Frame(of)
        synth.grid(row=1, column=1, sticky="w")
        self.synth_cb = ttk.Combobox(synth, state="readonly", width=22)
        self.synth_cb.pack(side="left", padx=(0, 12))
        self.tr(ttk.Label(synth), "synth_count").pack(side="left", padx=(0, 6))
        ttk.Spinbox(synth, from_=1, to=2000, textvariable=v["synth_count"], width=6).pack(side="left", padx=(0, 12))
        self.tr(ttk.Label(synth), "synth_model").pack(side="left", padx=(0, 6))
        ttk.Entry(synth, textvariable=v["synth_model"], width=30).pack(side="left")
        self.tr(ttk.Label(of), "versions").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=3)
        ver = ttk.Frame(of)
        ver.grid(row=2, column=1, sticky="w")
        self.ver_cb = ttk.Combobox(ver, state="readonly", width=34)
        self.ver_cb.pack(side="left", padx=(0, 8))
        self.tr(ttk.Button(ver, command=self.restore_version_ui), "restore").pack(side="left", padx=(0, 8))
        self.tr(ttk.Button(ver, command=self.export_dataset_ui), "export_ds").pack(side="left")

        top = ttk.Frame(tab)
        top.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        top.columnconfigure(1, weight=1)
        self.tr(ttk.Label(top), "view_filter").grid(row=0, column=0, padx=(0, 8))
        self.view_filter = tk.StringVar()
        ttk.Entry(top, textvariable=self.view_filter).grid(row=0, column=1, sticky="ew")
        self.tr(ttk.Button(top, command=self.load_view), "view_reload").grid(row=0, column=2, padx=(8, 0))
        self.view_stats = tk.StringVar()
        ttk.Label(tab, textvariable=self.view_stats, style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=6)
        mid = ttk.Frame(tab)
        mid.grid(row=3, column=0, sticky="nsew")
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(0, weight=1)
        self.view_tree = ttk.Treeview(mid, columns=("src", "text"), show="headings", height=6, selectmode="browse")
        self.view_tree.heading("src", text="source")
        self.view_tree.heading("text", text="text")
        self.view_tree.column("src", width=220, stretch=False)
        self.view_tree.column("text", width=640, stretch=True)
        self.view_tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(mid, command=self.view_tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.view_tree.configure(yscrollcommand=sb.set)
        self.view_tree.bind("<<TreeviewSelect>>", self.show_row)
        self.view_text = self.make_text(tab, 6)
        self.view_text.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.view_text.configure(state="disabled")

    def build_runs(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        top = ttk.Frame(tab)
        top.grid(row=0, column=0, sticky="ew")
        self.tr(ttk.Button(top, command=self.refresh_runs), "runs_refresh").pack(side="left", padx=(0, 8))
        self.tr(ttk.Button(top, command=self.compare_runs), "runs_compare").pack(side="left", padx=(0, 8))
        self.tr(ttk.Button(top, command=self.evaluate_current), "runs_eval").pack(side="left")
        cols = ("time", "mode", "params", "steps", "val", "ppl", "bpc", "min")
        self.runs_tree = ttk.Treeview(tab, columns=cols, show="headings", height=6, selectmode="extended")
        for col, width in zip(cols, (150, 90, 90, 80, 110, 100, 100, 60)):
            self.runs_tree.column(col, width=width, stretch=col == "time")
        self.runs_tree.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.relabel.append(self.label_run_columns)
        self.cmp_chart = LossChart(tab, series=(), height=190)
        self.cmp_chart.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.runs_text = self.make_text(tab, 6)
        self.runs_text.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.runs_text.configure(state="disabled")

    def label_run_columns(self):
        for col, key in (("time", "col_time"), ("mode", "col_mode"), ("params", "col_params"), ("steps", "col_steps"),
                         ("val", "col_val"), ("ppl", "col_ppl"), ("bpc", "col_bpc"), ("min", "col_min")):
            self.runs_tree.heading(col, text=T(key))

    def build_model(self, tab):
        v = self.vars
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        cf = ttk.LabelFrame(tab, padding=10)
        self.tr(cf, "chat_title")
        cf.grid(row=0, column=0, sticky="nsew")
        cf.columnconfigure(0, weight=1)
        cf.rowconfigure(0, weight=1)
        self.out = self.make_text(cf, 12)
        self.out.grid(row=0, column=0, columnspan=3, sticky="nsew")
        self.out.configure(state="disabled")
        self.prompt = tk.StringVar()
        entry = ttk.Entry(cf, textvariable=self.prompt)
        entry.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        entry.bind("<Return>", lambda e: self.generate())
        self.b_gen = self.tr(ttk.Button(cf, style="Accent.TButton", command=self.generate), "chat_send")
        self.b_gen.grid(row=1, column=1, padx=(8, 0), pady=(8, 0))
        self.tr(ttk.Button(cf, command=self.chat_clear), "chat_clear").grid(row=1, column=2, padx=(8, 0), pady=(8, 0))
        opts = ttk.Frame(cf)
        opts.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.tr(ttk.Label(opts), "temperature").pack(side="left", padx=(0, 8))
        ttk.Spinbox(opts, from_=0.1, to=2.0, increment=0.1, format="%.1f", textvariable=v["temp"],
                    width=6).pack(side="left", padx=(0, 20))
        self.tr(ttk.Label(opts), "tokens").pack(side="left", padx=(0, 8))
        ttk.Spinbox(opts, from_=20, to=2000, increment=10, textvariable=v["ntok"], width=7).pack(side="left", padx=(0, 20))
        self.tr(ttk.Checkbutton(opts, variable=v["chat_format"]), "chat_format").pack(side="left", padx=(0, 20))
        self.tr(ttk.Checkbutton(opts, variable=v["int8"]), "int8").pack(side="left")

        sf = ttk.LabelFrame(tab, padding=10)
        self.tr(sf, "server")
        sf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.tr(ttk.Label(sf), "port").pack(side="left", padx=(0, 8))
        ttk.Spinbox(sf, from_=1024, to=65535, textvariable=v["port"], width=7).pack(side="left", padx=(0, 12))
        self.srv_btn = ttk.Button(sf, command=self.toggle_server)
        self.srv_btn.pack(side="left", padx=(0, 12))
        self.srv_var = tk.StringVar()
        ttk.Label(sf, textvariable=self.srv_var, style="Muted.TLabel").pack(side="left")
        self.relabel.append(self.label_server)
        self.tr(ttk.Button(tab, command=self.export), "export").grid(row=2, column=0, sticky="w", pady=(8, 0))

    def label_columns(self):
        self.src_tree.heading("kind", text=T("col_kind"))
        self.src_tree.heading("source", text=T("col_source"))
        self.src_tree.heading("weight", text=T("col_weight"))

    def fill_combo(self, cb, labels, keys, fallback):
        keep = cb.current()
        if keep < 0:
            keep = keys.index(fallback) if fallback in keys else 0
        cb["values"] = labels
        cb.current(keep)

    def combo_key(self, cb, keys):
        return keys[max(0, cb.current())]

    def label_pause(self):
        self.b_pause.configure(text=T("btn_resume" if self.pause_ev.is_set() else "btn_pause"))

    def label_server(self):
        self.srv_btn.configure(text=T("srv_stop" if self.server is not None else "srv_start"))
        self.srv_var.set(T("srv_on", self.server.url) if self.server is not None else T("srv_off"))

    def apply_lang(self):
        v = self.vars
        self.title(T("title"))
        self.lang_cb.current(0 if LANG == "ru" else 1)
        for widget, key, opt in self.registry:
            widget.configure(**{opt: T(key)})
        for fn in self.relabel:
            fn()
        self.fill_combo(self.size_cb, [T("size_" + k) for k in self.SIZE_KEYS], self.SIZE_KEYS, v["size"].get())
        self.fill_combo(self.clean_cb, [T("cl_any")] + LANG_FILTERS[1:], LANG_FILTERS, v["clean_lang"].get())
        self.fill_combo(self.res_cb, [T("res_" + k) for k in RES_KEYS], RES_KEYS, v["resources"].get())
        self.fill_combo(self.prec_cb, [T("prec_" + k) for k in PREC_KEYS], PREC_KEYS, v["precision"].get())
        self.fill_combo(self.synth_cb, [T(SYNTH_LABELS[k]) for k in SYNTH_KEYS], SYNTH_KEYS, v["synth_kind"].get())
        self.refresh_presets()
        self.dev_lbl.configure(text="%s: %s (%s)" % (T("device"), self.hw["name"], self.hw["device"]))
        if not self.status.get() or self.status.get() in (I18N["st_ready"][0], I18N["st_ready"][1]):
            self.status.set(T("st_ready"))
        self.refresh_sources()
        for chart in (self.chart_loss, self.chart_grad, self.chart_lr):
            chart.redraw()

    def on_lang(self, _event=None):
        global LANG
        LANG = "ru" if self.lang_cb.current() == 0 else "en"
        self.apply_lang()

    def on_mode(self):
        scratch = self.vars["mode"].get() == "scratch"
        self.size_cb.configure(state="readonly" if scratch else "disabled")
        self.base_cb.configure(state="disabled" if scratch else "normal")

    def pick(self, var):
        chosen = filedialog.askdirectory(initialdir=var.get() or str(Path.home()))
        if chosen:
            var.set(chosen)

    def refresh_sources(self):
        self.src_tree.delete(*self.src_tree.get_children())
        for i, s in enumerate(self.sources):
            self.src_tree.insert("", "end", iid=str(i),
                                 values=(T("kind_" + s["kind"]), source_label(s), s.get("weight", 100)))

    def add_source(self):
        dlg = SourceDialog(self, self)
        self.wait_window(dlg)
        if dlg.result:
            self.sources.append(dlg.result)
            self.refresh_sources()

    def edit_source(self, _event=None):
        sel = self.src_tree.selection()
        if not sel:
            return
        i = int(sel[0])
        dlg = SourceDialog(self, self, self.sources[i])
        self.wait_window(dlg)
        if dlg.result:
            self.sources[i] = dlg.result
            self.refresh_sources()

    def remove_source(self):
        sel = self.src_tree.selection()
        if sel:
            del self.sources[int(sel[0])]
            self.refresh_sources()

    def project_dir(self):
        return Path(self.vars["root"].get().strip()).expanduser() / safe_name(self.vars["name"].get())

    def append(self, widget, text, replace=False):
        widget.configure(state="normal")
        if replace:
            widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.see("end")
        widget.configure(state="disabled")

    def training_cfg(self):
        v = self.vars
        return {"minutes": max(1, int(v["minutes"].get())), "mode": v["mode"].get(),
                "base_model": v["base"].get().strip() or "auto",
                "size": self.combo_key(self.size_cb, self.SIZE_KEYS),
                "resources": self.combo_key(self.res_cb, RES_KEYS),
                "precision": self.combo_key(self.prec_cb, PREC_KEYS)}

    def collect_config(self, train):
        v = self.vars
        try:
            cfg = self.training_cfg()
            min_len, autosave, synth_count = int(v["min_len"].get()), int(v["autosave"].get()), int(v["synth_count"].get())
        except (tk.TclError, ValueError):
            return self.fail("err_num")
        if not v["name"].get().strip():
            return self.fail("err_name")
        if not v["root"].get().strip():
            return self.fail("err_root")
        if not self.sources and not (self.project_dir() / "dataset" / "train.txt").exists():
            return self.fail("err_source")
        for s in self.sources:
            if s["kind"] == "folder" and not Path(s["value"]).expanduser().is_dir():
                return self.fail("err_folder")
        clean = {"lang": LANG_FILTERS[max(0, self.clean_cb.current())], "near_dup": bool(v["near_dup"].get()),
                 "min_len": max(1, min_len), "include": split_keywords(v["include"].get()),
                 "exclude": split_keywords(v["exclude"].get())}
        cfg.update({
            "name": v["name"].get().strip(), "root": v["root"].get().strip(),
            "sources": [dict(s) for s in self.sources], "mix": bool(v["mix"].get()), "clean": clean,
            "append": bool(v["append"].get()),
            "synth": {"kind": self.combo_key(self.synth_cb, SYNTH_KEYS), "count": max(1, synth_count),
                      "model": v["synth_model"].get().strip()},
            "chat": bool(v["chat"].get()), "resume": bool(v["resume"].get()), "recover": bool(v["recover"].get()),
            "lr_trial": bool(v["lr_trial"].get()), "compile": bool(v["compile"].get()),
            "autosave": max(0, autosave), "pause_ev": self.pause_ev, "train": train})
        return cfg

    def fail(self, key):
        messagebox.showwarning(T("err_title"), T(key))
        return None

    def start(self, train):
        if self.worker and self.worker.is_alive():
            return
        cfg = self.collect_config(train)
        if cfg is None:
            return
        self.stop_ev.clear()
        self.pause_ev.clear()
        self.label_pause()
        self.pb["value"] = 0
        self.b_start.configure(state="disabled")
        self.b_data.configure(state="disabled")
        self.b_pause.configure(state="normal" if train else "disabled")
        self.b_stop.configure(state="normal")
        self.append(self.log, "", replace=True)
        self.append(self.details, "", replace=True)
        self.live.set("")
        for chart in (self.chart_loss, self.chart_grad, self.chart_lr):
            chart.clear()
        self.nb.select(self.tab_run)
        self.worker = threading.Thread(target=self.work, args=(cfg,), daemon=True)
        self.worker.start()

    def work(self, cfg):
        rep = Reporter(self.q)
        ok = False
        try:
            run_pipeline(cfg, rep, self.stop_ev)
            ok = True
        except Stopped:
            rep.log(T("stopped"))
        except Exception:
            rep.log(traceback.format_exc())
        finally:
            rep.close()
            self.q.put(("done", ok))

    def finish(self, ok):
        self.pause_ev.clear()
        self.label_pause()
        self.b_start.configure(state="normal")
        self.b_data.configure(state="normal")
        self.b_pause.configure(state="disabled")
        self.b_stop.configure(state="disabled")
        if ok:
            self.pb["value"] = 100
            self.status.set(T("st_done"))
        else:
            self.status.set(T("st_stopped") if self.stop_ev.is_set() else T("st_error"))
        self.load_view()
        self.refresh_runs()
        if self.vars["notify"].get():
            self.bell()
            messagebox.showinfo(T("title"), T("notify_done"))

    def get_generator(self, model_dir, int8):
        key = (str(model_dir), (model_dir / "config.json").stat().st_mtime, int8)
        if self.generator[0] != key:
            self.generator = (key, load_generator(model_dir, int8))
            self.q.put(("chatmode", bool(read_json(model_dir / "config.json").get("chat"))))
        return self.generator[1]

    def generate(self):
        try:
            n, temp = int(self.vars["ntok"].get()), float(self.vars["temp"].get())
        except (tk.TclError, ValueError):
            self.fail("err_num")
            return
        message, dialog = self.prompt.get().strip(), bool(self.vars["chat_format"].get())
        if dialog and not message:
            return
        self.prompt.set("")
        if dialog:
            self.append(self.out, "%s: %s\n" % (T("you"), message))
        args = (self.project_dir() / "model", message, n, temp, dialog, list(self.history),
                bool(self.vars["int8"].get()))
        threading.Thread(target=self.generate_work, args=args, daemon=True).start()



    def generate_work(self, model_dir, message, n, temp, dialog, history, int8):
        try:
            gen = self.get_generator(model_dir, int8)
            if dialog:
                self.q.put(("chat", message, cut_reply(gen(chat_prompt(history, message), n, temp, True))))
            else:
                self.q.put(("gen", gen(message, n, temp, False)))
        except FileNotFoundError:
            self.q.put(("gen", T("no_model")))
        except Exception as e:
            self.q.put(("gen", str(e)))

    def export(self):
        threading.Thread(target=self.export_work, args=(self.project_dir(),), daemon=True).start()

    def export_work(self, proj):
        try:
            target = export_bundle(proj, Reporter(self.q))
            self.q.put(("gen", T("m_export_done", target) if target else T("no_model")))
        except Exception as e:
            self.q.put(("gen", str(e)))

    def settings_dict(self):
        data = {}
        for key, var in self.vars.items():
            try:
                data[key] = var.get()
            except (tk.TclError, ValueError):
                pass
        data["size"] = self.combo_key(self.size_cb, self.SIZE_KEYS)
        data["clean_lang"] = self.combo_key(self.clean_cb, LANG_FILTERS)
        data["resources"] = self.combo_key(self.res_cb, RES_KEYS)
        data["precision"] = self.combo_key(self.prec_cb, PREC_KEYS)
        data["synth_kind"] = self.combo_key(self.synth_cb, SYNTH_KEYS)
        data["sources"] = [dict(s) for s in self.sources]
        return data

    def apply_settings(self, data):
        for key, var in self.vars.items():
            if key in data:
                try:
                    var.set(data[key])
                except (tk.TclError, ValueError):
                    pass
        self.sources = [s for s in data.get("sources", []) if isinstance(s, dict) and s.get("kind") and s.get("value")]
        for cb, keys, key in ((self.size_cb, self.SIZE_KEYS, "size"), (self.clean_cb, LANG_FILTERS, "clean_lang"),
                              (self.res_cb, RES_KEYS, "resources"), (self.prec_cb, PREC_KEYS, "precision"),
                              (self.synth_cb, SYNTH_KEYS, "synth_kind")):
            if data.get(key) in keys:
                cb.current(keys.index(data[key]))
        self.on_mode()
        self.refresh_sources()

    def refresh_presets(self):
        self.preset_cb["values"] = sorted(self.presets)

    def store_presets(self):
        try:
            write_utf8(PRESETS_PATH, json.dumps(self.presets, ensure_ascii=False, indent=2))
        except OSError:
            pass

    def preset_save(self):
        name = simpledialog.askstring(T("preset"), T("preset_name"), parent=self)
        if name and name.strip():
            self.presets[name.strip()] = self.settings_dict()
            self.store_presets()
            self.refresh_presets()
            self.preset_cb.set(name.strip())

    def preset_load(self, _event=None):
        data = self.presets.get(self.preset_cb.get())
        if data:
            self.apply_settings(data)

    def preset_delete(self):
        name = self.preset_cb.get()
        if name in self.presets:
            del self.presets[name]
            self.store_presets()
            self.refresh_presets()
            self.preset_cb.set("")

    def toggle_pause(self):
        if self.pause_ev.is_set():
            self.pause_ev.clear()
        else:
            self.pause_ev.set()
        self.label_pause()

    def tick_resources(self):
        try:
            self.res_var.set(format_resources(self.monitor.sample()))
        except Exception:
            pass
        self.after(2000, self.tick_resources)

    def estimate(self):
        try:
            cfg = self.training_cfg()
        except (tk.TclError, ValueError):
            self.fail("err_num")
            return
        threading.Thread(target=self.estimate_work, args=(self.project_dir(), cfg), daemon=True).start()

    def estimate_work(self, proj, cfg):
        try:
            self.q.put(("est", estimate_plan(proj, cfg)))
        except Exception as e:
            self.q.put(("est", str(e)))

    def refresh_runs(self):
        self.runs = list_runs(self.project_dir())
        self.runs_tree.delete(*self.runs_tree.get_children())
        for i, r in enumerate(self.runs):
            self.runs_tree.insert("", "end", iid=str(i), values=(
                r.get("time", ""), r.get("mode", ""), "%.2fM" % (r.get("params", 0) / 1e6), r.get("steps", 0),
                "%.3f" % r.get("val_loss", 0), "%.1f" % r.get("ppl", 0), "%.3f" % r.get("bpc", 0),
                r.get("minutes", "")))

    def compare_runs(self):
        picked = [self.runs[int(i)] for i in self.runs_tree.selection() if int(i) < len(self.runs)]
        labels, data, lines = [], [], []
        for r in picked:
            labels.append("%s %s" % (r.get("time", "")[5:16], r.get("mode", "")))
            data.append([(p["t"], p["val"]) for p in r.get("curve", [])])
            lines.append("%s | %s | loss %.3f | ppl %.1f | bpc %.3f | lr %.1e | batch %s | block %s | %s" % (
                r.get("time", ""), r.get("mode", ""), r.get("val_loss", 0), r.get("ppl", 0), r.get("bpc", 0),
                r.get("lr", 0), r.get("batch", ""), r.get("block", ""), r.get("base_model", "")))
        self.cmp_chart.set_data(labels, data)
        self.append(self.runs_text, "\n".join(lines), replace=True)

    def evaluate_current(self):
        threading.Thread(target=self.evaluate_work, args=(self.project_dir(),), daemon=True).start()

    def evaluate_work(self, proj):
        try:
            result = evaluate_model(proj, Reporter(self.q))
            self.q.put(("eval", T("eval_result", result["loss"], result["ppl"], result["bpc"], result["tokens"])
                        if result else T("eval_none")))
        except Exception as e:
            self.q.put(("eval", str(e)))

    def restore_version_ui(self):
        names = getattr(self, "ver_names", [])
        idx = self.ver_cb.current()
        if 0 <= idx < len(names):
            threading.Thread(target=self.restore_work, args=(self.project_dir(), names[idx]), daemon=True).start()

    def restore_work(self, proj, name):
        rep = Reporter(self.q)
        try:
            restore_version(proj / "dataset", name)
            rep.log(T("m_ds_restored", name))
        except Exception as e:
            rep.log(str(e))
        self.view_work(proj, "")

    def export_dataset_ui(self):
        threading.Thread(target=self.export_dataset_work, args=(self.project_dir(),), daemon=True).start()

    def export_dataset_work(self, proj):
        try:
            out = export_dataset(proj, Reporter(self.q))
            self.q.put(("eval", T("m_ds_exported", out) if out else T("view_none")))
        except Exception as e:
            self.q.put(("eval", str(e)))

    def toggle_server(self):
        if self.server is not None:
            self.server.stop()
            self.server = None
            self.label_server()
            return
        try:
            port = int(self.vars["port"].get())
        except (tk.TclError, ValueError):
            self.fail("err_num")
            return
        args = (self.project_dir() / "model", port, safe_name(self.vars["name"].get()), bool(self.vars["int8"].get()))
        threading.Thread(target=self.server_work, args=args, daemon=True).start()

    def server_work(self, model_dir, port, name, int8):
        try:
            server = ApiServer(self.get_generator(model_dir, int8), name, port)
            server.start()
            self.q.put(("server", server))
        except FileNotFoundError:
            self.q.put(("gen", T("no_model")))
        except Exception as e:
            self.q.put(("gen", str(e)))

    def chat_clear(self):
        self.history = []
        self.append(self.out, "", replace=True)

    def load_view(self):
        threading.Thread(target=self.view_work, args=(self.project_dir(), self.view_filter.get()), daemon=True).start()

    def view_work(self, proj, needle):
        data_dir = proj / "dataset"
        self.q.put(("view", read_json(data_dir / "meta.json"), sample_dataset(data_dir / "dataset.jsonl", 200, needle),
                    list_versions(data_dir)))

    def show_view(self, meta, rows, versions):
        if meta:
            self.view_stats.set(T("view_stats", meta.get("documents", 0), meta.get("paragraphs", 0),
                                  meta.get("train_paragraphs", 0), meta.get("val_paragraphs", 0),
                                  meta.get("characters", 0), meta.get("duplicates_removed", 0),
                                  meta.get("junk_removed", 0)))
        else:
            self.view_stats.set(T("view_none"))
        self.view_tree.delete(*self.view_tree.get_children())
        self.view_rows = rows
        for i, row in enumerate(rows):
            self.view_tree.insert("", "end", iid=str(i), values=(
                str(row.get("source", ""))[:60], row.get("text", "")[:160].replace("\n", " ")))
        self.append(self.view_text, "", replace=True)
        self.ver_cb["values"] = ["%s (%s)" % (v["name"], v["paragraphs"]) for v in versions]
        self.ver_names = [v["name"] for v in versions]
        if versions:
            self.ver_cb.current(len(versions) - 1)

    def show_row(self, _event=None):
        sel = self.view_tree.selection()
        if sel and int(sel[0]) < len(self.view_rows):
            self.append(self.view_text, self.view_rows[int(sel[0])].get("text", ""), replace=True)

    def poll(self):
        try:
            while True:
                kind, *args = self.q.get_nowait()
                if kind == "log":
                    self.append(self.log, args[0] + "\n")
                elif kind == "progress":
                    self.pb["value"] = args[0] * 100
                    if args[1]:
                        self.status.set(args[1])
                elif kind == "metric":
                    row = args[0]
                    self.chart_loss.add(row["t"], row["train"], row["val"])
                    self.chart_grad.add(row["t"], row["gnorm"])
                    self.chart_lr.add(row["t"], row["lr"])
                    self.live.set(T("live_line", row["step"], row["epoch"], row["train"], row["val"], row["ppl"],
                                    row["gnorm"], row["wnorm"], row["lr"]))
                elif kind == "settings":
                    self.append(self.details, "".join("%s: %s\n" % pair for pair in args[0]), replace=True)
                elif kind == "gen":
                    self.append(self.out, args[0] + "\n", replace=False)
                elif kind == "chat":
                    self.history.append((args[0], args[1]))
                    self.append(self.out, "%s: %s\n\n" % (T("bot"), args[1]))
                elif kind == "chatmode":
                    self.vars["chat_format"].set(args[0])
                elif kind == "view":
                    self.show_view(args[0], args[1], args[2])
                elif kind == "est":
                    self.est_var.set(args[0])
                elif kind == "eval":
                    self.append(self.runs_text, args[0], replace=True)
                elif kind == "server":
                    self.server = args[0]
                    self.label_server()
                elif kind == "done":
                    self.finish(args[0])
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def close(self):
        self.stop_ev.set()
        if self.server is not None:
            self.server.stop()
        try:
            data = self.settings_dict()
            data["lang"] = LANG
            SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, tk.TclError):
            pass
        self.destroy()


def main():
    try:
        app = App()
    except tk.TclError as e:
        print("Cannot open a window:", e)
        return
    app.mainloop()


if __name__ == "__main__":
    main()
