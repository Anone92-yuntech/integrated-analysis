# Maintainer: guanboLu
"""A calm, minimal desktop front end for the integrated analysis project."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from queue import Empty
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from analysis_worker import SessionWorker
from overall import Thresholds
from status_model import Indicator, canvas_roi, preview_rect
from video_archive import VIDEO_FILTER, archived_path

BG = '#F2F5F4'
MODES = {'preview': '簡易預覽', 'overlay': '骨架與偵測框', 'background': '背景處理（僅 CSV）'}
INK = '#183831'
MUTED = '#637871'
ACCENT = '#146B55'
TONES = {'good': ('#146B55', '#E7F3ED'), 'alert': ('#B44337', '#FBEDEA'),
         'pending': ('#9A6D1D', '#FFF5DF'), 'neutral': ('#355C71', '#EDF4F8'),
         'muted': ('#71817B', '#F0F3F2')}


def clock(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


class StatusCard(tk.Frame):
    def __init__(self, master, number, title, note):
        super().__init__(master, bg='white', highlightbackground='#DFE8E3', highlightthickness=1)
        self.columnconfigure(0, weight=1)
        head = tk.Frame(self, bg='white')
        head.grid(row=0, column=0, sticky='ew', padx=22, pady=(18, 0))
        tk.Label(head, text=number, bg='#EFF5F2', fg=ACCENT,
                 font=('Segoe UI', 10, 'bold'), padx=7, pady=3).pack(side='left')
        tk.Label(head, text=title, bg='white', fg=INK,
                 font=('Microsoft JhengHei UI', 13, 'bold')).pack(side='left', padx=10)
        self.value = tk.Label(self, text='等待偵測', bg='white', fg=MUTED,
                              font=('Microsoft JhengHei UI', 27, 'bold'), anchor='w')
        self.value.grid(row=1, column=0, sticky='ew', padx=22, pady=(13, 5))
        self.note = tk.Label(self, text=note, bg='white', fg=MUTED, justify='left',
                            font=('Microsoft JhengHei UI', 10), anchor='w', wraplength=250)
        self.note.grid(row=2, column=0, sticky='ew', padx=22, pady=(0, 18))

    def set(self, indicator):
        color, _ = TONES[indicator.tone]
        self.value.configure(text=indicator.text, fg=color)
        self.note.configure(text=indicator.note)


class AnalysisApp:
    def __init__(self, root, *, input_path=None, auto_start=False, max_frames=None, mode='preview'):
        self.mode = mode
        self.root, self.worker, self.packet = root, None, None
        self.max_frames = max_frames
        self.closing = False
        self.roi_mode = self.roi_armed = False
        self.roi_start = None
        self.photo = None
        self.last_output = None
        self.last_output_video = None
        self.reviewer = None
        self.batch_window = None
        self.finished = False
        self.thresholds = Thresholds.load()
        self.overall = None
        self.overall_judgments = None
        self.overall_completed = False
        self.input_path = Path(input_path).absolute() if input_path else None
        root.title('整合行為分析｜簡易介面')
        root.configure(bg=BG)
        width = min(1280, root.winfo_screenwidth() - 60)
        height = min(850, root.winfo_screenheight() - 90)
        root.geometry(f'{width}x{height}+30+30')
        root.minsize(980, 690)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.option_add('*Font', ('Microsoft JhengHei UI', 11))
        self.style = ttk.Style(root)
        self.style.theme_use('clam')
        self.style.configure('TProgressbar', background=ACCENT, troughcolor='#E4ECE7',
                             borderwidth=0, lightcolor=ACCENT, darkcolor=ACCENT)
        self.style.configure('TCheckbutton', background=BG, foreground=MUTED, font=('Microsoft JhengHei UI', 10))
        self.style.map('TCheckbutton', background=[('active', BG)])
        self.style.configure('TCombobox', padding=5)
        shell = tk.Frame(root, bg=BG)
        shell.pack(fill='both', expand=True, padx=28, pady=(22, 16))
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(2, weight=1)

        header = tk.Frame(shell, bg=BG)
        header.grid(row=0, column=0, sticky='ew', pady=(0, 18))
        tk.Label(header, text='行為觀察', bg=BG, fg=INK,
                 font=('Microsoft JhengHei UI', 24, 'bold')).pack(side='left')
        self.badge = tk.Label(header, text='●  待開始', bg='#E5ECE8', fg=MUTED,
                              font=('Microsoft JhengHei UI', 10, 'bold'), padx=13, pady=7)
        self.badge.pack(side='right')
        self.review_button = self.button(header, '回放複查', self.show_reviewer, secondary=True)
        self.review_button.pack(side='right', padx=(0, 12))
        self.admin_button = self.button(header, '系統管理員', self.show_admin, secondary=True)
        self.admin_button.pack(side='right', padx=(0, 12))
        self.batch_button = self.button(header, '批次背景處理', self.show_batch, secondary=True)
        self.batch_button.pack(side='right', padx=(0, 12))

        toolbar = tk.Frame(shell, bg='white', padx=16, pady=12,
                           highlightbackground='#DFE8E3', highlightthickness=1)
        toolbar.grid(row=1, column=0, sticky='ew', pady=(0, 16))
        self.choose_button = self.button(toolbar, '選擇影片', self.choose, secondary=True)
        self.choose_button.pack(side='left')
        self.file_text = tk.Label(toolbar, text='尚未選擇影片', bg='white', fg=MUTED, width=1,
                                  anchor='w', font=('Microsoft JhengHei UI', 10))
        self.file_text.pack(side='left', fill='x', expand=True, padx=14)
        self.start_button = self.button(toolbar, '開始偵測', self.start)
        self.start_button.pack(side='left', padx=(5, 8))
        self.pause_button = self.button(toolbar, '暫停', self.pause, secondary=True)
        self.pause_button.pack(side='left', padx=(0, 8))
        self.stop_button = self.button(toolbar, '停止', self.stop, secondary=True)
        self.stop_button.pack(side='left')

        middle = tk.Frame(shell, bg=BG)
        self.middle = middle
        middle.grid(row=2, column=0, sticky='nsew')
        middle.columnconfigure(0, weight=1)
        middle.columnconfigure(1, minsize=300)
        middle.rowconfigure(0, weight=1)
        video = tk.Frame(middle, bg='white', highlightbackground='#DFE8E3', highlightthickness=1)
        video.grid(row=0, column=0, sticky='nsew', padx=(0, 18))
        video.rowconfigure(1, weight=1)
        video.columnconfigure(0, weight=1)
        video_head = tk.Frame(video, bg='white')
        video_head.grid(row=0, column=0, sticky='ew', padx=16, pady=12)
        tk.Label(video_head, text='影片預覽', bg='white', fg=INK,
                 font=('Microsoft JhengHei UI', 11, 'bold')).pack(side='left')
        self.target_text = tk.Label(video_head, text='自動選擇受試者', bg='white', fg=MUTED,
                                    font=('Microsoft JhengHei UI', 10))
        self.target_text.pack(side='right')
        self.canvas = tk.Canvas(video, bg='#13251F', bd=0, highlightthickness=0, cursor='arrow')
        self.canvas.grid(row=1, column=0, sticky='nsew')
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.canvas.bind('<ButtonPress-1>', self.roi_press)
        self.canvas.bind('<B1-Motion>', self.roi_drag)
        self.canvas.bind('<ButtonRelease-1>', self.roi_release)
        self.time_text = tk.Label(video, text='00:00:00 / 00:00:00', bg='white', fg=MUTED,
                                  font=('Segoe UI', 10), anchor='w')
        self.time_text.grid(row=2, column=0, sticky='ew', padx=16, pady=(9, 5))
        self.background_panel = tk.Frame(shell, bg='white')
        tk.Label(self.background_panel, text='背景分析', bg='white', fg=INK,
                 font=('Microsoft JhengHei UI', 22, 'bold')).place(relx=.5, rely=.43, anchor='center')
        tk.Label(self.background_panel, text='每 5 秒的統計將儲存為同名 CSV。',
                 bg='white', fg=MUTED).place(relx=.5, rely=.57, anchor='center')

        side = tk.Frame(middle, bg=BG)
        side.grid(row=0, column=1, sticky='nsew')
        side.columnconfigure(0, weight=1)
        cards = [('01', '表情類別', '中性／正向／未偵測'),
                 ('02', '負向動作', '搖頭、雙手揮動、趴桌或離座'),
                 ('03', '任務行為', '是否與玩具接觸')]
        self.cards = []
        for row, (number, title, note) in enumerate(cards):
            card = StatusCard(side, number, title, note)
            card.grid(row=row, column=0, sticky='nsew', pady=(0, 12 if row < 2 else 0))
            side.rowconfigure(row, weight=1)
            self.cards.append(card)

        options = tk.Frame(shell, bg=BG)
        options.grid(row=3, column=0, sticky='ew', pady=(14, 0))
        self.mode_label = tk.StringVar(value=MODES[mode])
        tk.Label(options, text='處理模式', bg=BG, fg=INK).pack(side='left', padx=(0, 6))
        self.mode_menu = ttk.Combobox(options, state='readonly', width=20, textvariable=self.mode_label,
                                      values=tuple(MODES.values()))
        self.mode_menu.pack(side='left', padx=(0, 14))
        self.mode_menu.bind('<<ComboboxSelected>>', self.change_mode)
        self.button(options, '開啟結果資料夾', self.open_results, text_only=True).pack(side='left', padx=12)
        self.advanced_button = self.button(options, '進階控制 ▾', self.toggle_advanced, text_only=True)
        self.advanced_button.pack(side='right')
        self.advanced = tk.Frame(shell, bg='#E7EEEA', padx=12, pady=10)
        self.id_var = tk.StringVar()
        tk.Label(self.advanced, text='人物 ID', bg='#E7EEEA', fg=INK).pack(side='left')
        self.id_combo = ttk.Combobox(self.advanced, textvariable=self.id_var, width=6, state='readonly')
        self.id_combo.pack(side='left', padx=8)
        self.select_button = self.button(self.advanced, '選擇 ID', self.select_id, secondary=True)
        self.select_button.pack(side='left', padx=(0, 8))
        self.reselect_button = self.button(self.advanced, '重新選人', lambda: self.command('reselect'), secondary=True)
        self.reselect_button.pack(side='left', padx=(0, 8))
        self.cancel_button = self.button(self.advanced, '取消座位', lambda: self.command('cancel_seat'), secondary=True)
        self.cancel_button.pack(side='left', padx=(0, 8))
        self.roi_button = self.button(self.advanced, '手動框選座位', self.begin_roi, secondary=True)
        self.roi_button.pack(side='left')
        tk.Label(self.advanced, text='先取消座位，再框選', bg='#E7EEEA', fg=MUTED,
                 font=('Microsoft JhengHei UI', 9)).pack(side='left', padx=10)
        self.message = tk.Label(shell, text='選擇影片後按「開始偵測」。', bg=BG, fg=MUTED,
                                anchor='w', justify='left', wraplength=1150,
                                font=('Microsoft JhengHei UI', 10))
        self.message.grid(row=5, column=0, sticky='ew', pady=(12, 0))
        self.summary_panel = tk.Frame(shell, bg='white', highlightthickness=1, highlightbackground='#DFE8E3')
        self.summary_panel.grid(row=6, column=0, sticky='ew', pady=(8, 0))
        self.summary_title = tk.Label(self.summary_panel, bg='white', fg=INK,
                                      font=('Microsoft JhengHei UI', 11, 'bold'))
        self.summary_title.pack(side='left', padx=12, pady=8)
        self.motivation_summary = tk.Label(self.summary_panel, bg='white', anchor='w')
        self.motivation_summary.pack(side='left', padx=(0, 12), fill='x', expand=True)
        self.stress_summary = tk.Label(self.summary_panel, bg='white', anchor='w')
        self.stress_summary.pack(side='left', padx=(0, 12), fill='x', expand=True)
        self.summary_panel.grid_remove()
        footer = tk.Frame(shell, bg=BG)
        footer.grid(row=7, column=0, sticky='ew', pady=(8, 0))
        footer.columnconfigure(1, weight=1)
        tk.Label(footer, text='處理進度', bg=BG, fg=INK).grid(row=0, column=0, padx=(0, 10))
        self.progress = ttk.Progressbar(footer, maximum=100)
        self.progress.grid(row=0, column=1, sticky='ew')
        self.progress_text = tk.Label(footer, text='0%', bg=BG, fg=INK)
        self.progress_text.grid(row=0, column=2, padx=(10, 0))
        self.change_mode()
        if self.input_path:
            self.show_archive_plan()
        root.bind('<space>', lambda e: self.pause() if root.focus_get() != self.id_combo else None)
        root.bind('<Escape>', lambda e: self.cancel_roi())
        root.after(40, self.poll)
        if auto_start:
            root.after(300, self.start)

    def button(self, master, text, command, secondary=False, text_only=False):
        return tk.Button(master, text=text, command=command,
            bg=master['bg'] if text_only else '#EEF4F0' if secondary else ACCENT,
            fg=ACCENT if secondary or text_only else 'white',
            activebackground='#DCE9E1' if secondary or text_only else '#0F5544',
            activeforeground=INK if secondary or text_only else 'white',
            disabledforeground='#98A79F', relief='flat', bd=0, cursor='hand2',
            font=('Microsoft JhengHei UI', 10, 'bold'), padx=13, pady=8)

    def set_running(self, running):
        for button in (self.choose_button, self.start_button, self.review_button, self.admin_button, self.batch_button):
            button.configure(state='disabled' if running else 'normal')
        self.mode_menu.configure(state='disabled' if running else 'readonly')
        for button in (self.pause_button, self.stop_button, self.select_button,
                       self.reselect_button, self.cancel_button, self.roi_button):
            button.configure(state='normal' if running else 'disabled')

    def change_mode(self, _event=None):
        if self.worker is not None:
            return
        self.mode = next(key for key, label in MODES.items() if label == self.mode_label.get())
        if self.mode == 'background':
            self.middle.grid_remove()
            self.advanced.grid_remove()
            self.advanced_button.configure(state='disabled', text='進階控制 ▾')
            self.background_panel.grid(row=2, column=0, sticky='nsew')
        else:
            self.background_panel.grid_remove()
            self.middle.grid()
            self.advanced_button.configure(state='normal')
        self.set_running(False)

    def update_progress(self, packet=None, completed=False):
        packet = packet or {}
        count = packet.get('processed_frames', 0)
        total = packet.get('total_frames') or 0
        if completed or total > 0 or not count:
            self.progress.stop()
            percent = 100 if completed else min(99, int(100 * count / total)) if total else 0
            self.progress.configure(mode='determinate', value=percent)
            self.progress_text.configure(text=f'{percent}%')
        else:
            if str(self.progress['mode']) != 'indeterminate':
                self.progress.configure(mode='indeterminate')
                self.progress.start(90)
            self.progress_text.configure(text=f'已處理 {count} 幀')

    def choose(self):
        filename = filedialog.askopenfilename(parent=self.root, title='選擇要分析的影片',
            filetypes=[('影片檔案', VIDEO_FILTER), ('所有檔案', '*.*')])
        if filename:
            self.input_path = Path(filename)
            self.packet = None
            self.overall = None
            self.show_overall()
            self.update_progress()
            self.time_text.configure(text='00:00:00 / 00:00:00')
            self.target_text.configure(text='自動選擇受試者')
            self.reset_cards()
            self.draw()
            self.show_archive_plan()

    def show_archive_plan(self):
        destination = archived_path(self.input_path)
        self.file_text.configure(text=self.input_path.name)
        self.message.configure(text=f'預計影片位置　{destination}\n'
                                    f'預計 CSV　{destination.with_suffix(".csv")}', fg=MUTED)

    def reset_cards(self):
        for card in self.cards:
            card.set(Indicator('等待偵測', 'muted', '等待下一個有效畫面'))

    def start(self):
        if self.worker is not None:
            return
        batch = self.batch_window
        if batch and batch.window.winfo_exists() and batch.batch.active:
            self.show_batch()
            self.message.configure(text='請等批次處理結束，再開始單部偵測。')
            return
        if self.input_path is None:
            self.choose()
        if self.input_path is None:
            return
        if not self.input_path.is_file():
            messagebox.showerror('找不到影片', '影片不存在，請重新選擇。', parent=self.root)
            return
        if not self.close_reviewer():
            return
        if batch and batch.window.winfo_exists() and batch.batch.active:
            self.show_batch()
            return
        self.packet, self.finished = None, False
        self.overall = None
        self.show_overall()
        self.message.configure(fg=MUTED)
        self.id_combo.configure(values=())
        self.id_var.set('')
        self.target_text.configure(text='自動選擇受試者')
        self.update_progress()
        self.time_text.configure(text='00:00:00 / 00:00:00')
        self.reset_cards()
        self.draw()
        self.worker = SessionWorker(self.input_path, max_frames=self.max_frames, mode=self.mode,
                                    archive=True, thresholds=self.thresholds)
        self.set_running(True)
        self.pause_button.configure(text='暫停')
        self.badge.configure(text='●  載入中', fg=ACCENT, bg='#E2EFE7')
        self.message.configure(text='正在載入模型，請稍候…')
        self.worker.start()

    def pause(self):
        if self.worker is None or self.worker.stop_requested.is_set():
            return
        if self.worker.paused.is_set():
            self.cancel_roi()
            self.worker.paused.clear()
            self.pause_button.configure(text='暫停')
            self.badge.configure(text='●  偵測中', fg=ACCENT, bg='#E2EFE7')
            self.message.configure(text='背景分析中，每 5 秒彙整至 CSV。' if self.mode == 'background'
                                   else '畫面顯示當前狀態；儲存結果依原有 5 秒規則彙整。')
        else:
            self.worker.paused.set()
            self.pause_button.configure(text='繼續偵測')
            self.message.configure(text='正在暫停，等待目前影格處理完成…')

    def stop(self):
        if self.worker is not None:
            self.cancel_roi()
            self.worker.stop_requested.set()
            self.pause_button.configure(state='disabled')
            self.stop_button.configure(state='disabled')
            self.badge.configure(text='●  正在停止', fg=MUTED, bg='#E5ECE8')
            self.message.configure(text='正在完成當前影格並釋放模型…')

    def command(self, name, value=None):
        if self.worker is not None and not self.worker.stop_requested.is_set():
            self.worker.commands.put((name, value))

    def select_id(self):
        try:
            target = int(self.id_var.get())
        except ValueError:
            self.message.configure(text='請從清單選擇目前有效的人物 ID。')
            return
        self.command('select', target)

    def toggle_advanced(self):
        if self.advanced.winfo_manager():
            self.advanced.grid_remove()
            self.advanced_button.configure(text='進階控制 ▾')
        else:
            self.advanced.grid(row=4, column=0, sticky='ew', pady=(10, 0))
            self.advanced_button.configure(text='收起控制 ▴')

    def open_results(self):
        if self.input_path is None:
            messagebox.showinfo('開啟結果資料夾', '請先選擇影片。', parent=self.root)
            return
        directory = self.input_path.absolute().parent
        try:
            os.startfile(str(directory))
        except OSError as exc:
            messagebox.showerror('無法開啟資料夾', str(exc), parent=self.root)

    def draw(self):
        if self.mode == 'background':
            return
        self.canvas.delete('all')
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.packet is None:
            self.canvas.create_oval(cw / 2 - 24, ch / 2 - 64, cw / 2 + 24, ch / 2 - 16,
                                    outline='#74998A', width=2)
            self.canvas.create_polygon(cw / 2 - 5, ch / 2 - 52, cw / 2 - 5, ch / 2 - 28,
                                       cw / 2 + 12, ch / 2 - 40, fill='#A3C3B4')
            self.canvas.create_text(cw / 2, ch / 2 + 17, text='在這裡開始觀察', fill='#DAE8E0',
                                    font=('Microsoft JhengHei UI', 18, 'bold'))
            self.canvas.create_text(cw / 2, ch / 2 + 51, text='選擇影片，即可查看三項即時狀態',
                                    fill='#89A898', font=('Microsoft JhengHei UI', 11))
            return
        image = self.packet['image']
        left, top, width, height = preview_rect(image.size, (cw, ch))
        self.photo = ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.BILINEAR))
        self.canvas.create_image(left, top, image=self.photo, anchor='nw')

    def begin_roi(self):
        if self.worker is None or self.packet is None:
            return
        self.worker.paused.set()
        self.pause_button.configure(text='繼續偵測')
        self.roi_armed = True
        self.message.configure(text='正在暫停；畫面穩定後，拖曳框選座位。Esc 取消框選。')

    def cancel_roi(self):
        self.roi_mode = self.roi_armed = False
        self.roi_start = None
        self.canvas.delete('roi')
        self.canvas.configure(cursor='arrow')

    def roi_press(self, event):
        if self.roi_mode:
            self.roi_start = (event.x, event.y)

    def roi_drag(self, event):
        if self.roi_mode and self.roi_start is not None:
            self.canvas.delete('roi')
            self.canvas.create_rectangle(*self.roi_start, event.x, event.y, outline='#F4C969',
                                         width=3, tags='roi')

    def roi_release(self, event):
        if not self.roi_mode or self.roi_start is None or self.packet is None:
            return
        roi = canvas_roi(self.roi_start, (event.x, event.y), self.packet['image'].size,
                         (self.canvas.winfo_width(), self.canvas.winfo_height()),
                         self.packet['processing_size'])
        if roi is None:
            self.message.configure(text='請在影片範圍內框出座位，框選範圍不可太小。')
            self.canvas.delete('roi')
            self.roi_start = None
            return
        self.command('seat', (self.packet['frame_index'], roi))
        self.cancel_roi()

    def show_packet(self, packet):
        self.update_progress(packet)
        if self.worker is not None and not self.worker.paused.is_set() and not self.worker.stop_requested.is_set():
            self.badge.configure(text='●  偵測中', fg=ACCENT, bg='#E2EFE7')
        if self.mode == 'background':
            return
        self.packet = packet
        for card, indicator in zip(self.cards, packet['indicators']):
            card.set(indicator)
        self.time_text.configure(text=f'{clock(packet["timestamp"])} / {clock(packet["duration"])}')
        target = packet['target_id']
        self.target_text.configure(text=f'受試者 ID {target}' if target is not None else '正在選擇受試者')
        ids = tuple(str(n) for n in packet['track_ids'])
        self.id_combo.configure(values=ids)
        if self.id_var.get() not in ids:
            self.id_var.set(str(target) if str(target) in ids else ids[0] if ids else '')
        self.draw()

    def poll(self):
        worker = self.worker
        if worker is not None:
            try:
                self.show_packet(worker.preview.get_nowait())
            except Empty:
                pass
            done = None
            while True:
                try:
                    event, value = worker.events.get_nowait()
                except Empty:
                    break
                if event == 'status':
                    self.message.configure(text=value)
                elif event == 'video_path':
                    self.input_path = value
                elif event == 'invalidate':
                    self.reset_cards()
                    if self.packet is not None:
                        self.packet = dict(self.packet, target_id=None)
                    self.target_text.configure(text='等待更新')
                elif event == 'paused':
                    self.badge.configure(text='●  已暫停', fg='#9A6D1D', bg='#FFF0D6')
                    if self.roi_armed:
                        self.roi_armed, self.roi_mode = False, True
                        self.canvas.configure(cursor='crosshair')
                        self.message.configure(text='在影片內拖曳框選座位。完成後按「繼續偵測」。')
                    else:
                        self.message.configure(text='已暫停，按「繼續偵測」恢復。')
                elif event == 'done':
                    done = value
            # A ROI request made while already paused needs no further worker transition.
            if self.roi_armed and worker.paused.is_set() and getattr(worker, '_announced_pause', False):
                self.roi_armed, self.roi_mode = False, True
                self.canvas.configure(cursor='crosshair')
            if done is not None:
                try:
                    self.show_packet(worker.preview.get_nowait())
                except Empty:
                    pass
                self.update_progress(done.get('progress'), completed=bool(done.get('completed') and not done['error']))
                if str(self.progress['mode']) == 'indeterminate':
                    self.progress.stop()
                self.finished = True
                self.input_path = done.get('video_path', self.input_path)
                self.last_output = done['output']
                self.last_output_video = self.input_path if self.last_output and not done['error'] else None
                self.set_running(False)
                self.worker = None
                self.cancel_roi()
                self.pause_button.configure(text='暫停')
                if done['error']:
                    text = '偵測中斷'
                    detail, color = done['error'], '#B44337'
                elif done['completed']:
                    text = '偵測完成'
                    detail, color = f'CSV　{done["output"]}', MUTED
                    if done.get('summary'):
                        detail += f'\n摘要 TXT　{done["summary"]}'
                    elif done.get('summary_warning'):
                        detail += '\n' + done['summary_warning']
                        color = '#B44337'
                else:
                    text = '已停止' if done['stopped'] else '僅處理部分影片'
                    detail, color = f'{text}，未發布正式 CSV。', MUTED
                self.message.configure(text=f'{detail}\n影片位置　{self.input_path}', fg=color)
                self.overall = done.get('totals') if not done['error'] else None
                self.overall_judgments = done.get('judgments')
                self.overall_completed = bool(done.get('completed'))
                self.show_overall()
                self.badge.configure(text='●  ' + text, fg=MUTED, bg='#E5ECE8')
                if self.closing:
                    self.root.destroy()
                    return
        self.root.after(40, self.poll)

    def show_overall(self):
        totals = self.overall
        if not totals or not totals.windows:
            self.summary_panel.grid_remove()
            return
        self.summary_title.configure(text='整體判斷' if self.overall_completed else '已處理片段')
        motivation, stress = self.overall_judgments or totals.judgments(self.thresholds)
        for label, indicator, outcome, count, high in (
            (self.motivation_summary, '動機', motivation, totals.toy_windows, ACCENT),
            (self.stress_summary, '壓力', stress, totals.negative_windows, '#B44337'),
        ):
            share = 100 * count / totals.windows
            color = high if outcome in ('高動機', '壓力高') else MUTED
            label.configure(text=f'{indicator}　{outcome}　{count}/{totals.windows}（{share:.2f}%）', fg=color)
        self.summary_panel.grid()

    def show_admin(self):
        if self.worker is not None:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title('系統管理員')
        dialog.transient(self.root)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=18)
        frame.pack(fill='both', expand=True)
        motivation = tk.StringVar(dialog, value=f'{self.thresholds.motivation:g}')
        stress = tk.StringVar(dialog, value=f'{self.thresholds.stress:g}')
        ttk.Label(frame, text='整體判斷使用 5 秒窗口的比例。達到門檻即成立。').grid(
            row=0, column=0, columnspan=3, sticky='w', pady=(0, 10))
        for row, (title, variable) in enumerate((('高動機｜玩具互動窗口', motivation),
                                                 ('壓力高｜負向動作窗口', stress)), 1):
            ttk.Label(frame, text=title).grid(row=row, column=0, sticky='w', pady=4)
            entry = ttk.Entry(frame, textvariable=variable, width=10, name=f'threshold{row}')
            entry.grid(row=row, column=1, padx=(14, 5))
            ttk.Label(frame, text='%').grid(row=row, column=2)

        feedback = tk.StringVar(dialog)
        tk.Label(frame, textvariable=feedback, fg='#B44337', wraplength=300, justify='left').grid(
            row=3, column=0, columnspan=3, sticky='w')

        def restore_defaults():
            defaults = Thresholds()
            motivation.set(str(defaults.motivation))
            stress.set(str(defaults.stress))
            feedback.set('')

        def apply():
            try:
                thresholds = Thresholds.from_values(motivation.get(), stress.get())
                thresholds.save()
            except ValueError as exc:
                feedback.set(str(exc))
                return
            except OSError as exc:
                feedback.set(f'無法儲存門檻設定：{exc}')
                return
            self.thresholds = thresholds
            self.show_overall()
            dialog.destroy()

        buttons = ttk.Frame(frame)
        buttons.grid(row=4, column=0, columnspan=3, sticky='ew', pady=(12, 0))
        ttk.Button(buttons, text='還原預設', command=restore_defaults).pack(side='left')
        ttk.Button(buttons, text='套用', command=apply).pack(side='right')
        ttk.Button(buttons, text='取消', command=dialog.destroy).pack(side='right', padx=6)
        dialog.bind('<Return>', lambda _: apply())
        dialog.bind('<Escape>', lambda _: dialog.destroy())
        dialog.grab_set()
        frame.nametowidget('threshold1').focus_set()

    def show_reviewer(self):
        if self.worker is not None:
            return
        if self.reviewer and self.reviewer.window.winfo_exists():
            self.reviewer.window.deiconify()
            self.reviewer.window.lift()
            return
        from review_ui import ReviewWindow
        self.reviewer = ReviewWindow(self.root)
        if self.last_output_video and Path(self.last_output).is_file() and self.last_output_video.is_file():
            self.reviewer.open_folder(self.last_output_video.parent)

    def show_batch(self):
        if self.worker is not None:
            return
        if self.batch_window and self.batch_window.window.winfo_exists():
            self.batch_window.window.deiconify()
            self.batch_window.window.lift()
            return
        from batch_ui import BatchWindow
        self.batch_window = BatchWindow(self.root, lambda: self.thresholds, lambda: self.worker is None)

    def close_reviewer(self):
        if self.reviewer and self.reviewer.window.winfo_exists() and not self.reviewer.request_close():
            return False
        self.reviewer = None
        return True

    def close(self):
        if not self.close_reviewer():
            return
        batch = self.batch_window
        if batch and batch.window.winfo_exists() and not batch.request_close(after_close=self.root.destroy):
            return
        if self.worker is not None:
            self.closing = True
            self.stop()
            self.choose_button.configure(state='disabled')
            self.start_button.configure(state='disabled')
            return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--auto-start', action='store_true')
    parser.add_argument('--save-results', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=tuple(MODES), default='preview')
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames 必須大於 0')
    root = tk.Tk()
    AnalysisApp(root, input_path=args.input, auto_start=args.auto_start, max_frames=args.max_frames, mode=args.mode)
    root.mainloop()


if __name__ == '__main__':
    main()
