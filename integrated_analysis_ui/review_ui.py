"""Desktop video review, with window-level corrections and frame-time bookmarks."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from review_data import Bookmark, FIELDS, ReviewDocument, pairing_warnings, time_label
from review_video import ReviewVideo
from status_model import preview_rect
from video_archive import VIDEO_FILTER, result_pair

TRACKS = ('正向表情', '負向動作觸發', '任務行為進行中')
LABELS = (('中性', '正向', '未偵測'), ('未觸發', '有', '無法判斷'), ('未達門檻', '進行中', '無法判斷'))
COLORS = ('#39855E', '#C55941', '#407BB3')
INK, MUTED, BORDER = '#17352D', '#4D675E', '#CBD9D3'
PAGE, VIDEO, MARKER = '#F2F5F4', '#15251E', '#72579F'


class ReviewWindow:
    def __init__(self, master):
        self.window = tk.Toplevel(master)
        self.window.title('整合行為分析｜回放複查')
        width = min(1220, self.window.winfo_screenwidth() - 32)
        height = min(850, self.window.winfo_screenheight() - 80)
        self.window.geometry(f'{width}x{height}')
        self.window.minsize(950, 640)
        self.window.protocol('WM_DELETE_WINDOW', self.request_close)
        self.doc = self.video = self.frame = self.image = self.photo = None
        self.timer = None
        self.pending_frame = None
        self.playing = False
        self.eof = False
        self.view = (0, 1)
        self.window_rows = ()
        self.row = None
        self.mark_order = []
        self.status = tk.StringVar(self.window)

        shell = tk.Frame(self.window, bg=PAGE, padx=20, pady=14)
        shell.pack(fill='both', expand=True)
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(1, weight=1)
        toolbar = tk.Frame(shell, bg=PAGE)
        toolbar.grid(row=0, column=0, sticky='ew', pady=(0, 10))
        ttk.Button(toolbar, text='開啟結果資料夾', command=self.choose_folder).pack(side='left', padx=(0, 6))
        ttk.Button(toolbar, text='手動選檔', command=self.choose_files).pack(side='left')
        self.file_label = ttk.Label(toolbar, text='請選擇結果資料夾', justify='left')
        self.file_label.pack(side='left', padx=12, fill='x', expand=True)
        self.save_button = ttk.Button(toolbar, text='儲存更正與註記', command=self.save)
        self.save_button.pack(side='right')
        toolbar.bind('<Configure>', self.resize_title)

        main = tk.Frame(shell, bg=PAGE)
        main.grid(row=1, column=0, sticky='nsew')
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        left = tk.Frame(main, bg='white', highlightthickness=1, highlightbackground=BORDER)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.player = tk.Canvas(left, bg=VIDEO, highlightthickness=0, width=400, height=220)
        self.player.grid(row=0, column=0, sticky='nsew')
        self.player.bind('<Configure>', self.draw_frame)
        controls = tk.Frame(left, bg='white', padx=8, pady=6)
        controls.grid(row=1, column=0, sticky='ew')
        self.play_button = ttk.Button(controls, text='播放', command=self.toggle_play, width=7)
        self.prev_button = ttk.Button(controls, text='上一段', command=lambda: self.change_window(-1), width=7)
        self.next_button = ttk.Button(controls, text='下一段', command=lambda: self.change_window(1), width=7)
        for button in (self.play_button, self.prev_button, self.next_button):
            button.pack(side='left', padx=(0, 4))
        self.time_text = ttk.Label(controls, text='00:00:00.000 / 00:00:00')
        self.time_text.pack(side='left', padx=6)
        self.zoom_menu = ttk.Combobox(controls, state='readonly', width=9, values=('全片', '5 分鐘', '1 分鐘'))
        self.zoom_menu.current(0)
        self.zoom_menu.pack(side='right')
        self.zoom_menu.bind('<<ComboboxSelected>>', lambda _event: self.update_view(center=True))

        self.timeline = tk.Canvas(left, bg='white', height=140, highlightthickness=0, cursor='hand2')
        self.timeline.grid(row=2, column=0, sticky='ew')
        self.timeline.bind('<Configure>', self.draw_timeline)
        self.timeline.bind('<Button-1>', self.timeline_click)
        tk.Label(left, text='色帶 成立　淺灰 未成立　斜紋 無法判斷　留白 無紀錄',
                 bg='white', fg=MUTED, font=('Microsoft JhengHei UI', 9), anchor='w').grid(
                     row=3, column=0, sticky='ew', padx=10, pady=(0, 7))

        side = tk.Frame(main, bg=PAGE, width=302)
        side.grid(row=0, column=1, sticky='nsew')
        side.columnconfigure(0, weight=1)
        side.rowconfigure(1, weight=1)
        editor = ttk.LabelFrame(side, text='窗口更正', padding=10)
        editor.grid(row=0, column=0, sticky='ew')
        editor.columnconfigure(1, weight=1)
        self.row_label = ttk.Label(editor, text='點選時間軸查看 5 秒窗口', wraplength=278)
        self.row_label.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 6))
        self.row_menu = ttk.Combobox(editor, width=20, state='disabled', postcommand=self.pause)
        self.row_menu.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        self.row_menu.bind('<<ComboboxSelected>>', self.select_row)
        self.fields = {}
        for index, (field, title, labels) in enumerate(zip(FIELDS, ('表情', '負向動作', '任務行為'), LABELS), 2):
            ttk.Label(editor, text=title).grid(row=index, column=0, sticky='w', padx=(0, 10), pady=2)
            combo = ttk.Combobox(editor, width=15, values=labels, state='disabled', postcommand=self.pause)
            combo.grid(row=index, column=1, sticky='ew', pady=2)
            combo.bind('<<ComboboxSelected>>', lambda _, name=field: self.apply_value(name))
            self.fields[field] = combo
        self.revert_button = ttk.Button(editor, text='還原本段更正', command=self.revert_row)
        self.revert_button.grid(row=5, column=0, columnspan=2, sticky='e', pady=(7, 0))

        notes = ttk.LabelFrame(side, text='時間標記', padding=10)
        notes.grid(row=1, column=0, sticky='nsew', pady=(10, 0))
        notes.columnconfigure(0, weight=1)
        notes.rowconfigure(1, weight=1)
        ttk.Label(notes, text='雙擊清單可跳轉。有文字才會儲存。', wraplength=265).grid(
            row=0, column=0, sticky='w', pady=(0, 6))
        self.mark_list = tk.Listbox(notes, height=5, width=29, exportselection=False, activestyle='none')
        self.mark_list.grid(row=1, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(notes, command=self.mark_list.yview)
        scrollbar.grid(row=1, column=1, sticky='ns')
        self.mark_list.configure(yscrollcommand=scrollbar.set)
        self.mark_list.bind('<Double-Button-1>', self.jump_mark)
        self.mark_list.bind('<Return>', self.jump_mark)
        self.mark_list.bind('<<ListboxSelect>>', lambda _event: self.update_buttons())
        mark_buttons = ttk.Frame(notes)
        mark_buttons.grid(row=2, column=0, sticky='w', pady=(7, 0))
        self.add_mark_button = ttk.Button(mark_buttons, text='標記此刻', command=self.add_mark, width=9)
        self.edit_mark_button = ttk.Button(mark_buttons, text='編輯', command=self.edit_mark, width=5)
        self.delete_mark_button = ttk.Button(mark_buttons, text='刪除', command=self.delete_mark, width=5)
        for button in (self.add_mark_button, self.edit_mark_button, self.delete_mark_button):
            button.pack(side='left', padx=(0, 4))
        ttk.Label(shell, textvariable=self.status, wraplength=860).grid(row=2, column=0, sticky='ew', pady=(9, 0))
        self.window.bind('<Control-s>', lambda _: self.save())
        self.update_buttons()

    @property
    def position(self):
        return self.frame.milliseconds if self.frame else 0

    def resize_title(self, event):
        self.file_label.configure(wraplength=max(230, event.width - 370))

    def update_buttons(self):
        opened = self.doc is not None
        for widget in (self.play_button, self.prev_button, self.next_button, self.add_mark_button):
            widget.configure(state='normal' if opened else 'disabled')
        self.zoom_menu.configure(state='readonly' if opened else 'disabled')
        self.save_button.configure(state='normal' if opened and self.doc.dirty else 'disabled')
        self.revert_button.configure(state='normal' if self.row is not None and any(
            (self.row.index, field) in self.doc.edits for field in FIELDS) else 'disabled')
        for button in (self.edit_mark_button, self.delete_mark_button):
            button.configure(state='normal' if opened and self.selected_mark() else 'disabled')

    def choose_folder(self):
        self.pause()
        folder = filedialog.askdirectory(parent=self.window, title='選擇影片的同名結果資料夾',
            initialdir=self.video.path.parent if self.video else None, mustexist=True)
        if folder:
            self.open_folder(folder)

    def open_folder(self, folder):
        try:
            video, csv_path = result_pair(folder)
        except (OSError, ValueError) as exc:
            messagebox.showerror('無法開啟結果資料夾', str(exc), parent=self.window)
            return False
        return self.open_files(video, csv_path)

    def choose_files(self):
        self.pause()
        video = filedialog.askopenfilename(parent=self.window, title='選擇原始影片', filetypes=[
            ('影片', VIDEO_FILTER), ('所有檔案', '*.*')])
        if not video:
            return
        csv_path = filedialog.askopenfilename(parent=self.window, title='選擇對應的精簡 CSV',
            initialdir=Path(video).parent,
            filetypes=[('CSV', '*.csv')])
        if csv_path:
            self.open_files(video, csv_path)

    def open_files(self, video_path, csv_path):
        self.pause()
        if not self.resolve_changes():
            return False
        video = None
        try:
            document = ReviewDocument(csv_path)
            video = ReviewVideo(video_path)
            frame = video.read_next()
            if not frame:
                raise OSError('影片沒有可解碼的影格。')
            warnings = pairing_warnings(video_path, document, video.duration_ms)
            if warnings and not messagebox.askyesno('請確認影片與 CSV',
                    '\n\n'.join(warnings) + '\n\n要使用這組檔案嗎？', parent=self.window, default='no'):
                video.close()
                return False
        except (OSError, ValueError, cv2.error) as exc:
            if video:
                video.close()
            messagebox.showerror('無法開啟複查', str(exc), parent=self.window)
            return False
        if self.video:
            self.video.close()
        self.doc, self.video = document, video
        self.pending_frame, self.eof = None, False
        self.window_rows, self.row = None, None
        self.zoom_menu.current(0)
        self.file_label.configure(text=f'影片  {video.path.name}\nCSV  {document.path.name}')
        self.status.set('點擊色帶可回到該窗口起點。')
        self.show_frame(frame, refresh=True)
        self.refresh_marks()
        self.update_buttons()
        return True

    def show_frame(self, frame, refresh=False):
        self.frame, self.image = frame, frame.image()
        self.draw_frame()
        self.update_view(center=refresh)
        self.update_cursor()
        self.time_text.configure(text=f'{time_label(self.position, True)} / {time_label(self.video.duration_ms)}')
        self.refresh_rows()

    def draw_frame(self, _event=None):
        self.player.delete('all')
        width, height = self.player.winfo_width(), self.player.winfo_height()
        if self.image is None:
            self.player.create_text(width / 2, height / 2, text='開啟影片與 CSV 以開始複查', fill='#D1E5D9')
            return
        left, top, shown_w, shown_h = preview_rect(self.image.size, (width, height))
        self.photo = ImageTk.PhotoImage(self.image.resize((shown_w, shown_h), Image.Resampling.BILINEAR),
                                        master=self.window)
        self.player.create_image(left, top, image=self.photo, anchor='nw')

    def update_view(self, center=False):
        if self.video is None:
            return
        duration = max(self.video.duration_ms, self.position + 1)
        selected = self.zoom_menu.current()
        span = min(duration, (duration, 300_000, 60_000)[max(0, selected)])
        if center or not self.view[0] <= self.position < self.view[1]:
            start = max(0, min(self.position - span // 3, duration - span))
        else:
            start = max(0, min(self.view[0], duration - span))
        bounds = start, start + span
        if bounds != self.view or center:
            self.view = bounds
            self.draw_timeline()

    def timeline_bounds(self):
        return 132, max(133, self.timeline.winfo_width() - 15)

    def time_to_x(self, milliseconds):
        first, last = self.view
        left, right = self.timeline_bounds()
        return left + (milliseconds - first) * (right - left) / (last - first)

    def draw_timeline(self, _event=None):
        canvas = self.timeline
        canvas.delete('all')
        left, right = self.timeline_bounds()
        for index, title in enumerate(TRACKS):
            y = 32 + index * 25
            canvas.create_text(11, y + 8, text=title, anchor='w', fill=INK)
            canvas.create_rectangle(left, y, right, y + 17, fill='white', outline=BORDER)
        canvas.create_text(11, 117, text='文字標記', anchor='w', fill=INK)
        canvas.create_line(left, 117, right, 117, fill=BORDER)
        if self.doc is None:
            return
        first, last = self.view
        for index in range(5):
            stamp = first + (last - first) * index // 4
            x = self.time_to_x(stamp)
            anchor = 'w' if index == 0 else 'e' if index == 4 else 'center'
            canvas.create_text(x, 16, text=time_label(stamp), anchor=anchor, fill=MUTED)
        for group in self.doc.visible_groups(first, last):
            start = self.time_to_x(max(first, group[0].start_ms))
            end = self.time_to_x(min(last, group[0].end_ms))
            if end <= start:
                continue
            for track, field in enumerate(FIELDS):
                top = 33 + 25 * track
                statuses = sorted({self.doc.value(row, field) for row in group})
                gap = 15 / len(statuses)
                for offset, state in enumerate(statuses):
                    y1 = top + offset * gap
                    fill = ('#E1E7E4', COLORS[track], '#9BABA4')[state]
                    if state == 2:
                        canvas.create_rectangle(start, y1, end, y1 + gap, outline='', fill='#EEF2F0')
                        for stripe in range(int(start - gap), int(end) + 1, 5):
                            x1, x2 = max(start, stripe), min(end, stripe + gap)
                            if x2 > x1:
                                canvas.create_line(x1, y1 + gap - (x1 - stripe),
                                                   x2, y1 + gap - (x2 - stripe), fill=fill)
                    else:
                        canvas.create_rectangle(start, y1, end, y1 + gap, outline='', fill=fill)
        for idx, mark in enumerate(self.doc.bookmarks):
            if first <= mark.milliseconds <= last:
                x = self.time_to_x(mark.milliseconds)
                canvas.create_polygon(x, 110, x + 6, 117, x, 124, x - 6, 117,
                                      fill=MARKER if mark.text.strip() else 'white', outline=MARKER,
                                      tags=('bookmark', f'mark{idx}'))
        self.update_cursor()

    def update_cursor(self):
        self.timeline.delete('cursor')
        if self.video and self.view[0] <= self.position <= self.view[1]:
            x = self.time_to_x(self.position)
            self.timeline.create_line(x, 25, x, 130, width=2, fill=INK, tags='cursor')

    def timeline_click(self, event):
        if self.video is None:
            return
        left, right = self.timeline_bounds()
        if event.x < left or event.x > right:
            return
        first, last = self.view
        target = min(last - 1, first + int((last - first) * (event.x - left) / (right - left)))
        if 108 <= event.y <= 126:
            candidates = [mark for mark in self.doc.bookmarks
                          if first <= mark.milliseconds <= last and abs(event.x - self.time_to_x(mark.milliseconds)) <= 7]
            if candidates:
                mark = min(candidates, key=lambda item: abs(event.x - self.time_to_x(item.milliseconds)))
                self.jump_to(mark.milliseconds)
                self.refresh_marks(mark)
                return
        rows = self.doc.rows_at(target)
        self.jump_to(rows[0].start_ms if rows else target)

    def change_window(self, direction):
        if self.doc is None:
            return
        starts = self.doc.starts
        rows = self.doc.rows_at(self.position)
        start = rows[0].start_ms if rows else self.position
        index = bisect_right(starts, start) if direction > 0 else bisect_left(starts, start) - 1
        if 0 <= index < len(starts) and starts[index] < self.video.duration_ms:
            self.jump_to(starts[index])
        else:
            self.status.set('已沒有下一個窗口。' if direction > 0 else '已沒有上一個窗口。')

    def jump_to(self, milliseconds):
        self.pause()
        try:
            frame = self.video.seek(milliseconds)
        except (OSError, cv2.error) as exc:
            try:
                self.pending_frame = None
                self.video.read_at(self.frame.index)
            except (OSError, cv2.error):
                self.eof = True
            self.status.set(str(exc))
            return False
        self.pending_frame, self.eof = None, False
        self.show_frame(frame, refresh=not self.view[0] <= frame.milliseconds < self.view[1])
        return True

    def pause(self):
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.playing = False
        self.play_button.configure(text='播放')

    def toggle_play(self):
        if self.video is None:
            return
        if self.playing:
            self.pause()
            return
        if (self.eof or self.frame.index >= self.video.frame_count - 1) and not self.jump_to(0):
            return
        self.playing = True
        self.play_button.configure(text='暫停')
        self.play_start = time.monotonic() - self.position / 1000
        self.timer = self.window.after(1, self.queue_next_frame)

    def queue_next_frame(self):
        self.timer = None
        try:
            next_frame = self.pending_frame or self.video.read_next()
        except cv2.error as exc:
            self.pause()
            self.status.set(f'無法繼續解碼影片：{exc}')
            return
        if next_frame is None:
            self.pause()
            self.eof = True
            self.status.set('已到影片結尾。')
            return
        delay = max(1, round((self.play_start + next_frame.milliseconds / 1000 - time.monotonic()) * 1000))
        self.pending_frame = next_frame
        self.timer = self.window.after(delay, self.play_frame)

    def play_frame(self):
        self.timer = None
        if self.playing:
            frame, self.pending_frame = self.pending_frame, None
            self.show_frame(frame)
            if self.playing:
                self.timer = self.window.after(1, self.queue_next_frame)

    def refresh_rows(self):
        rows = tuple(self.doc.rows_at(self.position))
        if rows == self.window_rows:
            if not rows:
                self.row_label.configure(text='此時間沒有 CSV 紀錄。仍可加註記。')
            return
        self.window_rows = rows
        self.row_menu.configure(values=[f'ID {row.target or "未選人"}　代次 {row.generation}' for row in rows],
                                state='readonly' if rows else 'disabled')
        self.row_menu.set('')
        self.row = None
        if not rows:
            self.row_label.configure(text='此時間沒有 CSV 紀錄。仍可加註記。')
        elif len(rows) > 1:
            self.row_label.configure(text=f'{self.range_label(rows[0])}\n同窗有 {len(rows)} 列，請先選 ID／代次。')
        else:
            self.row_menu.current(0)
            self.select_row()
            return
        self.refresh_values()

    def range_label(self, row):
        return f'[{time_label(row.start_ms)}, {time_label(row.end_ms)})'

    def select_row(self, event=None):
        index = self.row_menu.current()
        if index < 0 or index >= len(self.window_rows):
            return
        if event is not None:
            self.pause()
        self.row = self.window_rows[index]
        completeness = '不完整窗口' if self.row.partial else '完整窗口'
        self.row_label.configure(text=f'{self.range_label(self.row)}　{completeness}')
        self.refresh_values()

    def refresh_values(self):
        for field, combo in self.fields.items():
            combo.configure(state='readonly' if self.row else 'disabled')
            if self.row:
                combo.current(self.doc.value(self.row, field))
            else:
                combo.set('')
        self.update_buttons()

    def apply_value(self, field):
        if self.row and self.fields[field].current() >= 0:
            self.pause()
            self.doc.set_value(self.row, field, self.fields[field].current())
            self.draw_timeline()
            self.update_buttons()
            self.status.set('更正已套用到時間軸。按「儲存更正與註記」寫入檔案。' if self.doc.dirty else '分類與註記皆無變更。')

    def revert_row(self):
        if self.row:
            self.doc.revert(self.row)
            self.refresh_values()
            self.draw_timeline()
            self.status.set('已還原這列尚未儲存的更正。')

    def selected_mark(self):
        selection = self.mark_list.curselection()
        return self.mark_order[selection[0]] if selection else None

    def refresh_marks(self, select=None):
        self.mark_order = sorted(self.doc.bookmarks, key=lambda item: item.milliseconds)
        self.mark_list.delete(0, 'end')
        for index, mark in enumerate(self.mark_order):
            summary = ' '.join(mark.text.split()) or '（僅本次）'
            self.mark_list.insert('end', f'{time_label(mark.milliseconds, True)}  {summary}')
            if mark is select:
                self.mark_list.selection_set(index)
                self.mark_list.see(index)
        self.draw_timeline()
        self.update_buttons()

    def jump_mark(self, _event=None):
        mark = self.selected_mark()
        if mark:
            self.jump_to(mark.milliseconds)

    def add_mark(self):
        if self.doc:
            self.pause()
            self.prompt_note(Bookmark(self.position), new=True)

    def edit_mark(self):
        mark = self.selected_mark()
        if mark:
            self.pause()
            self.prompt_note(mark)

    def delete_mark(self):
        mark = self.selected_mark()
        if mark:
            self.doc.bookmarks = [item for item in self.doc.bookmarks if item is not mark]
            self.refresh_marks()

    def prompt_note(self, mark, new=False):
        dialog = tk.Toplevel(self.window)
        dialog.title('時間標記')
        dialog.transient(self.window)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill='both', expand=True)
        ttk.Label(body, text=f'{time_label(mark.milliseconds, True)}　留空只保留在本次複查').pack(anchor='w')
        entry = tk.Text(body, width=47, height=6, wrap='word')
        entry.pack(fill='both', expand=True, pady=8)
        entry.insert('1.0', mark.text)
        entry.focus_set()

        def accept():
            mark.text = entry.get('1.0', 'end-1c')
            if new:
                self.doc.bookmarks.append(mark)
            dialog.destroy()
            self.refresh_marks(mark)

        buttons = ttk.Frame(body)
        buttons.pack(anchor='e')
        ttk.Button(buttons, text='取消', command=dialog.destroy).pack(side='left', padx=6)
        ttk.Button(buttons, text='套用', command=accept).pack(side='left')
        dialog.bind('<Escape>', lambda _: dialog.destroy())
        dialog.bind('<Control-Return>', lambda _: accept())

    def save(self):
        if self.doc is None:
            return True
        self.pause()
        try:
            written = self.doc.save()
        except OSError as exc:
            self.update_buttons()
            messagebox.showerror('儲存未完成', str(exc), parent=self.window)
            return False
        self.status.set('已儲存 ' + '、'.join(path.name for path in written) if written else '沒有需要儲存的變更。')
        self.update_buttons()
        return True

    def resolve_changes(self):
        if not self.doc or not self.doc.dirty:
            return True
        response = messagebox.askyesnocancel('尚有變更', '是否儲存尚未寫入的更正或註記？',
                                              parent=self.window, default='cancel')
        if response is None:
            return False
        return self.save() if response else True

    def request_close(self):
        self.pause()
        if not self.resolve_changes():
            return False
        if self.video:
            self.video.close()
        self.window.destroy()
        return True
