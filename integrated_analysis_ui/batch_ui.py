"""Queue and monitor background-only video analysis."""
from collections import Counter
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from batch_queue import BackgroundBatch
from video_archive import VIDEO_FILTER


STATES = {'waiting': '待處理', 'running': '處理中', 'complete': '已完成', 'stopped': '已停止', 'error': '失敗'}


class BatchWindow:
    def __init__(self, root, get_thresholds, can_start):
        self.window = tk.Toplevel(root)
        self.window.title('整合行為分析｜批次背景處理')
        self.window.geometry('950x510')
        self.window.minsize(720, 360)
        self.window.protocol('WM_DELETE_WINDOW', self.request_close)
        self.batch = BackgroundBatch()
        self.get_thresholds = get_thresholds
        self.can_start = can_start
        self._closing = False
        self._after_close = None
        self._displayed = {}
        self._folder = None

        panel = ttk.Frame(self.window, padding=16)
        panel.pack(fill='both', expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(panel)
        toolbar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
        self.add_button = ttk.Button(toolbar, text='加入影片', command=self.choose)
        self.folder_button = ttk.Button(toolbar, text='加入資料夾', command=self.choose_folder)
        self.retry_button = ttk.Button(toolbar, text='重試未完成', command=self.choose_retry)
        self.start_button = ttk.Button(toolbar, text='開始批次', command=self.start)
        self.stop_button = ttk.Button(toolbar, text='停止批次', command=self.batch.stop)
        self.remove_button = ttk.Button(toolbar, text='移除待處理影片', command=self.remove)
        for button in (self.folder_button, self.add_button, self.retry_button, self.start_button,
                       self.stop_button, self.remove_button):
            button.pack(side='left', padx=(0, 8))

        self.table = ttk.Treeview(panel, columns=('name', 'state', 'progress', 'outcome'),
                                  show='headings', selectmode='browse')
        for column, title, width, stretch in (
            ('name', '影片', 370, True),
            ('state', '狀態', 90, False),
            ('progress', '進度', 90, False),
            ('outcome', '整體判斷（動機／壓力）', 225, True),
        ):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, minwidth=width if not stretch else 165,
                              stretch=stretch, anchor='w')
        self.table.grid(row=1, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(panel, orient='vertical', command=self.table.yview)
        scroll.grid(row=1, column=1, sticky='ns')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.tag_configure('error', foreground='#B44337')
        self.table.tag_configure('complete', foreground='#146B55')
        self.table.bind('<<TreeviewSelect>>', lambda _event: self.refresh_details())

        footer = ttk.Frame(panel)
        footer.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(10, 0))
        self.count_label = ttk.Label(footer)
        self.count_label.pack(side='left')
        self.open_button = ttk.Button(footer, text='開啟影片資料夾', command=self.open_output_folder)
        self.open_button.pack(side='right')
        self.load_label = ttk.Label(panel, justify='left', wraplength=680)
        self.load_label.grid(row=3, column=0, columnspan=2, sticky='w', pady=(7, 0))
        self.detail = ttk.Label(panel, justify='left', wraplength=680)
        self.detail.grid(row=4, column=0, columnspan=2, sticky='w', pady=(7, 0))
        self.refresh()
        self._timer = self.window.after(120, self.poll)

    def choose(self):
        paths = filedialog.askopenfilenames(parent=self.window, title='加入待處理影片',
            initialdir=self._folder, filetypes=[
                ('影片', VIDEO_FILTER), ('所有檔案', '*.*')])
        if paths:
            self._folder = str(Path(paths[0]).parent)
            self.add_jobs(self.batch.add, paths)

    def choose_folder(self):
        folder = filedialog.askdirectory(parent=self.window, title='選擇存放待處理影片的資料夾',
                                         initialdir=self._folder, mustexist=True)
        if folder:
            self._folder = folder
            self.add_jobs(self.batch.add_folder, folder)

    def choose_retry(self):
        folder = filedialog.askdirectory(parent=self.window, title='選擇未完成的同名影片資料夾',
                                         initialdir=self._folder, mustexist=True)
        if folder:
            self.add_jobs(self.batch.retry, folder)

    def add_jobs(self, enqueue, value):
        if self._closing:
            return
        try:
            added = enqueue(value)
        except (OSError, ValueError) as exc:
            messagebox.showerror('無法加入影片', str(exc), parent=self.window)
            return
        self.refresh()
        if added:
            selected = str(added[0])
            self.table.selection_set(selected)
            self.table.see(selected)
            self.refresh_details()
        else:
            messagebox.showinfo('影片已在清單中', '沒有新增影片。', parent=self.window)

    def start(self):
        if not self._closing and self.can_start():
            self.batch.start(thresholds=self.get_thresholds())
        self.refresh()

    def selected(self):
        selected = self.table.selection()
        return self.batch.jobs.get(int(selected[0])) if selected else None

    def remove(self):
        selection = self.table.selection()
        if selection and self.batch.remove(int(selection[0])):
            self.refresh()

    def open_output_folder(self):
        job = self.selected()
        if job and job.video_path:
            try:
                os.startfile(str(job.video_path.parent))
            except OSError as exc:
                messagebox.showerror('無法開啟資料夾', str(exc), parent=self.window)

    def poll(self):
        self.batch.poll()
        if self._closing and not self.batch.active:
            self.window.destroy()
            if self._after_close is not None:
                self._after_close()
            return
        self.refresh()
        self._timer = self.window.after(120, self.poll)

    def refresh(self):
        counts = Counter()
        for key in self._displayed.keys() - self.batch.jobs.keys():
            self.table.delete(str(key))
            del self._displayed[key]
        for key, job in self.batch.jobs.items():
            counts[job.state] += 1
            count = job.progress.get('processed_frames', 0)
            total = job.progress.get('total_frames', 0)
            if job.state == 'complete':
                progress = '100%'
            elif total:
                progress = f'{min(99, 100 * count // total)}%'
            elif count:
                progress = f'{count} 幀'
            else:
                progress = '—'
            judgment = ' ／ '.join(job.judgments) if job.judgments else ''
            values = (job.path.name, STATES[job.state], progress, judgment)
            if key not in self._displayed:
                self.table.insert('', 'end', iid=str(key), values=values, tags=(job.state,))
            elif self._displayed[key] != values:
                self.table.item(str(key), values=values, tags=(job.state,))
            self._displayed[key] = values
        remaining = f'同時處理 {len(self.batch.active)}/{self.batch.limit}　待處理 {counts["waiting"]}　已完成 {counts["complete"]}'
        if counts['error']:
            remaining += f'　失敗 {counts["error"]}'
        if counts['stopped']:
            remaining += f'　已停止 {counts["stopped"]}'
        self.count_label.configure(text=remaining)
        readings = self.batch.host_load.readings()
        load = '　'.join(f'{name} {value:.1f}%' if value is not None else f'{name} —' for name, value in readings)
        if self.batch.locked_by:
            cause = '、'.join(f'{name} {value:.1f}%' for name, value in self.batch.locked_by)
            load += f'\n本批上限鎖定為 {self.batch.limit} 路（{cause} 超過 90%）'
        elif self.batch.running:
            missing = '、'.join(name for name, value in readings if value is None)
            status = f'等待 {missing} 讀值' if missing else '每 10 秒評估加 1 路'
            load += f'　｜　{status}'
        self.load_label.configure(text=load)
        for button in (self.add_button, self.folder_button, self.retry_button):
            button.configure(state='disabled' if self._closing else 'normal')
        self.start_button.configure(state='normal' if not self._closing and self.can_start() and not self.batch.active
                                    and self.batch.pending else 'disabled')
        self.stop_button.configure(state='normal' if self.batch.running and self.batch.active else 'disabled')
        self.refresh_details()

    def refresh_details(self):
        job = self.selected()
        self.remove_button.configure(state='normal' if job and job.state == 'waiting'
                                     and not self._closing else 'disabled')
        self.open_button.configure(state='normal' if job and job.video_path else 'disabled')
        detail = '加入存放影片的資料夾，或個別選取影片。'
        if job:
            if job.video_path:
                detail = f'影片位置　{job.video_path}'
            else:
                detail = f'來源　{job.path}\n預計位置　{job.planned_path}'
            if job.message:
                detail += '\n' + job.message
            if job.output:
                detail += f'\nCSV　{job.output}'
            if job.summary:
                detail += f'\n摘要 TXT　{job.summary}'
        self.detail.configure(text=detail)

    def request_close(self, *, after_close=None):
        """Return True after closing immediately, or invoke callback after workers stop."""
        if self._closing:
            if after_close is not None:
                self._after_close = after_close
            return False
        if (self.batch.active or self.batch.pending) and not messagebox.askyesno(
                '關閉批次處理', '關閉會停止處理中的影片，並清除待處理清單。要關閉嗎？',
                default='no', parent=self.window):
            return False
        if self.batch.active:
            self._closing = True
            self._after_close = after_close
            self.batch.stop()
            self.refresh()
            return False
        self.window.after_cancel(self._timer)
        self.window.destroy()
        return True
