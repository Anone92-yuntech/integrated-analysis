"""Load compact analysis results and save user corrections independently of playback."""
from __future__ import annotations

from bisect import bisect_left
import csv
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import uuid4

from status_model import CSV_FIELDS

WINDOW_MS = 5000
FIELDS = ('emotion', 'negative_action', 'toy_interaction')
EXPORT_NAME = re.compile(r'(.+)_\d{8}_\d{6}_[0-9a-f]{6}_results', re.IGNORECASE)
TIME_PATTERN = re.compile(r'([0-9]{2,}):([0-5][0-9]):([0-5][0-9])\.([0-9]{3})')
NOTES_HEADER = '影片時間\t文字註記（JSON 字串格式）'
BOM = b'\xef\xbb\xbf'


def time_label(milliseconds, precise=False):
    seconds, millis = divmod(max(0, milliseconds), 1000)
    base = f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'
    return f'{base}.{millis:03d}' if precise else base


def optional_bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def atomic_write(path, content, expected, backup=False):
    """Stage in the same directory and refuse to overwrite externally changed data."""
    staged_path = None
    backup_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.review-', suffix='.tmp', delete=False) as staged:
            staged_path = Path(staged.name)
            staged.write(content)
        check_unchanged(path, expected)
        if backup:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_path = path.with_name(f'{path.stem}.backup-{stamp}-{uuid4().hex[:8]}.csv.bak')
            with backup_path.open('xb') as stream:
                stream.write(expected)
            check_unchanged(path, expected)
        staged_path.replace(path)
        return backup_path
    except PermissionError as exc:
        raise OSError(f'無法儲存「{path.name}」。請關閉 Excel 等正在使用該檔的程式，並確認資料夾可寫入。') from exc
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def check_unchanged(path, expected):
    if optional_bytes(path) != expected:
        raise OSError(f'「{path.name}」已被外部變更。請保留目前的更正並核對檔案後再儲存。')


@dataclass(frozen=True)
class ReviewRow:
    index: int
    start_ms: int
    end_ms: int
    target: str
    generation: int
    partial: bool


@dataclass
class Bookmark:
    milliseconds: int
    text: str = ''


class ReviewDocument:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.notes_path = self.path.with_name(f'{self.path.stem}_notes.txt')
        self.csv_bytes = self.path.read_bytes()
        source = self.csv_bytes.decode('utf-8-sig')
        self.line_ending = '\r\n' if '\r\n' in source else '\n'
        try:
            self.records = list(csv.reader(StringIO(source, newline=''), strict=True))
        except csv.Error as exc:
            raise ValueError(f'CSV 內容格式錯誤：{exc}') from exc
        if not self.records:
            raise ValueError('CSV 是空檔，請選擇 UI 匯出的精簡結果。')
        self.header = self.records[0]
        if len(set(self.header)) != len(self.header) or not set(CSV_FIELDS).issubset(self.header):
            raise ValueError('CSV 欄位不符。請選擇 UI 匯出的精簡結果。')
        self.columns = {name: self.header.index(name) for name in CSV_FIELDS}
        self.groups = {}
        self.edits = {}
        seen = set()
        for index, record in enumerate(self.records[1:], 1):
            if not record:
                continue
            try:
                if len(record) != len(self.header):
                    raise ValueError('欄位數不一致')
                start = self.nonnegative_int(record, 'window_start_seconds') * 1000
                end = self.nonnegative_int(record, 'window_end_seconds') * 1000
                target = record[self.columns['target_id']].strip()
                generation = self.nonnegative_int(record, 'selection_generation')
                partial = record[self.columns['partial_window']].strip().lower()
                if start % WINDOW_MS or end - start != WINDOW_MS:
                    raise ValueError('窗口必須以 5 秒對齊')
                if target and (not target.isdecimal() or int(target) < 1):
                    raise ValueError('人物 ID 必須是正整數或留空')
                if partial not in ('0', '1', 'true', 'false'):
                    raise ValueError('不完整窗口欄位無效')
                if any(record[self.columns[field]].strip() not in ('0', '1', '2') for field in FIELDS):
                    raise ValueError('分類值必須是 0、1 或 2')
                key = start, int(target) if target else None, generation
                if key in seen:
                    raise ValueError('同一窗口的 ID／代次重複')
                seen.add(key)
            except ValueError as exc:
                raise ValueError(f'CSV 第 {index + 1} 筆（含表頭）格式錯誤：{exc}') from exc
            self.groups.setdefault(start, []).append(ReviewRow(
                index, start, end, target, generation, partial in ('1', 'true')))
        self.starts = sorted(self.groups)
        self.notes_bytes = optional_bytes(self.notes_path)
        self.bookmarks = self.parse_notes()
        self.saved_notes = self.notes_snapshot()

    def nonnegative_int(self, record, name):
        value = record[self.columns[name]].strip()
        if not value.isdecimal():
            raise ValueError(f'{name} 必須為非負整數')
        return int(value)

    def rows_at(self, milliseconds):
        return self.groups.get(milliseconds // WINDOW_MS * WINDOW_MS, ())

    def visible_groups(self, first, last):
        low = bisect_left(self.starts, first // WINDOW_MS * WINDOW_MS)
        high = bisect_left(self.starts, last)
        return (self.groups[start] for start in self.starts[low:high])

    def original_value(self, row, field):
        return int(self.records[row.index][self.columns[field]])

    def value(self, row, field):
        return self.edits.get((row.index, field), self.original_value(row, field))

    def set_value(self, row, field, value):
        if field not in FIELDS or type(value) is not int or value not in (0, 1, 2):
            raise ValueError('無效的分類')
        key = row.index, field
        if value == self.original_value(row, field):
            self.edits.pop(key, None)
        else:
            self.edits[key] = value

    def revert(self, row):
        for field in FIELDS:
            self.edits.pop((row.index, field), None)

    def parse_notes(self):
        if self.notes_bytes is None:
            return []
        lines = self.notes_bytes.decode('utf-8-sig').rstrip('\r\n').split('\n')
        if not lines or lines[0].rstrip('\r') != NOTES_HEADER:
            raise ValueError(f'「{self.notes_path.name}」不是可讀取的回放註記檔。')
        marks = []
        for line in lines[1:]:
            timestamp, _, content = line.rstrip('\r').partition('\t')
            match = TIME_PATTERN.fullmatch(timestamp)
            if not match:
                raise ValueError(f'「{self.notes_path.name}」包含無效的標記時間。')
            hours, minutes, seconds, millis = map(int, match.groups())
            try:
                note = json.loads(content)
            except ValueError as exc:
                raise ValueError(f'「{self.notes_path.name}」包含無法讀取的標記文字。') from exc
            if not isinstance(note, str) or not note.strip():
                raise ValueError(f'「{self.notes_path.name}」包含無效的標記文字。')
            marks.append(Bookmark(((hours * 60 + minutes) * 60 + seconds) * 1000 + millis, note))
        return marks

    def notes_snapshot(self):
        return tuple(sorted((mark.milliseconds, mark.text) for mark in self.bookmarks if mark.text.strip()))

    @property
    def dirty(self):
        return bool(self.edits) or self.notes_snapshot() != self.saved_notes

    def save(self):
        """Return paths actually saved. A second-file failure keeps those edits pending."""
        written = []
        if self.edits:
            records = [record.copy() for record in self.records]
            for (index, field), value in self.edits.items():
                records[index][self.columns[field]] = str(value)
            stream = StringIO(newline='')
            csv.writer(stream, lineterminator=self.line_ending).writerows(records)
            data = stream.getvalue().encode('utf-8')
            if self.csv_bytes.startswith(BOM):
                data = BOM + data
            atomic_write(self.path, data, self.csv_bytes, backup=True)
            self.records, self.csv_bytes = records, data
            self.edits.clear()
            written.append(self.path)
        snapshot = self.notes_snapshot()
        if snapshot != self.saved_notes:
            notes = [NOTES_HEADER]
            notes.extend(f'{time_label(ms, True)}\t{json.dumps(note, ensure_ascii=False)}' for ms, note in snapshot)
            data = BOM + ('\n'.join(notes) + '\n').encode('utf-8')
            try:
                if snapshot:
                    atomic_write(self.notes_path, data, self.notes_bytes)
                else:
                    check_unchanged(self.notes_path, self.notes_bytes)
                    self.notes_path.unlink()
                    data = None
            except OSError as exc:
                if written:
                    raise OSError(f'CSV 已儲存。註記仍待儲存。{exc}') from exc
                raise
            self.notes_bytes, self.saved_notes = data, snapshot
            written.append(self.notes_path)
        return written


def pairing_warnings(video_path, document, duration_ms):
    warnings = []
    video = Path(video_path)
    if document.path.stem.casefold() != video.stem.casefold():
        match = EXPORT_NAME.fullmatch(document.path.stem)
        if match and match[1].casefold() != video.stem.casefold():
            raise ValueError(f'CSV 的原始影片名稱是「{match[1]}」，目前選擇「{video.name}」。請重新選擇。')
        if not match:
            warnings.append('這份 CSV 的檔名無法自動與影片核對。請確認兩個檔案來自同一次分析。')
    if document.starts and document.starts[-1] >= duration_ms:
        warnings.append('CSV 有窗口超出影片估計片長。請確認選的是原始影片。')
    return warnings
