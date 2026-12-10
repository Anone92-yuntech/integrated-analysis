"""Small, explicit presentation rules; detection thresholds live in the core."""
from dataclasses import dataclass

BODY_FIELDS = ('head_shake', 'both_wave', 'table_rest', 'seat_leave')
ACTION_NAMES = {'head_shake': '搖頭', 'both_wave': '雙手揮動',
                'table_rest': '趴桌', 'seat_leave': '離座'}


@dataclass(frozen=True)
class Indicator:
    text: str
    tone: str
    note: str


def indicators(emotion, playing, statuses):
    expression = {0: Indicator('中性', 'neutral', '目前的表情類別'),
                  1: Indicator('正向', 'good', '目前的表情類別'),
                  2: Indicator('未偵測', 'muted', '等待有效臉部資料')}[emotion]
    states = [statuses.get(name, 'unknown') for name in BODY_FIELDS]
    if 'active' in states:
        negative = Indicator('有', 'alert', '已確認動作觸發')
    elif all(state == 'normal' for state in states):
        negative = Indicator('未觸發', 'good', '四項動作目前皆未觸發')
    elif 'candidate' in states:
        negative = Indicator('確認中', 'pending', '尚未達到動作成立條件')
    elif 'calibrating' in states:
        negative = Indicator('校正中', 'pending', '正在建立動作或座位基準')
    else:
        negative = Indicator('無法判斷', 'muted', '部分動作缺少可靠資料')
    task = (Indicator('進行中', 'good', '目前有手部與玩具接觸') if playing is True else
            Indicator('未接觸', 'neutral', '目前未觸發玩具接觸') if playing is False else
            Indicator('無法判斷', 'muted', '等待有效的目標手部資料'))
    return expression, negative, task


def preview_rect(image_size, canvas_size):
    """Aspect-fit preview; this exact transform also maps manual seat boxes."""
    iw, ih = image_size
    cw, ch = canvas_size
    scale = min(max(1, cw) / iw, max(1, ch) / ih)
    width, height = max(1, round(iw * scale)), max(1, round(ih * scale))
    return (cw - width) // 2, (ch - height) // 2, width, height


def canvas_roi(start, end, image_size, canvas_size, processing_size):
    left, top, width, height = preview_rect(image_size, canvas_size)
    x1, x2 = sorted((start[0], end[0]))
    y1, y2 = sorted((start[1], end[1]))
    if (x1 < left or y1 < top or x2 > left + width or y2 > top + height
            or x2 - x1 < 8 or y2 - y1 < 8):
        return None
    pw, ph = processing_size
    return ((x1 - left) * pw / width, (y1 - top) * ph / height,
            (x2 - left) * pw / width, (y2 - top) * ph / height)


CSV_FIELDS = ('window_start_seconds', 'window_end_seconds', 'target_id',
              'selection_generation', 'emotion', 'negative_action',
              'toy_interaction', 'partial_window')


def compact_row(row):
    """Preserve core 5-second thresholds; 2 marks unassessable body evidence."""
    if any(row[name] == 1 for name in BODY_FIELDS):
        negative = 1
    elif all(row[f'{name}_valid_frames'] > 0 for name in BODY_FIELDS):
        negative = 0
    else:
        negative = 2
    return dict(window_start_seconds=row['window_start_seconds'],
                window_end_seconds=row['window_end_seconds'],
                target_id=row['target_id'], selection_generation=row['selection_generation'],
                emotion=row['emotion'], negative_action=negative,
                toy_interaction=row['toy_interaction'] if row['toy_valid_frames'] else 2,
                partial_window=int(row['Partial_Window']))
