"""Video-level judgments derived from the existing five-second window labels."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


SETTINGS_PATH = Path(__file__).resolve().with_name('admin_settings.json')


def percentage(value):
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise ValueError('門檻須為 0 至 100 的數字，可輸入兩位小數。') from exc
    if (not number.is_finite() or not 0 <= number <= 100
            or number != number.quantize(Decimal('0.01'))):
        raise ValueError('門檻須為 0 至 100 的數字，可輸入兩位小數。')
    return number.quantize(Decimal('0.01'))


@dataclass(frozen=True)
class Thresholds:
    motivation: Decimal = Decimal('60')
    stress: Decimal = Decimal('10')

    @classmethod
    def from_values(cls, motivation, stress):
        return cls(percentage(motivation), percentage(stress))

    @classmethod
    def load(cls, path=SETTINGS_PATH):
        try:
            settings = json.loads(path.read_text(encoding='utf-8'))
            return cls.from_values(settings['motivation_percent'], settings['stress_percent'])
        except (OSError, ValueError, KeyError, TypeError):
            return cls()

    def save(self, path=SETTINGS_PATH):
        pending = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                    prefix='.admin-settings-', suffix='.tmp', delete=False) as file:
                pending = Path(file.name)
                json.dump({'motivation_percent': str(self.motivation), 'stress_percent': str(self.stress)},
                          file, indent=2)
                file.write('\n')
            pending.replace(path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


@dataclass
class WindowTotals:
    windows: int = 0
    toy_windows: int = 0
    negative_windows: int = 0
    toy_known_windows: int = 0
    negative_known_windows: int = 0

    def add_window(self, rows):
        """Rows emitted together share the same time window, even after a reselection."""
        if rows:
            self.windows += 1
            self.toy_windows += any(row['toy_interaction'] == 1 for row in rows)
            self.negative_windows += any(row['negative_action'] == 1 for row in rows)
            self.toy_known_windows += any(row['toy_interaction'] != 2 for row in rows)
            self.negative_known_windows += any(row['negative_action'] != 2 for row in rows)

    def judgments(self, thresholds):
        def result(count, known, limit, high_label):
            if not known:
                return '無法判斷'
            return high_label if count * 100 >= self.windows * limit else '未達門檻'

        return (
            result(self.toy_windows, self.toy_known_windows, thresholds.motivation, '高動機'),
            result(self.negative_windows, self.negative_known_windows, thresholds.stress, '壓力高'),
        )
