"""Video-only playback with the same source clock used by compact analysis."""
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
from PIL import Image


@dataclass(frozen=True)
class VideoFrame:
    index: int
    milliseconds: int
    pixels: object

    def image(self, maximum=(1280, 720)):
        height, width = self.pixels.shape[:2]
        scale = min(1, maximum[0] / width, maximum[1] / height)
        image = self.pixels
        if scale < 1:
            image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


class ReviewVideo:
    def __init__(self, path):
        self.path = Path(path)
        self.capture = cv2.VideoCapture(str(self.path))
        self.index = 0
        self.last_ms = None
        try:
            if not self.capture.isOpened():
                raise OSError('無法開啟影片。請確認影片格式及檔案位置。')
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(count) or count < 1:
                raise OSError('無法取得影片總幀數以建立時間軸。請使用可定位的 MP4 或 MOV。')
            self.frame_count = int(count)
            self.duration_ms = max(1, round(self.frame_count * 1000 / self.fps))
        except BaseException:
            self.close()
            raise

    def close(self):
        self.capture.release()

    def read_next(self):
        success, image = self.capture.read()
        if not success:
            return None
        reported = self.capture.get(cv2.CAP_PROP_POS_MSEC)
        if (not math.isfinite(reported) or reported < 0 or
                (self.index > 0 and reported <= 0) or
                (self.last_ms is not None and reported <= self.last_ms)):
            reported = self.index * 1000 / self.fps
        stamp = max(0 if self.last_ms is None else self.last_ms + 1, round(reported))
        frame = VideoFrame(self.index, stamp, image)
        self.index += 1
        self.last_ms = stamp
        return frame

    def read_at(self, index):
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise OSError('影片解碼器無法跳轉至指定影格。')
        position = self.capture.get(cv2.CAP_PROP_POS_FRAMES)
        if not math.isfinite(position) or abs(position - index) >= .5:
            raise OSError('影片解碼器無法確認跳轉位置。')
        self.index, self.last_ms = index, None
        return self.read_next()

    def seek(self, milliseconds):
        """Find the first decoded timestamp at or after the requested time."""
        target = max(0, min(self.duration_ms - 1, milliseconds))
        guess = min(self.frame_count - 1, int(target * self.fps / 1000))
        current = self.read_at(guess)
        if current is None:
            raise OSError('無法解碼指定時間的影格。')
        if guess == 0 and current.milliseconds >= target:
            return current
        low, high = 0, self.frame_count - 1
        if current.milliseconds < target:
            low = guess + 1
            adjacent = self.read_next()
            if adjacent is None or adjacent.milliseconds >= target:
                return adjacent or current
            low = adjacent.index + 1
        else:
            previous = self.read_at(guess - 1)
            if previous is None:
                raise OSError('無法解碼指定時間附近的影格。')
            if previous.milliseconds < target:
                return self.read_at(guess)
            high = previous.index
        while low < high:
            midpoint = (low + high) // 2
            probe = self.read_at(midpoint)
            if probe is None or probe.milliseconds >= target:
                high = midpoint
            else:
                low = midpoint + 1
        frame = self.read_at(min(low, self.frame_count - 1))
        if frame is None:
            raise OSError('無法解碼指定時間的影格。')
        return frame
