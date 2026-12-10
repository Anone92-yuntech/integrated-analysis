"""Bounded one-frame lookahead with source timestamps captured atomically.

Only this reader may read/get from the capture once reading starts.
The owner seeks and reads static capture properties before constructing it,
and calls close() before releasing the capture. No frame is dropped/reordered.
Optional resizing happens after timestamp capture, within this same worker;
geometry records the actual source/working size and both coordinate scales.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2


class OrderedFrameReader:
    def __init__(self, capture, *, prefetch: bool = True, max_size=None):
        if not isinstance(prefetch, bool):
            raise ValueError('prefetch must be bool')
        if max_size is not None:
            if (not isinstance(max_size, (tuple, list)) or len(max_size) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                           for value in max_size)):
                raise ValueError('max_size must be a positive integer (width,height) pair or None')
            max_size = tuple(max_size)
        self.capture = capture
        self._max_size = max_size
        self._source_size = None
        self._geometry = None
        self._executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-read')
                          if prefetch else None)
        self._pending = None
        self._closed = False

    def _read(self):
        success, frame = self.capture.read()
        timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) if success else None
        if success:
            height, width = frame.shape[:2]
            if width < 1 or height < 1:
                raise ValueError('Decoded frame must have positive dimensions')
            if self._source_size is not None and self._source_size != (width, height):
                raise ValueError('Video dimensions changed; fixed measurement references require a constant resolution')
            scale = (1.0 if self._max_size is None else
                     min(1.0, self._max_size[0]/width, self._max_size[1]/height))
            output_width, output_height = max(1, round(width*scale)), max(1, round(height*scale))
            resized = (output_width, output_height) != (width, height)
            if resized:
                frame = cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
            if self._geometry is None:
                self._source_size = (width, height)
                self._geometry = {
                    'source_size': (width, height),
                    'processing_size': (output_width, output_height),
                    'source_to_processing_scale': (output_width/width, output_height/height),
                    'coordinate_system': 'processing_frame_pixels',
                    'source_mapping': 'source_x=processing_x/scale_x; source_y=processing_y/scale_y',
                    'resize_interpolation': 'INTER_AREA' if resized else 'none',
                    'aspect_policy': 'fit within maximum size; no cropping, padding or upscaling',
                }
        return success, frame, timestamp

    @property
    def geometry(self):
        """Actual decoded geometry; available after the first successful read."""
        return None if self._geometry is None else dict(self._geometry)

    def read(self):
        if self._closed:
            raise RuntimeError('Frame reader is closed')
        if self._executor is None:
            return self._read()
        if self._pending is None:
            self._pending = self._executor.submit(self._read)
        success, frame, timestamp = self._pending.result()
        self._pending = self._executor.submit(self._read) if success else None
        return success, frame, timestamp

    def close(self):
        if not self._closed:
            self._closed = True
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
            self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
