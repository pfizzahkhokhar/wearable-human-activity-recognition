"""map sensor sample positions to captured wall clock times"""

from collections import deque
from datetime import datetime, timezone
import math


# format recorded event times in utc
def utc_datetime(seconds):
    """convert unix seconds to a timezone-aware utc datetime"""
    return datetime.fromtimestamp(seconds, tz=timezone.utc)


def utc_iso(seconds):
    return utc_datetime(seconds).isoformat(timespec="microseconds")


def sample_time(window_end, count, index, sampling_hz):
    """find the monotonic time of a sample in the window"""
    if count < 1 or not 0 <= index < count or sampling_hz <= 0:
        raise ValueError("Invalid sample position or sampling rate")
    return window_end - (count - 1 - index) / sampling_hz


# retain reception clock pairs for later sample lookup
class SampleTimeline:
    """use captured clock pairs to preserve sample times across clock adjustments"""

    def __init__(self, maxlen=4000):
        self.anchors = deque(maxlen=maxlen)

    def record(self, monotonic, wall):
        if not math.isfinite(monotonic) or not math.isfinite(wall):
            raise ValueError("Sample clocks must be finite")
        if self.anchors and monotonic < self.anchors[-1][0]:
            raise ValueError("Sample reception order must be monotonic")
        self.anchors.append((monotonic, wall))

    def clear(self):
        self.anchors.clear()

    def wall_time_at(self, monotonic):
        if not self.anchors or not self.anchors[0][0] <= monotonic <= self.anchors[-1][0]:
            raise ValueError("No captured clock history for this sample")
        for captured_mono, captured_wall in reversed(self.anchors):
            if captured_mono <= monotonic:
                return captured_wall + (monotonic - captured_mono)
