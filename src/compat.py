"""Vá lỗi tương thích, tự chạy khi import gói src.

Python 3.12.0 chưa có RLock._recursion_count(), nhưng thư viện multiprocess (do
datasets/ragas kéo theo) lại gọi hàm này khi chương trình thoát, gây lỗi
"AttributeError: '_thread.RLock' object has no attribute '_recursion_count'".
Bản vá thay khoá của ResourceTracker bằng một RLock có đếm số lần giữ khoá.
Trên Python mới hơn đã có sẵn hàm này nên bản vá không làm gì.
"""

import threading


class CountedRLock:
    """RLock kèm _recursion_count(), giống RLock của Python mới."""

    def __init__(self):
        self._lock = threading.RLock()
        self._owner = None
        self._count = 0

    def acquire(self, blocking=True, timeout=-1):
        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
            self._owner = threading.get_ident()
            self._count += 1
        return acquired

    def release(self):
        self._count -= 1
        if self._count == 0:
            self._owner = None
        self._lock.release()

    def _recursion_count(self):
        return self._count if self._owner == threading.get_ident() else 0

    def _at_fork_reinit(self):
        self._lock = threading.RLock()
        self._owner, self._count = None, 0

    def __enter__(self):
        self.acquire()
        return True

    def __exit__(self, *exc):
        self.release()


def patch_multiprocess_resource_tracker(force: bool = False) -> bool:
    if hasattr(threading.RLock(), "_recursion_count") and not force:
        return False
    try:
        from multiprocess import resource_tracker
    except ImportError:
        return False

    tracker_class = resource_tracker.ResourceTracker
    if getattr(tracker_class, "_patched_lock", False):
        return True
    original_init = tracker_class.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._lock = CountedRLock()

    tracker_class.__init__ = __init__
    tracker_class._patched_lock = True
    resource_tracker._resource_tracker._lock = CountedRLock()  # đối tượng đã tạo sẵn
    return True


patch_multiprocess_resource_tracker()
