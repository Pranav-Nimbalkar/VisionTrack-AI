
import time

class FPSCounter:
    def __init__(self):
        self.prev_time = time.time()

    def update(self):
        curr_time = time.time()
        elapsed = curr_time - self.prev_time
        self.prev_time = curr_time

        if elapsed <= 0:
            return 0

        return int(1 / elapsed)
