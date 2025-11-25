from collections import deque
import numpy as np

class ContactPointTracker:
    def __init__(self, max_length=100):
        self.contact_points = deque(maxlen=max_length)

    def update(self, new_point):
        if self.is_valid_point(new_point):
            self.contact_points.append(new_point)

    def is_valid_point(self, point):
        return isinstance(point, (list, tuple)) and len(point) == 3

    def get_contact_points(self):
        return np.array(self.contact_points)

    def clear(self):
        self.contact_points.clear()