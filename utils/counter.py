
class ObjectCounter:
    def __init__(self):
        self.unique_ids = set()
        self.id_to_class = {}

    def update(self, track_ids, class_ids=None, class_names=None):
        for i, tid in enumerate(track_ids):
            track_id = int(tid)
            self.unique_ids.add(track_id)

            if class_ids is not None and class_names is not None:
                class_id = int(class_ids[i])
                class_name = class_names[class_id]
                self.id_to_class[track_id] = class_name

        return len(self.unique_ids)

    def get_class_counts(self):
        counts = {}

        for class_name in self.id_to_class.values():
            counts[class_name] = counts.get(class_name, 0) + 1

        return counts

    def reset(self):
        self.unique_ids.clear()
        self.id_to_class.clear()
