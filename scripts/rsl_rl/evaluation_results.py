"""Common CSV output for rigid and articulated grasp-ranking comparisons."""

import csv
import json
from pathlib import Path


RESULT_FIELDS = (
    "object_name", "object_type", "tracked_body_name", "target_set_id", "seed",
    "policy_type", "mode", "pose_idx", "steps", "success_rate",
    "object_to_goal_dist", "object_to_goal_yaw_diff", "keypoint_angle_error_degree",
    "tracked_body_angle_error_degree", "physics_failure_rate", "object_slide_off_rate",
    "object_slide_off_count_by_pose", "object_slide_off_percentage_by_pose", "object_slide_off_rate_by_pose",
)


class EvaluationResults:
    """Save one row per completed rollout, retaining partial-run results."""

    def __init__(self, path: str | None):
        self.path = Path(path).expanduser() if path else None
        self.rows = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write()

    def record(self, **values):
        row = {field: values.get(field, "") for field in RESULT_FIELDS}
        for field, value in row.items():
            if isinstance(value, (list, tuple)):
                row[field] = json.dumps(value)
        self.rows.append(row)
        self._write()

    def _write(self):
        if self.path is not None:
            with self.path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
                writer.writeheader()
                writer.writerows(self.rows)
