import numpy as np
from ultralytics.engine.results import Results


def draw_detections(result: Results) -> np.ndarray:
    """Draw detected components on the frame."""

    return result.plot()
