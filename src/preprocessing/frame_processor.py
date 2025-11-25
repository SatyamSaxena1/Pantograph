def process_frame(frame, target_size=(640, 480)):
    """
    Process a single video frame by resizing and normalizing it.

    Parameters:
    - frame: The input video frame to be processed.
    - target_size: The desired size for the output frame.

    Returns:
    - processed_frame: The resized and normalized frame.
    """
    import cv2
    import numpy as np

    # Resize the frame
    resized_frame = cv2.resize(frame, target_size)

    # Normalize the frame
    normalized_frame = resized_frame / 255.0

    return normalized_frame

def batch_process_frames(frames, target_size=(640, 480)):
    """
    Process a batch of video frames.

    Parameters:
    - frames: A list of video frames to be processed.
    - target_size: The desired size for the output frames.

    Returns:
    - processed_frames: A list of processed frames.
    """
    return [process_frame(frame, target_size) for frame in frames]