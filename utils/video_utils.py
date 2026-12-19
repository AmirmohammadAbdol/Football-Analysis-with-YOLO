import cv2
from pathlib import Path

def get_center_of_bbox(bbox):
    # Calculate the geometric center of a bounding box
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def get_bbox_width(bbox):
    # Calculate the horizontal width of the bounding box in pixels.
    x1, y1, x2, y2 = bbox
    return x2 - x1

def get_foot_position(bbox):
    # Estimate the object's ground-contact point using the bottom-center of its bounding box.
    # Useful for mapping players onto the 2D tactical pitch.
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int(y2)

def read_video(video_path):
    # Convenience wrapper when only video frames are needed and FPS is irrelevant.
    frames, _ = read_video_with_fps(video_path)
    return frames

def read_video_with_fps(video_path):
    # Open the video file and initialize the video capture object.
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0
    # Retrieve the video's original frame rate (frames per second).
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = []
    try:
        # Read frames sequentially until the video ends or a frame cannot be read.
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        # Release the video resource even if an error occurs during frame reading.
        cap.release()
    return frames, fps

def save_video(frames, output_path, fps=30):
    # Avoid creating an output file when there are no frames to write.
    if not frames:
        return
    # Create the output directory automatically if it does not already exist.
    Path(output_path).parent.mkdir(parents=True, exist_ok=True) 
    # Use the first frame to determine the output video's resolution.
    height, width = frames[0].shape[:2]
    # Configure the MP4 video encoder.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    # Stop if OpenCV fails to initialize the video writer.
    if not out.isOpened():
        return
    try:
        for frame in frames:
            out.write(frame)
    finally:
        out.release()