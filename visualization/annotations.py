import cv2
import numpy as np

from config import BALL_COLOR_BGR, GOALKEEPER_OVERLAY_COLOR_BGR, REFEREE_COLOR_BGR
from utils.video_utils import get_bbox_width, get_center_of_bbox


def draw_ellipse(frame, bbox, color, track_id=None):
    # Draw a tracking ellipse and optional ID badge beneath a detected entity.
    y2 = int(bbox[3])
    x_center, _ = get_center_of_bbox(bbox)
    width = get_bbox_width(bbox)

    cv2.ellipse(frame, center=(x_center, y2), axes=(int(width * 0.6), int(0.25 * width)), angle=0.0,
                startAngle=-45, endAngle=235, color=color, thickness=1, lineType=cv2.LINE_4)

    rectangle_width = 24
    rectangle_height = 12
    x1_rect = x_center - rectangle_width // 2
    x2_rect = x_center + rectangle_width // 2
    y1_rect = (y2 - rectangle_height // 2) + 10
    y2_rect = (y2 + rectangle_height // 2) + 10

    if track_id is not None:
        cv2.rectangle(frame, (int(x1_rect), int(y1_rect)), (int(x2_rect), int(y2_rect)), color, cv2.FILLED)
        x1_text = x1_rect + 6
        if track_id > 99:
            x1_text -= 5
        cv2.putText(frame, f"{track_id}", (int(x1_text), int(y1_rect + 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1)
    return frame


def draw_triangle(frame, bbox, color=BALL_COLOR_BGR):
    # Draw a marker triangle above a detected object (such as the ball)
    y = int(bbox[1])
    x_center, _ = get_center_of_bbox(bbox)
    triangle_points = np.array(
        [
            [x_center, y],
            [x_center - 6, y - 12],
            [x_center + 6, y - 12],
        ]
    )
    cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
    cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 1)
    return frame


def draw_frame_annotations(frame, tracks_at_frame, team_assigner, goalkeeper_color=GOALKEEPER_OVERLAY_COLOR_BGR,
                           referee_color=REFEREE_COLOR_BGR, ball_color=BALL_COLOR_BGR):
    # Draw players, goalkeepers, referees, and the ball onto a single frame
    annotated = frame.copy()
    
    for track_id, player in tracks_at_frame.get("players", {}).items():
        team = team_assigner.get_player_team(track_id, annotated, player["bbox"])
        color = team_assigner.get_team_color_bgr(team)
        annotated = draw_ellipse(annotated, player["bbox"], color, track_id)

    for track_id, goalkeeper in tracks_at_frame.get("goalkeepers", {}).items():
        annotated = draw_ellipse(annotated, goalkeeper["bbox"], goalkeeper_color, track_id)

    for _, referee in tracks_at_frame.get("referees", {}).items():
        annotated = draw_ellipse(annotated, referee["bbox"], referee_color)

    for _, ball in tracks_at_frame.get("ball", {}).items():
        annotated = draw_triangle(annotated, ball["bbox"], ball_color)

    return annotated