import cv2
import numpy as np

from config import (OVERLAY_MARGIN, OVERLAY_BORDER_PADDING, OVERLAY_BG_COLOR_BGR,
    OVERLAY_BG_ALPHA, OVERLAY_TACTICAL_ALPHA)

def blend_tactical_overlay(frame, tactical_view, overlay_width, overlay_height):
    overlay_margin = OVERLAY_MARGIN
    padding = OVERLAY_BORDER_PADDING
    frame_height, frame_width = frame.shape[:2]
    # Calculate overlay position
    x_offset = frame_width - overlay_width - overlay_margin
    y_offset = frame_height - overlay_height - overlay_margin
    # Ensure the overlay fits inside the frame
    x_offset = max(0, min(x_offset, frame_width - 1))
    y_offset = max(0, min(y_offset, frame_height - 1))
    # Limit overlay dimensions to available space
    available_width = min(overlay_width + 2 * padding,
                          frame_width - x_offset)
    available_height = min(overlay_height + 2 * padding,
                           frame_height - y_offset)

    if available_width <= 0 or available_height <= 0:
        return frame

    # Draw background
    overlay_bg = np.zeros((available_height, available_width, 3), dtype=np.uint8)
    overlay_bg[:] = OVERLAY_BG_COLOR_BGR

    roi = frame[y_offset:y_offset + available_height,
                x_offset:x_offset + available_width]

    blended = cv2.addWeighted(roi, 1 - OVERLAY_BG_ALPHA, overlay_bg, OVERLAY_BG_ALPHA, 0)
    frame[y_offset:y_offset + available_height,
          x_offset:x_offset + available_width] = blended

    # Resize tactical pitch to fit inside the background
    pitch_width = min(overlay_width, available_width - 2 * padding)
    pitch_height = min(overlay_height, available_height - 2 * padding)

    if pitch_width <= 0 or pitch_height <= 0:
        return frame

    tactical_resized = cv2.resize(tactical_view, (pitch_width, pitch_height), interpolation=cv2.INTER_NEAREST)
    # Center pitch inside the background
    pitch_x = x_offset + (available_width - pitch_width) // 2
    pitch_y = y_offset + (available_height - pitch_height) // 2
    roi = frame[pitch_y:pitch_y + pitch_height,
                pitch_x:pitch_x + pitch_width]
    blended_tactical = cv2.addWeighted(roi, 1 - OVERLAY_TACTICAL_ALPHA, tactical_resized, OVERLAY_TACTICAL_ALPHA, 0)
    frame[pitch_y:pitch_y + pitch_height,
          pitch_x:pitch_x + pitch_width] = blended_tactical
    return frame