# *** default input and output file paths ***
DEFAULT_VIDEO_PATH = "data/input_game.mp4"
DEFAULT_PLAYER_MODEL_PATH = "models/player_detection.pt"
DEFAULT_PITCH_MODEL_PATH = "models/pitch_model.pt"
DEFAULT_OUTPUT_PATH = "data/final_output.mp4"

# *** detection and computer vision configuration ***
DETECTION_BATCH_SIZE = 20            # Num video frames processed together during detection
DETECTION_CONF_THRESHOLD = 0.6       # Min confidence required to accept a player detection
PITCH_KEYPOINT_CONF_THRESHOLD = 0.3  # Min confidence for accepting detected pitch keypoints
HOMOGRAPHY_RANSAC_THRESHOLD = 3.0    # Max reprojection error (in pixels) for RANSAC inlier selection
DEFAULT_COLOR_SAMPLE_FRAMES = 40     # Num frames sampled for estimating player team colors

# *** Real-world football pitch dimensions in meters ***
PITCH_WIDTH_METERS = 105
PITCH_HEIGHT_METERS = 68

# *** Tactical overlay visualization settings ***
OVERLAY_SCALE = 5                   # Pixels per meter: controls the tactical overlay's resolution.
OVERLAY_BORDER_PADDING = 5          # Padding between the pitch drawing and its border.
OVERLAY_MARGIN = 20                 # Space between the overlay and the edge of the video frame.
OVERLAY_BG_ALPHA = 0.5              # Transparency of the overlay background.
OVERLAY_TACTICAL_ALPHA = 0.6        # Transparency of tactical elements drawn over the video.
OVERLAY_BG_COLOR_BGR = (0, 80, 0)   # Dark green background color in OpenCV's BGR format.


# *** Player team color configuration (BGR format)***
PLAYER_TEAM_COLORS_BGR = {1: (255, 255, 255),  # Team 1: white
                          2: (154, 252, 157)}  # Team 2: light green

UNKNOWN_TEAM_COLOR_BGR = (128, 128, 128)  # gray
GOALKEEPER_OVERLAY_COLOR_BGR = (255, 255, 0)  # cyan
REFEREE_COLOR_BGR = (0, 255, 255)  # yellow
BALL_COLOR_BGR = (0, 255, 0)  # green

# *** Team colors used in the tactical pitch visualization ***
PITCH_TEAM_COLORS_BGR = {1: (255, 255, 255),   # white
                         2: (154, 252, 157)}   # light green