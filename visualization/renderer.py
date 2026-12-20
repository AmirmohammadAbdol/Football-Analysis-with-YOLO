import cv2
import numpy as np
from config import PITCH_HEIGHT_METERS, PITCH_WIDTH_METERS, PITCH_TEAM_COLORS_BGR, UNKNOWN_TEAM_COLOR_BGR

class PitchRenderer:
    # Create and render a top-down football pitch visualization.
    def __init__(self, pitch_width=PITCH_WIDTH_METERS, pitch_height=PITCH_HEIGHT_METERS, scale=12):
        # Initialize pitch dimensions and create the pitch template
        self.pitch_width = pitch_width
        self.pitch_height = pitch_height
        self.scale = scale
        self.pitch_template = self.create_mini_pitch_template()
    
    def create_mini_pitch_template(self):
        # Create a top-down pitch image with standard markings
        img_width = int(self.pitch_width * self.scale)
        img_height = int(self.pitch_height * self.scale)
        
        pitch = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        pitch[:] = (30, 110, 30)  # Dark green
        
        # draw pitch outline
        cv2.rectangle(pitch, (0, 0), (img_width, img_height), (255, 255, 255), 2)
        # draw halfway line
        mid_x = img_width // 2
        cv2.line(pitch, (mid_x, 0), (mid_x, img_height), (255, 255, 255), 2)
        # draw center circle
        center = (mid_x, img_height // 2)
        radius = int(9.15 * self.scale)
        cv2.circle(pitch, center, radius, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        # draw center spot
        cv2.circle(pitch, center, int(0.5 * self.scale), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        # calculate penalty box dimensions
        penalty_depth = int(16.5 * self.scale)
        penalty_width = int(40.3 * self.scale)
        # 6 yard box
        goal_area_depth = int(5.5 * self.scale)
        goal_area_width = int(18.3 * self.scale)
        y_top = (img_height - penalty_width) // 2
        y_bottom = y_top + penalty_width
        ga_y_top = (img_height - goal_area_width) // 2
        ga_y_bottom = ga_y_top + goal_area_width
        # draw penalty areas
        cv2.rectangle(pitch, (0, y_top), (penalty_depth, y_bottom), (255, 255, 255), 2)
        cv2.rectangle(pitch, (img_width - penalty_depth, y_top), (img_width, y_bottom), (255, 255, 255), 2)
        # draw 6 yard box
        cv2.rectangle(pitch, (0, ga_y_top), (goal_area_depth, ga_y_bottom), (255, 255, 255), 2)
        cv2.rectangle(pitch, (img_width - goal_area_depth, ga_y_top), (img_width, ga_y_bottom), (255, 255, 255), 2)
        # draw penalty spots
        center_y = img_height // 2
        left_spot_x = int(11 * self.scale)
        right_spot_x = img_width - int(11 * self.scale)
        cv2.circle(pitch, (left_spot_x, center_y), int(0.5 * self.scale), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(pitch, (right_spot_x, center_y), int(0.5 * self.scale), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        # draw arcs outside penalty area
        arc_radius = int(9.15 * self.scale)
        cv2.ellipse(pitch, (left_spot_x, center_y), (arc_radius, arc_radius), 0, -50, 50, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.ellipse(pitch, (right_spot_x, center_y), (arc_radius, arc_radius), 0, 130, 230, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        # draw corner arcs
        corner_radius = int(2.5 * self.scale)
        cv2.ellipse(pitch, (0, 0), (corner_radius, corner_radius), 0, 0, 90, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.ellipse(pitch, (img_width, 0), (corner_radius, corner_radius), 0, 90, 180, (255, 255, 255), 1,lineType=cv2.LINE_AA)
        cv2.ellipse(pitch, (0, img_height), (corner_radius, corner_radius), 0, 270, 360, (255, 255, 255), 1,lineType=cv2.LINE_AA)
        cv2.ellipse(pitch, (img_width, img_height), (corner_radius, corner_radius), 0, 180, 270, (255, 255, 255), 1,lineType=cv2.LINE_AA)
        return pitch


    def _draw_pitch_marker(self, pitch_img, position, radius, fill_color, border_color):
        if position is None or len(position) < 2:
            return
        x = int(position[0] * self.scale)
        y = int(position[1] * self.scale)
        # Check image boundaries
        if not (0 <= x < pitch_img.shape[1] and 0 <= y < pitch_img.shape[0]):
            return
        cv2.circle(pitch_img, (x, y), radius, fill_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(pitch_img, (x, y), radius, border_color, 1, lineType=cv2.LINE_AA)

    def draw_player_on_pitch(self, pitch_img, position, team_id):
        color = PITCH_TEAM_COLORS_BGR.get(team_id, UNKNOWN_TEAM_COLOR_BGR)
        self._draw_pitch_marker(pitch_img, position, 7, color, (0, 0, 0))

    def draw_goalkeeper_on_pitch(self, pitch_img, position):
        self._draw_pitch_marker(pitch_img, position, 7, (0, 0, 0), (200, 200, 200))

    def draw_ball_on_pitch(self, pitch_img, position):
        self._draw_pitch_marker(pitch_img, position, 4, (255, 255, 255), (0, 0, 0))
    
    def create_overlay(self, tracks, frame_num, team_assigner):
        # Render players, goalkeepers, and the ball on the pitch
        pitch_view = self.pitch_template.copy()
        # Draw goalkeepers
        for goalkeeper in tracks["goalkeepers"][frame_num].values():
            position = goalkeeper.get('pitch_position')
            self.draw_goalkeeper_on_pitch(pitch_view, position)
        # Draw players
        for player_id, player in tracks["players"][frame_num].items():
            position = player.get('pitch_position')
            if position is None:
                continue
            team = team_assigner.get_player_team(player_id)
            self.draw_player_on_pitch(pitch_view, position, team)
        # Draw ball
        for ball in tracks["ball"][frame_num].values():
            position = ball.get('pitch_position')
            self.draw_ball_on_pitch(pitch_view, position)
        return pitch_view