# transformation/transformer.py
import cv2
import numpy as np
from ultralytics import YOLO
import sys
sys.path.append('..')

class ViewTransformer:
    def __init__(self, pitch_model_path):
        self.model = YOLO(pitch_model_path)
        self.homography_matrix = None
        self.pitch_keypoints_3d = self.get_pitch_real_world_points()
    
    def get_pitch_real_world_points(self):
        """Define real-world coordinates for your keypoint IDs"""
        real_world_pts = {
            # Corners
            0: (0, 0),           # Top-Left corner
            24: (105, 0),        # Top-Right corner
            5: (0, 68),          # bottom left
            29: (105, 68),       # bottom right
            
            #left side
            1:(0,13.6),
            2:(0,27.2),
            3:(0, 40.8),
            4:(0, 54.4),
            6:(7.5, 27.2),
            7:(7.5, 40.8),
            8:(12.5,34),
            9:(17.5, 13.6),
            10:(17.5, 27.2),
            11:(17.5, 40.8),
            12:(17.5, 54.4),
            #right side
            17:(87.5, 13.6),
            18:(87.5, 27.2),
            19:(87.5, 40.8),
            20:(87.5, 54.4),
            21:(92.5, 34),
            22:(97.5, 27.2),
            23:(97.5, 40.8),
            25:(105,13.6),
            26:(105, 27.2),
            27:(105, 40.8),
            28:(105, 54.4),

            #center
            13:(52.5,0),
            14:(52.5, 23),
            15:(52.5, 46),
            16:(52.5, 68),
            30:(40, 34.5),
            31:(65, 34.5),
        }
        return real_world_pts
    
    def detect_pitch_keypoints(self, frame):
        results = self.model(frame, conf=0.3)[0]
        if results.keypoints is None:
            return None, None
        keypoints = results.keypoints.xy[0].cpu().numpy()
        if results.keypoints.conf is not None:
            confidences = results.keypoints.conf[0].cpu().numpy()
        else:
            confidences = np.ones(len(keypoints))
        return keypoints, confidences
    
    def get_homography_from_frame(self, frame):
        img_keypoints, confidences = self.detect_pitch_keypoints(frame)
        if img_keypoints is None:
            print("No keypoints detected!")
            return False
        src_points = []
        dst_points = []
        used_ids = []
        reliable_ids = [0, 5, 24, 29,  # Corners
                        8, 21,          # Center of penalty spots
                        13, 14, 15, 16, # Center line
                        30, 31,         # Middle circles
                        9, 10, 11, 12, 17, 18, 19, 20]  # Penalty box points
                
        for kp_id in reliable_ids:
            if kp_id < len(img_keypoints):
                x, y = img_keypoints[kp_id]
                conf = confidences[kp_id] if confidences is not None else 1.0
                
                if x > 0 and y > 0 and conf > 0.3:
                    if kp_id in self.pitch_keypoints_3d:
                        src_points.append([x, y])
                        dst_points.append(self.pitch_keypoints_3d[kp_id])
                        used_ids.append(kp_id)
        
        if len(src_points) < 4:
            return False
        
        self.homography_matrix, mask = cv2.findHomography(
            np.array(src_points, dtype=np.float32),
            np.array(dst_points, dtype=np.float32),
            cv2.RANSAC,
            3.0
        )
           
        return True


    def transform_point(self, point):
        if self.homography_matrix is None:
            return None
        point_2d = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point_2d, self.homography_matrix)
        if transformed is not None and len(transformed[0]) > 0:
            return transformed[0][0]
        return None
    
    def add_transformed_positions_to_tracks(self, tracks, video_frames):
        last_valid_homography = None
        transformed_players = 0
        transformed_gks = 0
        transformed_ball = 0
        for frame_num in range(len(tracks["players"])):
            frame = video_frames[frame_num]
            success = self.get_homography_from_frame(frame)
            if success:
                last_valid_homography = self.homography_matrix.copy()
            elif last_valid_homography is not None:
                self.homography_matrix = last_valid_homography
            else:
                continue
                
            for player_id, player in tracks["players"][frame_num].items():
                if 'position' in player and player['position'] is not None:
                    pitch_pos = self.transform_point(player['position'])
                    if pitch_pos is not None:
                        tracks["players"][frame_num][player_id]['pitch_position'] = pitch_pos
                        transformed_players += 1            
            for gk_id, goalkeeper in tracks["goalkeepers"][frame_num].items():
                if 'position' in goalkeeper and goalkeeper['position'] is not None:
                    pitch_pos = self.transform_point(goalkeeper['position'])
                    if pitch_pos is not None:
                        tracks["goalkeepers"][frame_num][gk_id]['pitch_position'] = pitch_pos
                        transformed_gks += 1            
            for ball_id, ball in tracks["ball"][frame_num].items():
                if 'position' in ball and ball['position'] is not None:
                    pitch_pos = self.transform_point(ball['position'])
                    if pitch_pos is not None:
                        tracks["ball"][frame_num][ball_id]['pitch_position'] = pitch_pos
                        transformed_ball += 1                    
        return tracks