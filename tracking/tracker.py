# tracking/tracker.py
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv
import pickle
import os
import sys
sys.path.append('..')
from utils.video_utils import get_center_of_bbox, get_bbox_width, get_foot_position

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        self.id_persistence = {}
        self.next_persistent_id = 1
        self.track_class_cache = {}  # cache class for each persistent ID
        self.track_position_history = {}  # store position history for ID recovery
    
    def detect_frames(self, frames, batch_size=20, conf_threshold=0.6):
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size], conf=conf_threshold)
            detections += detections_batch
        return detections
    
    def get_object_tracks(self, frames):        
        detections = self.detect_frames(frames)
        tracks = {
            "players": [],
            "referees": [],
            "goalkeepers": [],
            "ball": []
        }
        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}
            detection_supervision = sv.Detections.from_ultralytics(detection)
            # Track Objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)
            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["goalkeepers"].append({})
            tracks["ball"].append({})
            # process tracked objects (PLAYERS, GK, REF only - NO BALL)
            if detection_with_tracks is not None and len(detection_with_tracks) > 0:
                for frame_detection in detection_with_tracks:
                    bbox = frame_detection[0].tolist()
                    cls_id = frame_detection[3]
                    track_id = frame_detection[4]
                    # skip ball in tracking (ball is without ID)
                    if cls_id == cls_names_inv.get('ball', 0):
                        continue                    
                    # map to persistent ID
                    persistent_id = self.get_persistent_id(track_id, frame_num, bbox, cls_id, cls_names_inv)                   
                    # cache the class for persistent ID only in first detection of ID
                    if persistent_id not in self.track_class_cache:
                        if cls_id == cls_names_inv.get('goalkeeper', 1):
                            self.track_class_cache[persistent_id] = 'goalkeeper'
                        elif cls_id == cls_names_inv.get('player', 2):
                            self.track_class_cache[persistent_id] = 'player'
                        elif cls_id == cls_names_inv.get('referee', 3):
                            self.track_class_cache[persistent_id] = 'referee'                    
                    cached_class = self.track_class_cache.get(persistent_id, 'player')
                    
                    if cached_class == 'player':
                        tracks["players"][frame_num][persistent_id] = {"bbox": bbox, "original_id": track_id}
                    elif cached_class == 'goalkeeper':
                        tracks["goalkeepers"][frame_num][persistent_id] = {"bbox": bbox, "original_id": track_id}
                    elif cached_class == 'referee':
                        tracks["referees"][frame_num][persistent_id] = {"bbox": bbox, "original_id": track_id}
            
            # process ball separately no tracking because of bad tracking problems. use detection
            if detection_supervision is not None and len(detection_supervision) > 0:
                for frame_detection in detection_supervision:
                    bbox = frame_detection[0].tolist()
                    cls_id = frame_detection[3]                    
                    if cls_id == cls_names_inv.get('ball', 0):
                        # ball has no track ID, always use 1
                        tracks["ball"][frame_num][1] = {"bbox": bbox}        
        # add positions to tracks
        tracks = self.add_positions_to_tracks(tracks)
        # interpolate ball positions for missing detections
        tracks["ball"] = self.interpolate_ball_positions(tracks["ball"])
        return tracks
    
    def get_persistent_id(self, original_id, frame_num, bbox, cls_id, cls_names_inv):
        # mapping ByteTrack's temporary IDs to persistent IDs
        # If we've seen this original_id before, use its persistent ID
        if original_id in self.id_persistence:
            return self.id_persistence[original_id]['persistent_id']        
        # check if this player was recently lost and reappeared
        position = get_foot_position(bbox)        
        # look for close positions in previous frames (within 50 pixels)
        for old_id, old_info in list(self.id_persistence.items()):
            if old_info.get('last_frame', 0) > frame_num - 30:
                old_pos = old_info.get('last_position')
                if old_pos:
                    dist = np.sqrt((old_pos[0] - position[0])**2 + (old_pos[1] - position[1])**2)
                    if dist < 50:
                        # reuse old persistent ID
                        self.id_persistence[original_id] = {
                            'persistent_id': old_info['persistent_id'],
                            'last_frame': frame_num,
                            'last_position': position
                        }
                        return old_info['persistent_id']
        
        persistent_id = self.next_persistent_id
        self.next_persistent_id += 1        
        self.id_persistence[original_id] = {
            'persistent_id': persistent_id,
            'last_frame': frame_num,
            'last_position': position
        }        
        return persistent_id
    
    def add_positions_to_tracks(self, tracks):
        # add foot positions to players and center positions to ball
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']
                    if object == 'ball':
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object][frame_num][track_id]['position'] = position
        return tracks
    
    def interpolate_ball_positions(self, ball_positions):
        # for missing ball positions in frames
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])        
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()        
        ball_positions = []
        for bbox in df_ball_positions.to_numpy().tolist():
            position = get_center_of_bbox(bbox)
            ball_positions.append({
                1: {
                    "bbox": bbox,
                    "position": position
                }
            })
        return ball_positions
    
    def draw_ellipse(self, frame, bbox, color, track_id=None):
        # draw ellipse under player's feet
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)        
        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width * 0.6), int(0.25 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=1,
            lineType=cv2.LINE_4
        )       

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
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 9)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1
            )        
        return frame
    
    def draw_triangle(self, frame, bbox, color):
        # draw triangle for ball
        y = int(bbox[1])
        x_center, _ = get_center_of_bbox(bbox)        
        triangle_points = np.array([
            [x_center, y],
            [x_center - 6, y - 12],
            [x_center + 6, y - 12],
        ])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 1)        
        return frame
    
    def draw_annotations_with_teams(self, video_frames, tracks, team_assigner):
        output_video_frames = []       
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()           
            player_dict = tracks["players"][frame_num]
            goalkeeper_dict = tracks["goalkeepers"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]            
            for track_id, goalkeeper in goalkeeper_dict.items():
                color = (0, 0, 0)
                frame = self.draw_ellipse(frame, goalkeeper["bbox"], color, track_id)            
            for track_id, player in player_dict.items():
                team = team_assigner.get_player_team(track_id, frame, player['bbox'])
                if team == 2:
                    color = (154, 252, 157)
                elif team == 1:
                    color = (255, 255, 255)
                else:
                    color = (128, 128, 128)
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)
            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))
            for _, ball in ball_dict.items():
                frame = self.draw_triangle(frame, ball["bbox"], (0, 255, 0))            
            output_video_frames.append(frame)
        
        return output_video_frames