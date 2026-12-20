import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv

from utils.video_utils import get_center_of_bbox, get_foot_position
from config import DETECTION_BATCH_SIZE, DETECTION_CONF_THRESHOLD

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        self.id_persistence = {}
        self.next_persistent_id = 1
        self.track_class_cache = {}  # cache class for each persistent ID
    
    def detect_frames(self, frames, batch_size=DETECTION_BATCH_SIZE, conf_threshold=DETECTION_CONF_THRESHOLD):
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
            position = get_foot_position(bbox)
            self.id_persistence[original_id]['last_frame'] = frame_num
            self.id_persistence[original_id]['last_position'] = position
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
        for object_name, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']
                    if object_name == 'ball':
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object_name][frame_num][track_id]['position'] = position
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
                1: {"bbox": bbox, "position": position}
            })
        return ball_positions