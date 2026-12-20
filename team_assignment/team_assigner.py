# team_assignment/team_assigner.py
import numpy as np
from sklearn.cluster import KMeans
from collections import defaultdict
import cv2
from config import PLAYER_TEAM_COLORS_BGR, UNKNOWN_TEAM_COLOR_BGR

class TeamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        self.kmeans = None
        self.player_color_samples = defaultdict(list)
        self.unique_players = set()
        self.teams_assigned_flag = False
    
    def get_clustering_model(self, image):
        # Cluster image pixels into 2 groups (player vs background)
        image_2d = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=1, random_state=42)
        kmeans.fit(image_2d)
        return kmeans

    def _extract_chest_pixels(self, chest_region):
        # Filter background pixels and select suitable pixels for color clustering
        hsv = cv2.cvtColor(chest_region, cv2.COLOR_BGR2HSV)
        # Remove grass-colored background
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        grass_mask = cv2.inRange(hsv, lower_green, upper_green)
        # Remove white lines
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        combined_mask = grass_mask | white_mask
        filtered_pixels = chest_region[combined_mask == 0]
        # Fallback when too few valid pixels remain
        if len(filtered_pixels) < 50:
            height, width = chest_region.shape[:2]
            center_size = 20
            center = chest_region[height // 2 - center_size // 2:height // 2 + center_size // 2,
                                  width // 2 - center_size // 2:width // 2 + center_size // 2]
            if center.size > 0:
                return center.reshape(-1, 3)
            return chest_region.reshape(-1, 3)
        return filtered_pixels

    def get_player_color(self, frame, bbox):
        # Extract dominant jersey color from player's upper body
        x1, y1, x2, y2 = bbox
        image = frame[int(y1):int(y2), int(x1):int(x2)]
        if image.size == 0:
            return None        
        # Focus on the center area of the body
        height, width = image.shape[:2]
        chest_y1 = int(height * 0.2)
        chest_y2 = int(height * 0.6)
        chest_x1 = int(width * 0.2)
        chest_x2 = int(width * 0.8)
        chest_region = image[chest_y1:chest_y2, chest_x1:chest_x2]
        if chest_region.size == 0:
            return None
        pixels_to_cluster = self._extract_chest_pixels(chest_region)
        # Get the dominant color of the chest area
        kmeans = self.get_clustering_model(pixels_to_cluster)
        labels = kmeans.labels_
        unique, counts = np.unique(labels, return_counts=True)
        dominant_cluster = unique[np.argmax(counts)]
        player_color = kmeans.cluster_centers_[dominant_cluster]
        return player_color

    def collect_color_samples(self, tracks, frames, sample_frames=30):      
        for frame_idx in range(min(sample_frames, len(frames))):
            frame = frames[frame_idx]
            players = tracks["players"][frame_idx]            
            for track_id, player in players.items():
                self.unique_players.add(track_id)
                color = self.get_player_color(frame, player['bbox'])
                if color is not None:
                    self.player_color_samples[track_id].append(color)    
        return self.player_color_samples

    def get_representative_color(self, color_list):
        if not color_list:
            return None
        if len(color_list) == 1:
            return color_list[0]        
        samples = np.array(color_list)        
        # use k-means for finding the most common color cluster
        n_clusters = min(3, len(samples))
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(samples)
        labels = kmeans.labels_
        largest_cluster = np.argmax(np.bincount(labels))
        representative_color = kmeans.cluster_centers_[largest_cluster]
        return representative_color

    def assign_teams(self):
        # cluster players into two teams based on models for jersey colors
        if len(self.player_color_samples) < 2:
            print(f"  Not enough players for clustering. Found {len(self.player_color_samples)}")
            return False        
        player_colors = []
        player_ids = []        
        for track_id, colors in self.player_color_samples.items():
            rep_color = self.get_representative_color(colors)
            if rep_color is not None:
                player_colors.append(rep_color)
                player_ids.append(track_id)        
        if len(player_colors) < 2:
            print("  Not enough players with valid colors")
            return False        
        # multiple k-means for having the best jersey color detection
        best_kmeans = None
        best_inertia = float('inf')
        for _ in range(5):
            kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=None)
            kmeans.fit(player_colors)
            if kmeans.inertia_ < best_inertia:
                best_inertia = kmeans.inertia_
                best_kmeans = kmeans
        self.kmeans = best_kmeans
        self.team_colors[1] = best_kmeans.cluster_centers_[0]
        self.team_colors[2] = best_kmeans.cluster_centers_[1]        
        # assign teams to players
        for i, track_id in enumerate(player_ids):
            team_id = best_kmeans.labels_[i] + 1
            self.player_team_dict[track_id] = team_id
        self.teams_assigned_flag = True
        return True

    def get_player_team(self, track_id, frame=None, bbox=None):
        # get team for a player by track ID. If player not assigned and clustering is done, assign using color.
        # if already assigned, return it
        if track_id in self.player_team_dict:
            return self.player_team_dict[track_id]
        # if clustering is done and we have frame/bbox, assign now
        if self.teams_assigned_flag and frame is not None and bbox is not None:
            # get player color
            player_color = self.get_player_color(frame, bbox)
            if player_color is not None:
                team_id = self.kmeans.predict(player_color.reshape(1, -1))[0] + 1
                self.player_team_dict[track_id] = team_id                
                self.player_color_samples[track_id].append(player_color)
                self.unique_players.add(track_id)                
                return team_id
        # not assigned yet
        return -1
    
    def get_team_color_bgr(self, team_id):
        return PLAYER_TEAM_COLORS_BGR.get(team_id, UNKNOWN_TEAM_COLOR_BGR)