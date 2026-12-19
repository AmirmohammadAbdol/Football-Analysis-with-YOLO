import cv2
import numpy as np
from utils.video_utils import read_video, save_video
from tracking.tracker import Tracker
from team_assignment.team_assigner import TeamAssigner
from transformation.transformer import ViewTransformer
from visualization.renderer import PitchRenderer

def main():
    # define model, input_vid, output_vid paths
    VIDEO_PATH = "data/input_game.mp4"
    MODEL_PATH = "models/player_detection.pt"
    PITCH_MODEL_PATH = "models/pitch_model.pt"
    OUTPUT_PATH = "data/final_output.mp4"
    
    # 1- read vid_frames
    print("\n[1/6] Reading video frames...")
    video_frames = read_video(VIDEO_PATH)
    print(f"Read {len(video_frames)} frames")
    
    # 2- track players, gk, ref, ball objects
    print("\n[2/6] Running detection and tracking...")
    tracker = Tracker(MODEL_PATH)
    tracks = tracker.get_object_tracks(video_frames)

    # 3- assign team to players via TeamAssigner
    print("\n[3/6] Assigning player teams...")
    team_assigner = TeamAssigner()
    team_assigner.collect_color_samples(tracks, video_frames, sample_frames=40)
    team_assigner.assign_teams()
    
    # 4- pitch detection and homography for tactical_view
    print("\n[4/6] Detecting pitch and calculating homography...")
    view_transformer = ViewTransformer(PITCH_MODEL_PATH)
    
    # 5- transform positions to pitch coordinates
    print("\n[5/6] Transforming positions to pitch coordinates...")
    tracks = view_transformer.add_transformed_positions_to_tracks(tracks, video_frames)

    # 6- create final output video with tactical overlay
    print("\n[6/6] Creating final output video with tactical overlay...")
    pitch_renderer = PitchRenderer(scale=5)

    overlay_width = int(105 * 5)
    overlay_height = int(68 * 5)
    overlay_margin = 20

    output_frames = []

    for frame_num, frame in enumerate(video_frames):
        frame = frame.copy()
        player_dict = tracks["players"][frame_num]
        goalkeeper_dict = tracks["goalkeepers"][frame_num]
        ball_dict = tracks["ball"][frame_num]
        referee_dict = tracks["referees"][frame_num]
        
        # draw players with team colors
        for track_id, player in player_dict.items():
            team = team_assigner.get_player_team(track_id, frame, player['bbox'])
            if team == 2:
                color = (154, 252, 157)  # green
            elif team == 1:
                color = (255, 255, 255)  # white
            else:
                color = (128, 128, 128)  # gray-unknown
            tracker.draw_ellipse(frame, player["bbox"], color, track_id)
        
        # draw gks tracker (cyan)
        for track_id, goalkeeper in goalkeeper_dict.items():
            tracker.draw_ellipse(frame, goalkeeper["bbox"], (255, 255, 0), track_id)
        # draw refs tracker (yellow)
        for _, referee in referee_dict.items():
            tracker.draw_ellipse(frame, referee["bbox"], (0, 255, 255))
        # draw ball tracker (green triangle)
        for _, ball in ball_dict.items():
            tracker.draw_triangle(frame, ball["bbox"], (0, 255, 0))
        
        # tactical view overlay creation
        tactical_view = pitch_renderer.create_overlay(tracks, frame_num, team_assigner)
        overlay_bg = np.zeros((overlay_height + 10, overlay_width + 10, 3), dtype=np.uint8)
        overlay_bg[:] = (0, 80, 0)
        # position of the tactical view on the final video
        x_offset = frame.shape[1] - overlay_width - overlay_margin
        y_offset = frame.shape[0] - overlay_height - overlay_margin
        # transparency
        alpha = 0.5
        roi = frame[y_offset:y_offset+overlay_height+10, x_offset:x_offset+overlay_width+10]
        overlay_bg_resized = cv2.resize(overlay_bg, (roi.shape[1], roi.shape[0]))
        blended = cv2.addWeighted(roi, 1 - alpha, overlay_bg_resized, alpha, 0)
        frame[y_offset:y_offset+overlay_height+10, x_offset:x_offset+overlay_width+10] = blended
        
        tactical_resized = cv2.resize(tactical_view, (overlay_width, overlay_height), interpolation=cv2.INTER_NEAREST)

        roi = frame[y_offset+5:y_offset+5+overlay_height, x_offset+5:x_offset+5+overlay_width]
        alpha_tactical = 0.6
        blended_tactical = cv2.addWeighted(roi, 1 - alpha_tactical, tactical_resized, alpha_tactical, 0)
        frame[y_offset+5:y_offset+5+overlay_height, x_offset+5:x_offset+5+overlay_width] = blended_tactical

        output_frames.append(frame)
        
        if frame_num % 100 == 0:
            print(f"  Rendered {frame_num}/{len(video_frames)} frames")
    
    # done! save final video
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    
    save_video(output_frames, OUTPUT_PATH, fps)
    
    print("\n" + "="*60)
    print("✅ COMPLETE! Final output saved to:")
    print(f"   {OUTPUT_PATH}")
    print("="*60)

if __name__ == "__main__":
    main()