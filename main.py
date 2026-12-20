from utils.video_utils import read_video_with_fps, save_video
from tracking.tracker import Tracker
from team_assignment.team_assigner import TeamAssigner
from transformation.transformer import ViewTransformer
from visualization.renderer import PitchRenderer
from visualization.annotations import draw_frame_annotations
from visualization.overlay import blend_tactical_overlay
from config import (DEFAULT_COLOR_SAMPLE_FRAMES, DEFAULT_OUTPUT_PATH, DEFAULT_PITCH_MODEL_PATH, DEFAULT_PLAYER_MODEL_PATH,
    DEFAULT_VIDEO_PATH, OVERLAY_MARGIN, OVERLAY_SCALE, PITCH_HEIGHT_METERS, PITCH_WIDTH_METERS)

def main():    
    # 1- read vid_frames
    print("\n[1/6] Reading video frames...")
    video_frames, fps = read_video_with_fps(DEFAULT_VIDEO_PATH)
    print(f"Read {len(video_frames)} frames")
    
    # 2- track players, gk, ref, ball objects
    print("\n[2/6] Running detection and tracking...")
    tracker = Tracker(DEFAULT_PLAYER_MODEL_PATH)
    tracks = tracker.get_object_tracks(video_frames)

    # 3- assign team to players via TeamAssigner
    print("\n[3/6] Assigning player teams...")
    team_assigner = TeamAssigner()
    team_assigner.collect_color_samples(tracks, video_frames, sample_frames=DEFAULT_COLOR_SAMPLE_FRAMES)
    team_assigner.assign_teams()
    
    # 4- pitch detection and homography for tactical_view
    print("\n[4/6] Detecting pitch and calculating homography...")
    view_transformer = ViewTransformer(DEFAULT_PITCH_MODEL_PATH)
    
    # 5- transform positions to pitch coordinates
    print("\n[5/6] Transforming positions to pitch coordinates...")
    tracks = view_transformer.add_transformed_positions_to_tracks(tracks, video_frames)

    # 6- create final output video with tactical overlay
    print("\n[6/6] Creating final output video with tactical overlay...")
    pitch_renderer = PitchRenderer(scale=OVERLAY_SCALE)

    overlay_width = int(PITCH_WIDTH_METERS * OVERLAY_SCALE)
    overlay_height = int(PITCH_HEIGHT_METERS * OVERLAY_SCALE)
    overlay_margin = OVERLAY_MARGIN

    output_frames = []

    for frame_num, frame in enumerate(video_frames):
        player_dict = tracks["players"][frame_num]
        goalkeeper_dict = tracks["goalkeepers"][frame_num]
        ball_dict = tracks["ball"][frame_num]
        referee_dict = tracks["referees"][frame_num]
        
        # Draw all entity annotations on the frame
        tracks_at_frame = {"players": player_dict, "goalkeepers": goalkeeper_dict,
                           "referees": referee_dict, "ball": ball_dict}
        frame = draw_frame_annotations(frame, tracks_at_frame, team_assigner)
        
        # tactical view overlay creation
        tactical_view = pitch_renderer.create_overlay(tracks, frame_num, team_assigner)
        frame = blend_tactical_overlay(frame, tactical_view, overlay_width, overlay_height)
        output_frames.append(frame)
        
        if frame_num % 100 == 0:
            print(f"  Rendered {frame_num}/{len(video_frames)} frames")
    
    # done! save final video
    save_video(output_frames, DEFAULT_OUTPUT_PATH, fps)
    
    print("\n" + "="*60)
    print("✅ COMPLETE! Final output saved to:")
    print(f"   {DEFAULT_OUTPUT_PATH}")
    print("="*60)

if __name__ == "__main__":
    main()