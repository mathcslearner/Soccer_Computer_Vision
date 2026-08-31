import argparse

from utils import read_video, save_video, get_video_fps
from trackers import Tracker
import cv2
import numpy as np
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistanceEstimator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate a soccer match video with player/ball tracking, "
                    "team assignment, speed/distance, and ball-possession stats."
    )
    parser.add_argument("-i", "--input", default="Input videos/08fd33_4.mp4",
                        help="Path to the input match video.")
    parser.add_argument("-o", "--output", default="output_videos/output_video.mp4",
                        help="Path to write the annotated output video.")
    parser.add_argument("-m", "--model", default="models/best.pt",
                        help="Path to the YOLO detector weights.")
    parser.add_argument("--conf", type=float, default=0.1,
                        help="Detection confidence threshold.")
    parser.add_argument("--batch-size", type=int, default=20,
                        help="Frames per inference batch (memory vs. speed).")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cpu", "mps", "cuda"],
                        help="Inference device; 'auto' lets ultralytics choose.")
    parser.add_argument("--track-stub", default="stubs/track_stubs.pkl",
                        help="Cache path for detection/tracking results.")
    parser.add_argument("--camera-stub", default="stubs/camera_movement_stub.pkl",
                        help="Cache path for camera-movement results.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore stubs and recompute everything from scratch.")
    parser.add_argument("--fps", type=float, default=None,
                        help="Override fps for output + speed metrics "
                             "(default: auto-detect from the source video).")
    return parser.parse_args()


def main(args):
    # Read Video
    video_frames = read_video(args.input)

    # Frame rate drives both the output video and the speed calculations.
    fps = args.fps if args.fps is not None else get_video_fps(args.input)
    device = None if args.device == "auto" else args.device
    read_from_stub = not args.no_cache

    # Initialize Tracker
    tracker = Tracker(args.model, conf=args.conf,
                      batch_size=args.batch_size, device=device)

    tracks = tracker.get_object_tracks(video_frames, read_from_stub=read_from_stub,
                                       stub_path=args.track_stub)

    # Get object positions
    tracker.add_position_to_tracks(tracks)

    # Camera Movement Estimator
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
        video_frames, read_from_stub=read_from_stub, stub_path=args.camera_stub)

    camera_movement_estimator.add_adjust_position_to_tracks(tracks, camera_movement_per_frame)

    # View Transformer
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # Interpolate Ball Positions
    tracks["ball"] = tracker.interpolate_ball_position(tracks["ball"])

    # Speed and distance estimator
    speed_and_distance_estimator = SpeedAndDistanceEstimator(frame_rate=fps)
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Assign Player Teams
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])

    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num], track["bbox"], player_id)
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = team_assigner.team_colors[team]

    # Assign Ball Acquisition
    player_assigner = PlayerBallAssigner()
    team_ball_control = []

    for frame_num, player_track in enumerate(tracks["players"]):
        ball_bbox = tracks["ball"][frame_num][1]["bbox"]
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1:
            tracks["players"][frame_num][assigned_player]["has_ball"] = True
            team_ball_control.append(tracks["players"][frame_num][assigned_player]["team"])
        else:
            team_ball_control.append(team_ball_control[-1])

    team_ball_control = np.array(team_ball_control)

    # Draw output
    # Draw object tracks
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)

    # Draw Camera movement
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frame)

    # Draw Speed and Distance
    speed_and_distance_estimator.draw_speed_and_distance(output_video_frames, tracks)

    # Save Video
    save_video(output_video_frames, args.output, fps=fps)
    print(f"Wrote {len(output_video_frames)} frames at {fps:.2f} fps -> {args.output}")


if __name__ == "__main__":
    main(parse_args())
