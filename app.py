import argparse
from pathlib import Path

import cv2

from detector_engine import (
    OUTPUT_DIR,
    FaceDetector,
    build_report,
    draw_faces,
    write_report_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Production-style face detection toolkit.")
    parser.add_argument("--image", type=str, default=None, help="Path to input image.")
    parser.add_argument("--video", type=str, default=None, help="Path to input video.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index.")
    parser.add_argument(
        "--detector",
        type=str,
        default="dnn",
        choices=["haar", "dnn"],
        help="Detection backend.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.6,
        help="DNN confidence threshold.",
    )
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Optional output path for image/video result.",
    )
    parser.add_argument(
        "--report-json",
        type=str,
        default=None,
        help="Optional path to write analytics report JSON.",
    )
    return parser


def process_image(image_path: Path, detector: FaceDetector, save_output: str):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    faces = detector.detect(image)
    output = draw_faces(image.copy(), faces)
    cv2.putText(
        output,
        f"Faces: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    if save_output:
        cv2.imwrite(save_output, output)
        print(f"Saved output image to: {save_output}")
    cv2.imshow("Face Detection - Image", output)
    print(f"Detected faces: {len(faces)}")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return [len(faces)]


def process_video_stream(capture, detector: FaceDetector, save_output: str):
    writer = None
    face_counts = []
    print("Press 'q' to quit.")
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        faces = detector.detect(frame)
        face_counts.append(len(faces))
        output = draw_faces(frame.copy(), faces)
        cv2.putText(
            output,
            f"Faces: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        if save_output:
            if writer is None:
                h, w = output.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(save_output, fourcc, 24.0, (w, h))
            writer.write(output)
        cv2.imshow("Face Detection - Stream", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if writer is not None:
        writer.release()
        print(f"Saved output video to: {save_output}")
    capture.release()
    cv2.destroyAllWindows()
    return face_counts


def main():
    args = build_parser().parse_args()
    detector = FaceDetector(args.detector, args.confidence)
    report_source = "webcam"

    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        output_path = args.save_output or str(OUTPUT_DIR / f"{image_path.stem}_detected.png")
        face_counts = process_image(image_path, detector, output_path)
        report_source = str(image_path)
    elif args.video:
        video_path = Path(args.video)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {video_path}")
        output_path = args.save_output or str(OUTPUT_DIR / f"{video_path.stem}_detected.mp4")
        face_counts = process_video_stream(cap, detector, output_path)
        report_source = str(video_path)
    else:
        cap = cv2.VideoCapture(args.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open webcam at index {args.camera_index}.")
        output_path = args.save_output or str(OUTPUT_DIR / "webcam_detected.mp4")
        face_counts = process_video_stream(cap, detector, output_path)

    report = build_report(face_counts, args.detector, report_source)
    report_path = Path(args.report_json) if args.report_json else OUTPUT_DIR / "last_report.json"
    write_report_json(report, report_path)
    print(f"Analytics report saved to: {report_path}")
    print(report)


if __name__ == "__main__":
    main()
