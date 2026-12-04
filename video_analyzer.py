
import cv2
import os
import statistics


def analyze_video(video_path):

    # Check whether video exists
    if not os.path.exists(video_path):
        raise ValueError("Video file not found.")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open video file.")

    # Basic video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = total_frames / fps if fps > 0 else 0

    # Face detection model
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    frame_count = 0
    face_count = 0

    brightness_values = []
    sharpness_values = []
    frame_differences = []

    previous_frame = None

    sample_interval = max(1, total_frames // 150)

    while True:

        success, frame = cap.read()

        if not success:
            break

        current_position = int(
            cap.get(cv2.CAP_PROP_POS_FRAMES)
        )

        if current_position % sample_interval != 0:
            continue

        frame_count += 1

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Face detection
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) > 0:
            face_count += 1

        # Brightness analysis
        brightness = float(gray.mean())
        brightness_values.append(brightness)

        # Blur detection
        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        sharpness_values.append(sharpness)

        # Frame difference analysis
        if previous_frame is not None:

            difference = float(
                cv2.absdiff(
                    gray,
                    previous_frame
                ).mean()
            )

            frame_differences.append(difference)

        previous_frame = gray

    cap.release()

    # Calculate results
    average_brightness = (
        round(statistics.mean(brightness_values), 2)
        if brightness_values else 0
    )

    average_sharpness = (
        round(statistics.mean(sharpness_values), 2)
        if sharpness_values else 0
    )

    average_frame_difference = (
        round(statistics.mean(frame_differences), 2)
        if frame_differences else 0
    )

    face_detection_percentage = (
        round((face_count / frame_count) * 100, 2)
        if frame_count else 0
    )

    # Return analysis report
    return {

        "video_information": {
            "filename": os.path.basename(video_path),
            "duration_seconds": round(duration, 2),
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "resolution": f"{width}x{height}"
        },

        "frame_analysis": {
            "sampled_frames": frame_count,
            "average_brightness": average_brightness,
            "average_sharpness": average_sharpness,
            "average_frame_difference": average_frame_difference
        },

        "face_analysis": {
            "frames_with_faces": face_count,
            "face_detection_percentage": face_detection_percentage
        },

        "forensic_summary": {
            "face_detected": face_count > 0,
            "video_readable": frame_count > 0,
            "analysis_status": "Completed"
        },

        "message": "Video forensic analysis completed successfully."
    }
