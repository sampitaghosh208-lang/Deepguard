import cv2
import numpy as np

def analyze_deepfake_video(video_path: str, max_samples: int = 240):
    """Heuristic video screening. This is not a trained deepfake classifier."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video. Check the file format.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 2:
        cap.release()
        raise ValueError("Video has too few readable frames.")

    step = max(1, total // max_samples)
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    counts, brightness, sharpness, diffs, face_areas = [], [], [], [], []
    events, previous, previous_center = [], None, None
    sampled = face_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if index % step:
            continue
        sampled += 1
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        counts.append(len(faces))
        brightness.append(float(gray.mean()))
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        timestamp = round(index / fps, 2)

        if previous is not None:
            diff = float(cv2.absdiff(gray, previous).mean())
            diffs.append(diff)
            if diff > 32:
                events.append({"timestamp": timestamp, "type": "Abrupt visual change",
                               "detail": "Large frame change; a scene cut or fast motion may also cause this.",
                               "severity": "Review"})
        previous = gray

        if len(faces):
            face_frames += 1
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            face_areas.append((fw * fh) / float(w * h))
            center = np.array([x + fw / 2, y + fh / 2])
            if previous_center is not None and np.linalg.norm(center - previous_center) > max(w, h) * .28:
                events.append({"timestamp": timestamp, "type": "Face position jump",
                               "detail": "Detected face position changed sharply between samples.",
                               "severity": "Review"})
            previous_center = center
    cap.release()

    if not sampled:
        raise ValueError("No frames could be sampled.")

    change = sum(a != b for a, b in zip(counts, counts[1:])) / max(1, len(counts)-1)
    diff_std = float(np.std(diffs)) if diffs else 0
    light_std = float(np.std(brightness)) if brightness else 0
    area_std = float(np.std(face_areas)) if len(face_areas) > 1 else 0
    blur = float(np.mean(sharpness)) if sharpness else 0
    clamp = lambda x: round(float(np.clip(x, 0, 100)), 1)

    indicators = [
        {"name":"Face-track stability","score":clamp(change*100),"description":"Changes in detected face count."},
        {"name":"Temporal consistency","score":clamp(diff_std/24*100),"description":"Variation in frame differences; cuts and motion affect this."},
        {"name":"Lighting consistency","score":clamp(light_std/38*100),"description":"Brightness variation between sampled frames."},
        {"name":"Face geometry stability","score":clamp(area_std*900+change*35),"description":"Coarse face-box scale variation, not landmark analysis."},
        {"name":"Blur / image quality","score":clamp(max(0,120-blur)/120*100),"description":"Low sharpness can reduce visual inspection reliability."}
    ]
    score = clamp(sum(i["score"]*w for i,w in zip(indicators,[.28,.28,.16,.18,.10])))
    level = "High" if score >= 65 else "Moderate" if score >= 35 else "Low"
    if not events:
        events = [{"timestamp":0.0,"type":"No strong abrupt-change cue",
                   "detail":"No large abrupt visual change was found in sampled frames.","severity":"Info"}]

    return {
        "status":"completed", "risk_score":score, "risk_level":level,
        "summary":"Visual irregularity indicators are present." if score >= 35 else "No strong visual irregularity was found by this baseline screening.",
        "video":{"duration_seconds":round(total/fps,2),"fps":round(float(fps),2),
                 "total_frames":total,"sampled_frames":sampled,
                 "face_detected_percent":round(face_frames/sampled*100,1)},
        "indicators":indicators,"timeline":events[:40],
        "limitations":[
            "This is a heuristic screening tool, not a trained deepfake classifier.",
            "Face replacement identity classification is not included.",
            "Eye, mouth, expression and audio-video synchronisation are not measured.",
            "Scene cuts, camera movement, lighting and compression can trigger alerts.",
            "A low score does not prove that a video is authentic."
        ]
    }
