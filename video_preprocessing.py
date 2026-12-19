
import os
import shutil
import urllib.request

import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. SETTINGS
# ==========================================

VIDEO_PATH = "video.mp4"

FRAMES_DIR = "outputs/frames"
CROPPED_DIR = "outputs/cropped_faces"

# Store the model outside the GitHub project folder
MODEL_DIR = os.path.join(
    os.path.expanduser("~"),
    ".cache",
    "deepfake_detector"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "blaze_face_short_range.tflite"
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/"
    "float16/1/blaze_face_short_range.tflite"
)

SAMPLE_FPS = 2
MIN_FRAMES = 12
MAX_FRAMES = 32

PADDING = 0.25
MIN_CONFIDENCE = 0.4
TARGET_SIZE = (224, 224)


# ==========================================
# 2. DOWNLOAD FACE DETECTION MODEL
# ==========================================

os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 10000:

    print("Downloading face detection model...")

    temp_path = MODEL_PATH + ".part"

    try:
        urllib.request.urlretrieve(MODEL_URL, temp_path)

        if os.path.getsize(temp_path) < 10000:
            raise ValueError("Downloaded model is incomplete.")

        os.replace(temp_path, MODEL_PATH)

    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

print("Face detection model is ready.")


# ==========================================
# 3. GET AND CHECK INPUT VIDEO
# ==========================================

if not os.path.isfile(VIDEO_PATH):
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}. "
        "Put the video in your project folder or update VIDEO_PATH."
    )

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    cap.release()
    raise ValueError("Could not open the video.")

# Read original video FPS
fps = cap.get(cv2.CAP_PROP_FPS)

if not np.isfinite(fps) or fps <= 0:
    cap.release()
    raise ValueError("Could not read valid video FPS.")

# Read total number of original frames
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Count frames manually if video metadata is unavailable
if total_frames <= 0:

    total_frames = 0

    while cap.grab():
        total_frames += 1

    cap.release()

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        cap.release()
        raise ValueError("Could not reopen the video.")

if total_frames == 0:
    cap.release()
    raise ValueError("Video contains no readable frames.")

print("Original video FPS:", fps)
print("Total original frames:", total_frames)


# ==========================================
# 4. PREPARE OUTPUT FOLDERS
# ==========================================

# Remove only old generated frames and cropped faces
for folder in [FRAMES_DIR, CROPPED_DIR]:

    if os.path.exists(folder):
        shutil.rmtree(folder)

    os.makedirs(folder, exist_ok=True)


# ==========================================
# 5. EXTRACT VIDEO FRAMES USING OPENCV
# ==========================================

duration = total_frames / fps

desired_frames = round(duration * SAMPLE_FPS)

num_frames = min(
    total_frames,
    max(MIN_FRAMES, min(MAX_FRAMES, desired_frames))
)

# Select evenly spaced frame indices
selected_frames = set(
    np.linspace(
        0,
        total_frames - 1,
        num=num_frames,
        dtype=int
    )
)

frame_paths = []
frame_index = 0

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_index in selected_frames:

            frame_path = os.path.join(
                FRAMES_DIR,
                f"frame_{frame_index:05d}.jpg"
            )

            if not cv2.imwrite(frame_path, frame):
                raise IOError("Could not save extracted frame.")

            frame_paths.append(frame_path)

        frame_index += 1

finally:
    cap.release()

if not frame_paths:
    raise ValueError("No video frames were extracted.")

print("\nFRAME EXTRACTION COMPLETE")
print("Video duration:", round(duration, 2), "seconds")
print("Original frames:", total_frames)
print("Extracted frames:", len(frame_paths))


# ==========================================
# 6. DETECT AND CROP FACES USING MEDIAPIPE
# ==========================================

options = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=MIN_CONFIDENCE
)

cropped_paths = []

with vision.FaceDetector.create_from_options(options) as detector:

    for frame_path in frame_paths:

        img = cv2.imread(frame_path)

        if img is None:
            print("Skipping unreadable frame:", frame_path)
            continue

        height, width = img.shape[:2]

        # Convert BGR image into RGB
        rgb_img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_img)
        )

        # Detect faces
        result = detector.detect(mp_image)

        for j, detection in enumerate(result.detections or []):

            box = detection.bounding_box

            # Calculate face centre
            cx = box.origin_x + box.width / 2
            cy = box.origin_y + box.height / 2

            # Calculate square crop size with padding
            side = max(
                1,
                int(round(
                    max(box.width, box.height)
                    * (1 + 2 * PADDING)
                ))
            )

            x1 = int(round(cx - side / 2))
            y1 = int(round(cy - side / 2))

            x2 = x1 + side
            y2 = y1 + side

            # Keep crop coordinates inside image boundaries
            crop_x1 = max(0, x1)
            crop_y1 = max(0, y1)

            crop_x2 = min(width, x2)
            crop_y2 = min(height, y2)

            if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                continue

            # Crop the available face region
            face = img[
                crop_y1:crop_y2,
                crop_x1:crop_x2
            ]

            if face.size == 0:
                continue

            # Fill missing edges using nearest available pixels
            face = cv2.copyMakeBorder(
                face,
                max(0, crop_y1 - y1),
                max(0, y2 - crop_y2),
                max(0, crop_x1 - x1),
                max(0, x2 - crop_x2),
                borderType=cv2.BORDER_REPLICATE
            )

            # Resize face to 224 x 224
            if face.shape[0] > TARGET_SIZE[0]:
                method = cv2.INTER_AREA
            else:
                method = cv2.INTER_CUBIC

            face = cv2.resize(
                face,
                TARGET_SIZE,
                interpolation=method
            )

            name = os.path.splitext(
                os.path.basename(frame_path)
            )[0]

            output_path = os.path.join(
                CROPPED_DIR,
                f"{name}_face_{j}.jpg"
            )

            if not cv2.imwrite(output_path, face):
                raise IOError("Could not save cropped face.")

            cropped_paths.append(output_path)


print("\nFACE DETECTION COMPLETE")
print("Faces detected and cropped:", len(cropped_paths))


# ==========================================
# 7. PREVIEW CROPPED FACES
# ==========================================

if not cropped_paths:

    print("No faces detected. Try another clearer video.")

else:

    preview_paths = cropped_paths[:6]
    readable_images = []

    for path in preview_paths:

        img = cv2.imread(path)

        if img is None:
            print("Could not read:", path)
            continue

        rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        readable_images.append(rgb)

    if readable_images:

        plt.figure(figsize=(12, 4))

        for k, image in enumerate(readable_images):

            plt.subplot(1, len(readable_images), k + 1)
            plt.imshow(image)
            plt.title(f"Face {k + 1}")
            plt.axis("off")

        plt.tight_layout()
        plt.show()


# ==========================================
# 8. COMPLETION
# ==========================================

print("\nPREPROCESSING COMPLETED")
print("Total frames extracted:", len(frame_paths))
print("Total faces cropped:", len(cropped_paths))

print("Frames folder:", FRAMES_DIR)
print("Cropped faces folder:", CROPPED_DIR)
