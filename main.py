import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import os
import urllib.request

MODEL_PATH = 'selfie_segmenter.tflite'
BG_COLOR = (199, 159, 86)
INPUT_WIDTH = 640
INPUT_HEIGHT = 480
BLUR_KERNEL_SIZE = (35, 35)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

try:
    options = vision.ImageSegmenterOptions(
        base_options=base_options,
        output_category_mask=True,
        running_mode=vision.RunningMode.IMAGE
    )
    use_category_mask = True
except TypeError:
    try:
        options = vision.ImageSegmenterOptions(
            base_options=base_options,
            output_confidence_masks=True,
            running_mode=vision.RunningMode.IMAGE
        )
        use_category_mask = False
    except TypeError:
        options = vision.ImageSegmenterOptions(
            base_options=base_options,
            output_type=vision.ImageSegmenterOptions.OutputType.CONFIDENCE_MASK
        )
        use_category_mask = False

segmenter = vision.ImageSegmenter.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, INPUT_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, INPUT_HEIGHT)

fps_counter = 0
fps_display = 0.0
prev_time = time.time()
blur_mode = False

print("Нажмите q для выхода.")
print("Нажмите b для переключения режима blur (вкл/выкл)")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    # Получение маски
    result = segmenter.segment(mp_image)

    if use_category_mask:
        mask = np.array(result.category_mask.numpy_view(), dtype=np.uint8)
        condition_mask = mask > 0
    else:
        confidence_mask = result.confidence_masks[0]
        mask = confidence_mask.numpy_view().squeeze(-1)
        condition_mask = mask > 0.2

    condition_mask = condition_mask.astype(np.uint8) * 255
    condition_mask = cv2.medianBlur(condition_mask, 15)
    condition_mask = condition_mask > 128

    if blur_mode:
        background = cv2.GaussianBlur(frame, BLUR_KERNEL_SIZE, 0)
    else:
        background = np.full(frame.shape, BG_COLOR, dtype=np.uint8)

    condition_3ch = np.stack((condition_mask,) * 3, axis=-1)
    output_frame = np.where(condition_3ch, background, frame)

    # Замер FPS
    fps_counter += 1
    if fps_counter >= 10:
        current_time = time.time()
        fps_display = fps_counter / (current_time - prev_time)
        fps_counter = 0
        prev_time = current_time

    mode_text = "Blur ON" if blur_mode else "Blur OFF (color)"
    cv2.putText(output_frame, f'FPS: {fps_display:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 180, 180), 2)
    cv2.putText(output_frame, mode_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow('Background Removal', output_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('b'):
        blur_mode = not blur_mode
        print(f"Режим размытия {'вкл' if blur_mode else 'выкл'}")

cap.release()
cv2.destroyAllWindows()
segmenter.close()