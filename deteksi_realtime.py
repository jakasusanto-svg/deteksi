"""
Deteksi Real-time - Kompatibel MediaPipe 0.10.x
- Deteksi & hitung jumlah orang
- Deteksi kantuk (Eye Aspect Ratio)
- Estimasi emosi sederhana
Tekan Q untuk keluar, S untuk screenshot
"""
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import urllib.request
from collections import deque
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ─────────────────────────────────────────────
#  KONSTANTA
# ─────────────────────────────────────────────
EAR_THRESHOLD = 0.22
DROWSY_FRAMES = 20

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

COLOR_GREEN  = (100, 220, 100)
COLOR_RED    = (80,  80,  220)
COLOR_YELLOW = (50,  200, 230)
COLOR_BLUE   = (220, 150, 50)
COLOR_WHITE  = (240, 240, 240)
COLOR_BG     = (30,  30,  46)


# ─────────────────────────────────────────────
#  HELPER
# ─────────────────────────────────────────────

def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    pts = [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in eye_indices]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (A + B) / (2.0 * C + 1e-6)


def estimate_emotion(landmarks, img_w, img_h):
    def pt(idx):
        return np.array([landmarks[idx].x * img_w, landmarks[idx].y * img_h])

    # Rasio bukaan mulut (atas-bawah vs kiri-kanan)
    mouth_ratio = np.linalg.norm(pt(13) - pt(14)) / (np.linalg.norm(pt(61) - pt(291)) + 1e-6)

    # Kurva sudut mulut (negatif = senyum, positif = cemberut)
    avg_curve = ((pt(61)[1] - pt(1)[1]) + (pt(291)[1] - pt(1)[1])) / 2

    # Jarak alis ke mata (kiri & kanan)
    brow_left_ratio  = abs(pt(70)[1]  - pt(159)[1]) / (abs(pt(10)[1] - pt(152)[1]) + 1e-6)
    brow_right_ratio = abs(pt(300)[1] - pt(386)[1]) / (abs(pt(10)[1] - pt(152)[1]) + 1e-6)
    brow_ratio       = (brow_left_ratio + brow_right_ratio) / 2

    # Jarak antara kedua alis (menyatu = marah)
    brow_distance = abs(pt(70)[0] - pt(300)[0]) / (abs(pt(61)[0] - pt(291)[0]) + 1e-6)

    # Kerutan hidung (nose wrinkle) - indikator tambahan marah
    nose_wrinkle = abs(pt(4)[1] - pt(1)[1]) / (abs(pt(10)[1] - pt(152)[1]) + 1e-6)

    # ── Klasifikasi ──
    # Terkejut: mulut terbuka lebar
    if mouth_ratio > 0.25:
        return "Terkejut", COLOR_YELLOW

    # Marah: alis turun + alis menyatu + sudut mulut turun + mulut tertutup
    elif (brow_ratio < 0.12
          and brow_distance < 1.4
          and avg_curve > 2
          and mouth_ratio < 0.20):
        return "Marah", COLOR_RED

    # Senang: sudut mulut naik
    elif avg_curve < -4 and mouth_ratio < 0.20:
        return "Senang", COLOR_GREEN

    # Sedih: sudut mulut turun + alis normal
    elif avg_curve > 5 and mouth_ratio < 0.15 and brow_ratio >= 0.12:
        return "Sedih", COLOR_BLUE

    else:
        return "Netral", COLOR_WHITE


def draw_label(img, text, pos, color=COLOR_WHITE, bg=COLOR_BG, scale=0.55, thickness=1):
    x, y = pos
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 4), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_info_panel(frame, jumlah, emosi_list, kantuk_list, fps):
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (290, 140), (20, 20, 35), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, "DETEKSI REAL-TIME", (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BLUE, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Orang  : {jumlah}", (16, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GREEN if jumlah > 0 else COLOR_WHITE, 1, cv2.LINE_AA)
    emosi_str = (", ".join(emosi_list) if emosi_list else "-")[:24]
    cv2.putText(frame, f"Emosi  : {emosi_str}", (16, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_YELLOW, 1, cv2.LINE_AA)
    ngantuk_n  = sum(kantuk_list)
    kantuk_str = f"{ngantuk_n} NGANTUK!" if ngantuk_n > 0 else "Semua siaga"
    cv2.putText(frame, f"Kantuk : {kantuk_str}", (16, 101),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_RED if ngantuk_n > 0 else COLOR_GREEN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS    : {fps:.0f}", (16, 122),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GREEN, 1, cv2.LINE_AA)
    cv2.putText(frame, "Q=keluar | S=screenshot", (16, 138),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 120), 1, cv2.LINE_AA)


def draw_alert(frame):
    h, w = frame.shape[:2]
    if int(time.time() * 2) % 2 == 0:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), COLOR_RED, 4)
    text = "TERDETEKSI NGANTUK!"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    tx = (w - tw) // 2
    cv2.rectangle(frame, (tx - 10, h - 55), (tx + tw + 10, h - 15), (20, 20, 20), -1)
    cv2.putText(frame, text, (tx, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_RED, 2, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  DOWNLOAD MODEL
# ─────────────────────────────────────────────

def download_model(filename, url):
    if not os.path.exists(filename):
        print(f"Download {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"Selesai: {filename}")

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    # Download model otomatis kalau belum ada
    download_model(
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    download_model(
        "blaze_face_short_range.tflite",
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    )

    BaseOptions    = mp_python.BaseOptions
    VisionRunMode  = vision.RunningMode

    # Face Landmarker
    mesh_opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=VisionRunMode.IMAGE,
        num_faces=10,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    face_mesh = vision.FaceLandmarker.create_from_options(mesh_opts)

    # Face Detector
    det_opts = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path="blaze_face_short_range.tflite"),
        running_mode=VisionRunMode.IMAGE,
        min_detection_confidence=0.5
    )
    face_detect = vision.FaceDetector.create_from_options(det_opts)

    # Kamera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera tidak ditemukan!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    drowsy_counters = {}
    ear_history     = {}
    fps_counter     = deque(maxlen=30)
    screenshot_n    = 0

    print("Kamera aktif! Q=keluar | S=screenshot")

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame    = cv2.flip(frame, 1)
        h, w     = frame.shape[:2]
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        # Deteksi jumlah orang
        det_result = face_detect.detect(mp_image)
        jumlah     = len(det_result.detections) if det_result.detections else 0

        # Face mesh
        mesh_result = face_mesh.detect(mp_image)
        emosi_list  = []
        kantuk_list = []

        if mesh_result.face_landmarks:
            for face_id, face_lms in enumerate(mesh_result.face_landmarks):
                xs = [lm.x * w for lm in face_lms]
                ys = [lm.y * h for lm in face_lms]
                x1 = max(0, int(min(xs)) - 10)
                y1 = max(0, int(min(ys)) - 10)
                x2 = min(w, int(max(xs)) + 10)
                y2 = min(h, int(max(ys)) + 10)

                emosi, emosi_color = estimate_emotion(face_lms, w, h)
                emosi_list.append(emosi)

                ear_l = eye_aspect_ratio(face_lms, LEFT_EYE, w, h)
                ear_r = eye_aspect_ratio(face_lms, RIGHT_EYE, w, h)
                ear   = (ear_l + ear_r) / 2.0

                if face_id not in ear_history:
                    ear_history[face_id]     = deque(maxlen=10)
                    drowsy_counters[face_id] = 0

                ear_history[face_id].append(ear)
                avg_ear = np.mean(ear_history[face_id])

                if avg_ear < EAR_THRESHOLD:
                    drowsy_counters[face_id] += 1
                else:
                    drowsy_counters[face_id] = max(0, drowsy_counters[face_id] - 2)

                is_drowsy = drowsy_counters[face_id] >= DROWSY_FRAMES
                kantuk_list.append(is_drowsy)

                box_color = COLOR_RED if is_drowsy else emosi_color
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                draw_label(frame, f"Emosi: {emosi}", (x1, y1 - 32), color=emosi_color)
                status_text  = "NGANTUK!" if is_drowsy else f"EAR: {avg_ear:.2f}"
                status_color = COLOR_RED if is_drowsy else COLOR_GREEN
                draw_label(frame, status_text, (x1, y1 - 10), color=status_color)

                bar_w = min(60, max(0, int((avg_ear / 0.4) * 60)))
                cv2.rectangle(frame, (x1, y2 + 5), (x1 + 60, y2 + 12), (60, 60, 80), -1)
                cv2.rectangle(frame, (x1, y2 + 5), (x1 + bar_w, y2 + 12), status_color, -1)

        fps_counter.append(time.time() - t0)
        fps = 1.0 / (np.mean(fps_counter) + 1e-6)
        draw_info_panel(frame, jumlah, emosi_list, kantuk_list, fps)

        if any(kantuk_list):
            draw_alert(frame)

        cv2.imshow("Deteksi Real-time | Q=keluar S=screenshot", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Keluar.")
            break
        elif key == ord('s'):
            screenshot_n += 1
            nama = f"screenshot_{screenshot_n}.png"
            cv2.imwrite(nama, frame)
            print(f"Screenshot disimpan: {nama}")

    cap.release()
    face_mesh.close()
    face_detect.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()