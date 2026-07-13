"""
CLIENT - Deteksi Kantuk Real-time
Jalankan: py -3.11 client.py | Tekan Q untuk keluar
"""
import cv2, mediapipe as mp, numpy as np
import socket, threading, struct, time, os, urllib.request
from collections import deque
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SERVER_IP   = "192.168.134.193"
PORT_STATUS = 9999
PORT_VIDEO  = 9998
NAMA        = "Jaka"

EAR_THR     = 0.22
DROWSY_FR   = 20
LEFT_EYE    = [362, 385, 387, 263, 373, 380]
RIGHT_EYE   = [33,  160, 158, 133, 153, 144]

G = (100, 220, 100); R = (80, 80, 220); Y = (50, 200, 230); W = (240, 240, 240)

sock_status = sock_video = None
warn_server = ""

# ── Koneksi ──────────────────────────────────

def connect():
    global sock_status, sock_video
    try:
        sock_status = socket.socket(); sock_status.connect((SERVER_IP, PORT_STATUS))
        sock_status.sendall(f"NAMA:{NAMA}".encode())
        sock_video  = socket.socket(); sock_video.connect((SERVER_IP, PORT_VIDEO))
        return True
    except Exception as e:
        print(f"Gagal: {e}"); return False

def recv_warn():
    global warn_server
    while True:
        try:
            d = sock_status.recv(1024)
            if not d: break
            warn_server = d.decode().strip()
            print(f"[SERVER] {warn_server}")
            try:
                import winsound
                [winsound.Beep(800, 400) or time.sleep(0.1) for _ in range(5)]
            except: print("\a\a\a\a\a")
        except: break

def kirim_status(msg):
    if sock_status:
        try: sock_status.sendall(msg.encode())
        except: pass

def kirim_frame(frame):
    if not sock_video: return
    try:
        _, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        data = enc.tobytes()
        sock_video.sendall(struct.pack("Q", len(data)) + data)
    except: pass

# ── Helper deteksi ───────────────────────────

def ear(lms, idx, w, h):
    p = [(lms[i].x * w, lms[i].y * h) for i in idx]
    A = np.linalg.norm(np.array(p[1]) - p[5])
    B = np.linalg.norm(np.array(p[2]) - p[4])
    C = np.linalg.norm(np.array(p[0]) - p[3])
    return (A + B) / (2 * C + 1e-6)

def txt(img, text, pos, color=W, scale=0.5):
    x, y = pos
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (x-3, y-th-4), (x+tw+3, y+3), (30, 30, 46), -1)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

def draw_hud(frame, n_orang, kantuk_list, fps, ok):
    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (310, 145), (20, 20, 35), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
    for i, (label, val, color) in enumerate([
        (f"CLIENT: {NAMA}", None, Y),
        (f"Server: {'OK' if ok else 'Offline'}", None, G if ok else R),
        (f"Orang : {n_orang}", None, G if n_orang else W),
        (f"Kantuk: {sum(kantuk_list)} NGANTUK!" if sum(kantuk_list) else "Kantuk: Siaga", None,
         R if sum(kantuk_list) else G),
        (f"FPS   : {fps:.0f}", None, G),
    ]):
        cv2.putText(frame, label, (16, 28 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

def draw_alert(frame):
    h, w = frame.shape[:2]
    if int(time.time() * 2) % 2:
        ov = frame.copy(); cv2.rectangle(ov, (0,0),(w,h),(0,0,180),-1)
        cv2.addWeighted(ov, 0.15, frame, 0.85, 0, frame)
        cv2.rectangle(frame, (0,0),(w-1,h-1), R, 4)
    msg = "NGANTUK! Peringatan dikirim ke server..."
    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(frame, ((w-tw)//2-10, h-55), ((w+tw)//2+10, h-15), (20,20,20), -1)
    cv2.putText(frame, msg, ((w-tw)//2, h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, R, 2, cv2.LINE_AA)

# ── Download model ────────────────────────────

def dl(name, url):
    if not os.path.exists(name):
        print(f"Download {name}..."); urllib.request.urlretrieve(url, name)

# ── Main ──────────────────────────────────────

def main():
    global warn_server
    dl("face_landmarker.task",
       "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    dl("blaze_face_short_range.tflite",
       "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite")

    ok = connect()
    if ok and sock_status:
        threading.Thread(target=recv_warn, daemon=True).start()

    Base = mp_python.BaseOptions; RM = vision.RunningMode
    face_mesh = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=Base(model_asset_path="face_landmarker.task"),
            running_mode=RM.IMAGE, num_faces=5,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5))
    face_det = vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=Base(model_asset_path="blaze_face_short_range.tflite"),
            running_mode=RM.IMAGE, min_detection_confidence=0.5))

    # CAP_DSHOW untuk fix green screen di Windows 10
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    dc, ear_hist, fps_q = {}, {}, deque(maxlen=30)
    prev_ng, fc = False, 0

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        mpi = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        n_orang = len(face_det.detect(mpi).detections or [])
        mesh    = face_mesh.detect(mpi)
        kantuk  = []

        for fid, lms in enumerate(mesh.face_landmarks or []):
            xs = [l.x * w for l in lms]; ys = [l.y * h for l in lms]
            x1,y1 = max(0,int(min(xs))-10), max(0,int(min(ys))-10)
            x2,y2 = min(w,int(max(xs))+10), min(h,int(max(ys))+10)

            e = (ear(lms, LEFT_EYE, w, h) + ear(lms, RIGHT_EYE, w, h)) / 2
            if fid not in ear_hist: ear_hist[fid] = deque(maxlen=10); dc[fid] = 0
            ear_hist[fid].append(e)
            avg = np.mean(ear_hist[fid])

            dc[fid] = dc[fid] + 1 if avg < EAR_THR else max(0, dc[fid] - 2)
            ng = dc[fid] >= DROWSY_FR
            kantuk.append(ng)

            col = R if ng else G
            cv2.rectangle(frame, (x1,y1),(x2,y2), col, 2)
            txt(frame, "NGANTUK!" if ng else f"EAR:{avg:.2f}", (x1, y1-10), col)

            bw = min(60, max(0, int((avg/0.4)*60)))
            cv2.rectangle(frame,(x1,y2+5),(x1+60,y2+12),(60,60,80),-1)
            cv2.rectangle(frame,(x1,y2+5),(x1+bw,y2+12), col,-1)

        is_ng = any(kantuk)
        if is_ng != prev_ng:
            kirim_status("NGANTUK" if is_ng else "SIAGA")
            if not is_ng: warn_server = ""
        # Throttle JUMLAH agar tidak banjir ke server
        if fc % 10 == 0:
            kirim_status(f"JUMLAH:{n_orang}")
        prev_ng = is_ng

        fc += 1
        if fc % 3 == 0:
            threading.Thread(target=kirim_frame, args=(frame.copy(),), daemon=True).start()

        if is_ng: draw_alert(frame)
        if warn_server:
            msg = f"SERVER: {warn_server}"
            (tw,_),_ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.putText(frame, msg, ((w-tw)//2, h//2+10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, Y, 2, cv2.LINE_AA)

        fps_q.append(time.time() - t0)
        draw_hud(frame, n_orang, kantuk, 1/(np.mean(fps_q)+1e-6), ok)
        cv2.imshow(f"CLIENT: {NAMA} | Q=keluar", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            kirim_status("SIAGA"); break

    cap.release(); face_mesh.close(); face_det.close()
    for s in [sock_status, sock_video]:
        if s: s.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()