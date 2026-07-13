"""
SERVER - Deteksi Kantuk (maks 3 client)
Jalankan: py -3.11 server.py | Tekan Q untuk keluar
"""
import socket, threading, time, datetime, struct, cv2, numpy as np

PORT_STATUS = 9999
PORT_VIDEO  = 9998
LOG_FILE    = "log_kantuk.txt"
MAX_CLIENTS = 3
CELL_W, CELL_H = 640, 400

clients = {}
lock    = threading.Lock()

G=(100,220,100); R=(80,80,220); Y=(50,200,230); W=(240,240,240)

def ts(): return datetime.datetime.now().strftime("%H:%M:%S")

def log(msg):
    line = f"[{ts()}] {msg}"; print(line)
    open(LOG_FILE, "a", encoding="utf-8").write(line + "\n")

def beep():
    try:
        import winsound
        [winsound.Beep(1000, 300) or time.sleep(0.1) for _ in range(3)]
    except: print("\a\a\a")

# ── Handler status ────────────────────────────

def handle_status(conn, addr):
    nama = f"Client-{addr[0]}"
    with lock:
        if len(clients) >= MAX_CLIENTS:
            conn.sendall("SERVER PENUH".encode()); conn.close(); return
        clients[addr] = {"nama": nama, "status": "Siaga", "waktu": ts(), "frame": None, "jumlah": 0}
    log(f"Terhubung: {addr}")
    try:
        buf = ""
        while True:
            d = conn.recv(1024)
            if not d: break
            buf += d.decode(errors="ignore")
            while True:
                found = False
                for prefix in ("NAMA:", "JUMLAH:", "NGANTUK", "SIAGA"):
                    idx = buf.find(prefix)
                    if idx == -1:
                        continue
                    end = len(buf)
                    for next_prefix in ("NAMA:", "JUMLAH:", "NGANTUK", "SIAGA"):
                        ni = buf.find(next_prefix, idx + len(prefix))
                        if ni != -1 and ni < end:
                            end = ni
                    msg = buf[idx:end].strip()
                    buf = buf[end:]
                    found = True

                    if msg.startswith("NAMA:"):
                        with lock: clients[addr]["nama"] = msg.split(":",1)[1].strip()
                    elif msg.startswith("JUMLAH:"):
                        try:
                            val = msg.split(":",1)[1].strip()
                            with lock: clients[addr]["jumlah"] = int(val)
                        except: pass
                    elif msg == "NGANTUK":
                        with lock:
                            clients[addr]["status"] = "NGANTUK"
                            clients[addr]["waktu"]  = ts()
                        log(f"[!] {nama} NGANTUK!"); beep()
                        try: conn.sendall("PERINGATAN: Jangan ngantuk! Tetap fokus!".encode())
                        except: pass
                    elif msg == "SIAGA":
                        with lock:
                            clients[addr]["status"] = "Siaga"
                            clients[addr]["waktu"]  = ts()
                        log(f"[OK] {nama} siaga kembali")
                    break

                if not found:
                    break

    except Exception as e: log(f"Error {addr}: {e}")
    finally:
        with lock: clients.pop(addr, None)
        conn.close(); log(f"Putus: {addr}")

# ── Handler video ─────────────────────────────

def handle_video(conn, addr):
    SZ = struct.calcsize("Q"); buf = b""
    client_ip = addr[0]
    try:
        while True:
            while len(buf) < SZ:
                p = conn.recv(65536)
                if not p: return
                buf += p
            fsz  = struct.unpack("Q", buf[:SZ])[0]; buf = buf[SZ:]
            while len(buf) < fsz:
                p = conn.recv(65536)
                if not p: return
                buf += p
            frame = cv2.imdecode(np.frombuffer(buf[:fsz], np.uint8), cv2.IMREAD_COLOR)
            buf = buf[fsz:]
            if frame is not None:
                with lock:
                    for k in list(clients.keys()):
                        if k[0] == client_ip:
                            clients[k]["frame"] = frame
                            break
    except: pass
    finally: conn.close()

# ── Build cell ────────────────────────────────

def build_cell(info, idx):
    cell = np.full((CELL_H, CELL_W, 3), (20, 20, 35), np.uint8)
    label = f"CAM {idx+1}"

    if info is None:
        cv2.rectangle(cell, (0,0),(CELL_W-1,CELL_H-1),(35,40,55),1)
        for y, t, c in [(CELL_H//2-10, f"[ {label} ]", (80,85,100)),
                         (CELL_H//2+18, "Menunggu client...", (55,60,80))]:
            (tw,_),_ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(cell, t, ((CELL_W-tw)//2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        _info_bar(cell, None)
        return cell

    ng = info["status"] == "NGANTUK"
    fh = CELL_H - 60

    # Video feed
    if info["frame"] is not None:
        try: cell[:fh] = cv2.resize(info["frame"], (CELL_W, fh))
        except: pass

    # Overlay atas: nama + REC
    ov = cell.copy(); cv2.rectangle(ov,(0,0),(CELL_W,36),(0,0,0),-1)
    cv2.addWeighted(ov, 0.55, cell, 0.45, 0, cell)
    blink = int(time.time()*2) % 2
    cv2.circle(cell, (12,14), 5, (60,60,220) if blink else (40,40,140), -1)
    cv2.putText(cell, "REC", (21,19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(cell, info["nama"], (52,19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, W, 1, cv2.LINE_AA)
    t = ts(); (tw,_),_ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    cv2.putText(cell, t, (CELL_W-tw-8,19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130,130,150), 1, cv2.LINE_AA)

    # Banner ngantuk
    if ng and blink:
        ov2 = cell.copy(); cv2.rectangle(ov2,(0,fh-38),(CELL_W,fh),(30,30,180),-1)
        cv2.addWeighted(ov2, 0.75, cell, 0.25, 0, cell)
        msg = "NGANTUK TERDETEKSI!"
        (tw,_),_ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(cell, msg, ((CELL_W-tw)//2, fh-12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, W, 2, cv2.LINE_AA)
        cv2.rectangle(cell,(0,0),(CELL_W-1,CELL_H-1), R, 4)

    _info_bar(cell, info)
    return cell

def _info_bar(cell, info):
    y = CELL_H - 60
    ng = info and info["status"] == "NGANTUK"
    cv2.rectangle(cell,(0,y),(CELL_W,CELL_H),(40,18,18) if ng else (18,25,35),-1)
    cv2.line(cell,(0,y),(CELL_W,y),(80,30,30) if ng else (40,50,70),1)
    if info is None:
        cv2.putText(cell,"Slot kosong",(10,y+22),cv2.FONT_HERSHEY_SIMPLEX,0.45,(60,65,80),1,cv2.LINE_AA)
        return
    cv2.putText(cell, info["nama"], (10,y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, W, 1, cv2.LINE_AA)
    cv2.putText(cell, info["waktu"], (CELL_W-68,y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110,115,135), 1, cv2.LINE_AA)
    cv2.putText(cell, f"Orang: {info['jumlah']}", (10,y+44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, G, 1, cv2.LINE_AA)
    st = "NGANTUK!" if ng else "Siaga"; sc = R if ng else G
    (tw,_),_ = cv2.getTextSize(st, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(cell, st, (CELL_W-tw-10,y+44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, sc, 1, cv2.LINE_AA)

def build_monitor():
    with lock: snap = dict(clients)
    addrs = sorted(snap.keys())
    slots = [snap[addrs[i]] if i < len(addrs) else None for i in range(MAX_CLIENTS)]
    n_ng  = sum(1 for s in slots if s and s["status"] == "NGANTUK")
    tw    = CELL_W * MAX_CLIENTS + (MAX_CLIENTS-1) * 2

    header = np.full((52, tw, 3), (22,26,42), np.uint8)
    cv2.line(header,(0,51),(tw,51),(45,52,78),1)
    # Pakai :: bukan em-dash agar tidak jadi ??? di Windows
    cv2.putText(header,"SERVER MONITOR :: DETEKSI KANTUK REAL-TIME",
                (14,32),cv2.FONT_HERSHEY_SIMPLEX,0.62,Y,1,cv2.LINE_AA)
    cv2.putText(header,f"Client:{len(addrs)}/3  Ngantuk:{n_ng}  {ts()}",
                (tw-280,32),cv2.FONT_HERSHEY_SIMPLEX,0.42,R if n_ng else (100,120,150),1,cv2.LINE_AA)

    div = np.full((CELL_H, 2, 3), (35,40,58), np.uint8)
    cells = [build_cell(slots[i], i) for i in range(MAX_CLIENTS)]
    return np.vstack([header, np.hstack([cells[0],div,cells[1],div,cells[2]])])

# ── Main ──────────────────────────────────────

def main():
    try: ip = socket.gethostbyname(socket.gethostname())
    except: ip = "127.0.0.1"

    print(f"Server aktif | IP: {ip} | Port: {PORT_STATUS} & {PORT_VIDEO} | Max: {MAX_CLIENTS}")

    for port, handler in [(PORT_STATUS, handle_status), (PORT_VIDEO, handle_video)]:
        srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port)); srv.listen(10)
        threading.Thread(target=lambda s=srv, h=handler: [
            threading.Thread(target=h, args=s.accept(), daemon=True).start() or True
            for _ in iter(int, 1)], daemon=True).start()

    log(f"Server aktif di {ip}")
    cv2.namedWindow("SERVER MONITOR | Q=keluar", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("SERVER MONITOR | Q=keluar", CELL_W * MAX_CLIENTS, CELL_H + 52)
    while True:
        cv2.imshow("SERVER MONITOR | Q=keluar", build_monitor())
        if cv2.waitKey(30) & 0xFF == ord('q'): break

    cv2.destroyAllWindows(); log("Server dihentikan.")

if __name__ == "__main__":
    main()