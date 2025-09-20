import cv2
import threading
import numpy as np
import os
from ultralytics import YOLO
from datetime import datetime, timedelta
from collections import deque

# ─────────── CONFIG ───────────
RTSP_URL = "rtsp://admin:qwerty123@192.168.1.108:554/live"
MODEL = YOLO("best-2.pt")
FRAME_W, FRAME_H = 1280, 720

# ─────────── STATE ────────────
person_states = {}
entry_count = 0
exit_count = 0

total_detection_conf_sum = 0.0
total_detection_conf_count = 0
total_person_conf_sum = 0.0
total_person_conf_count = 0

# ─────────── LINE & ZONES ───────
middle_line_y = FRAME_H // 2
THRESHOLD = 50
ENTRY_ZONE = middle_line_y + THRESHOLD
EXIT_ZONE = middle_line_y - THRESHOLD
line_pts = [(0, middle_line_y), (FRAME_W, middle_line_y)]

# ────── DEBUG LOG ──────
debug_path = "debug.txt"
with open(debug_path, "w") as f:
    f.write("DEBUG LOG for YOLO Person Counter\n")
    f.write("Purpose: Track detection and crossing accuracy.\n")
    f.write("=" * 60 + "\n")
    f.write(f"[{datetime.now()}] Debugging session started.\n")
    f.write("-" * 60 + "\n")

def save_count(ent, ext):
    fname = datetime.now().strftime("count_log_%Y-%m-%d.txt")
    with open(fname, "w") as f:
        f.write(f"People Entered: {ent}\nPeople Exited: {ext}\n")

# ────── VIDEO STREAM ─────
class VideoStream:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            print("Error: Unable to open video stream")
        self.frame = None
        self.stopped = False
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def read(self):
        return self.frame is not None, self.frame

    def stop(self):
        self.stopped = True
        self.thread.join()
        self.cap.release()

# ──────── MAIN LOOP ────────
stream = VideoStream(RTSP_URL)
cv2.namedWindow("Person Counter")

MAX_POSITION_HISTORY = 6
COUNT_COOLDOWN = timedelta(milliseconds=500)
STALE_TIME = timedelta(seconds=2)

while True:
    ok, frame = stream.read()
    if not ok or frame is None:
        print("Waiting for video feed...")
        cv2.waitKey(10)
        continue

    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    results = MODEL.track(frame, persist=True, conf=0.5, iou=0.5)[0]

    detection_confidences = []
    person_confidences = []
    detected_ids = []
    current_time = datetime.now()

    if results.boxes.id is not None:
        for box, tid_raw in zip(results.boxes, results.boxes.id):
            cls_id = int(box.cls[0])
            class_name = MODEL.names[cls_id]
            confidence = float(box.conf[0])
            tid = int(tid_raw)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detection_confidences.append(confidence)

            if class_name == "person":
                person_confidences.append(confidence)

                if tid not in person_states:
                    initial_state = "inside" if cy <= middle_line_y else "outside"
                    person_states[tid] = {
                        'state': initial_state,
                        'last_positions': deque([cy], maxlen=MAX_POSITION_HISTORY),
                        'last_count_time': datetime.min,
                        'last_seen': current_time,
                    }
                else:
                    state_info = person_states[tid]
                    state_info['last_seen'] = current_time
                    positions = state_info['last_positions']
                    positions.append(cy)

                    avg_cy = sum(positions) / len(positions)
                    last_avg_cy = sum(list(positions)[:-1]) / max(1, len(positions) - 1)
                    dy = avg_cy - last_avg_cy
                    total_dy = positions[-1] - positions[0]
                    if abs(dy) < 10 and abs(total_dy) > THRESHOLD:
                        dy = total_dy

                    can_count = current_time - state_info['last_count_time'] > COUNT_COOLDOWN
                    state = state_info['state']

                    # Logging movement
                    with open(debug_path, "a") as f:
                        f.write(f"[{current_time}] ID {tid} | cy={cy:.1f}, avg_cy={avg_cy:.1f}, dy={dy:.2f}, state={state}\n")

                    # Entry
                    if state == "outside" and dy < 0 and avg_cy <= ENTRY_ZONE and can_count:
                        entry_count += 1
                        state_info['state'] = "inside"
                        state_info['last_count_time'] = current_time
                        print(f"[ENTRY] ID {tid} | Total Entry: {entry_count}")
                        with open(debug_path, "a") as f:
                            f.write(f"--> ENTRY COUNTED!\n")
                            f.write(f"    Entry Count: {entry_count}, Exit Count: {exit_count}\n")
                            f.write("-" * 40 + "\n")

                    # Exit
                    elif state == "inside" and dy > 0 and avg_cy >= EXIT_ZONE and can_count:
                        exit_count += 1
                        state_info['state'] = "outside"
                        state_info['last_count_time'] = current_time
                        print(f"[EXIT] ID {tid} | Total Exit: {exit_count}")
                        with open(debug_path, "a") as f:
                            f.write(f"--> EXIT COUNTED!\n")
                            f.write(f"    Entry Count: {entry_count}, Exit Count: {exit_count}\n")
                            f.write("-" * 40 + "\n")

                # Draw
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)
                cv2.putText(frame, f"ID {tid} {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, class_name, (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            detected_ids.append(tid)

    # Remove stale IDs
    stale_ids = [tid for tid, s in person_states.items() if current_time - s['last_seen'] > STALE_TIME]
    for tid in stale_ids:
        person_states.pop(tid)

    # Confidence tracking
    total_detection_conf_sum += sum(detection_confidences)
    total_detection_conf_count += len(detection_confidences)
    total_person_conf_sum += sum(person_confidences)
    total_person_conf_count += len(person_confidences)

    avg_detection_conf = (sum(detection_confidences) / len(detection_confidences) * 100) if detection_confidences else 0
    avg_person_conf = (sum(person_confidences) / len(person_confidences) * 100) if person_confidences else 0

    # ───── UI / DEBUG ─────
    cv2.line(frame, line_pts[0], line_pts[1], (0, 255, 255), 2)
    cv2.line(frame, (0, ENTRY_ZONE), (FRAME_W, ENTRY_ZONE), (0, 255, 100), 1)
    cv2.line(frame, (0, EXIT_ZONE), (FRAME_W, EXIT_ZONE), (0, 100, 255), 1)

    cv2.putText(frame, "ENTRY ↑", (10, EXIT_ZONE - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "EXIT ↓", (FRAME_W - 130, ENTRY_ZONE + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(frame, f"Entered: {entry_count}", (10, FRAME_H - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Exited:  {exit_count}", (FRAME_W - 230, FRAME_H - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f"Detection Conf (All): {avg_detection_conf:.1f}%", (10, FRAME_H - 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, f"Person Conf: {avg_person_conf:.1f}%", (10, FRAME_H - 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Person Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ────── CLEANUP ──────
save_count(entry_count, exit_count)
final_avg_detection_conf = (total_detection_conf_sum / total_detection_conf_count * 100) if total_detection_conf_count > 0 else 0
final_avg_person_conf = (total_person_conf_sum / total_person_conf_count * 100) if total_person_conf_count > 0 else 0

with open(debug_path, "a") as f:
    f.write("\n=== FINAL STATS ===\n")
    f.write(f"Total Crossings: {entry_count + exit_count}\n")
    f.write(f"Avg Detection Confidence (all): {final_avg_detection_conf:.2f}%\n")
    f.write(f"Avg Person Detection Confidence: {final_avg_person_conf:.2f}%\n")
    f.write("=" * 60 + "\n")

stream.stop()
cv2.destroyAllWindows()
