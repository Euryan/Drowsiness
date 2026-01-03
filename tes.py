import cv2
import mediapipe as mp
import numpy as np
import time

# Thresholds
EAR_THRESH = 0.25     
WAIT_TIME = 2.0       

# Video file
video_path = "Prabowo.mp4"
playback_started = False

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def get_EAR(landmarks, eye_idx, w, h):
    coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_idx]
    def dist(p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))
    ear = (dist(coords[1], coords[5]) + dist(coords[2], coords[4])) / (2.0 * dist(coords[0], coords[3]))
    return ear, coords

drowsy_start = None
alarm_triggered = False

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        left_ear, left_pts = get_EAR(landmarks, LEFT_EYE, w, h)
        right_ear, right_pts = get_EAR(landmarks, RIGHT_EYE, w, h)
        avg_ear = (left_ear + right_ear) / 2.0

        for pt in left_pts + right_pts:
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)

        # Logika deteksi ngantuk
        if avg_ear < EAR_THRESH:
            if drowsy_start is None:
                drowsy_start = time.time()
            else:
                elapsed = time.time() - drowsy_start
                if elapsed > WAIT_TIME:
                    cv2.putText(frame, "BANGUN!!!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    alarm_triggered = True

                    if not playback_started:
                        video_cap = cv2.VideoCapture(video_path)
                        while True:
                            ret_v, video_frame = video_cap.read()
                            if not ret_v:
                                video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                continue
                            cv2.imshow("VIDEO PERINGATAN", video_frame)
                            if cv2.waitKey(30) & 0xFF == ord("s"):  # Tekan 's' untuk stop video
                                break
                        video_cap.release()
                        cv2.destroyWindow("VIDEO PERINGATAN")
                        playback_started = True
        else:
            drowsy_start = None
            alarm_triggered = False
            playback_started = False

        # Tampilkan EAR
        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    cv2.imshow("Deteksi Ngantuk Sederhana", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()