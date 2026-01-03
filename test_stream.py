from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import numpy as np
import time
import paho.mqtt.client as mqtt

#MQTT
MQTT_BROKER = "eureka.cloud.shiftr.io"
MQTT_PORT = 1883
MQTT_topic = "eureka/12345678/status"
MQTT_USER = "eureka"
mqtt_pass = "apaajalah"

mqtt_client = mqtt.Client()
mqtt_client.username_pw_set(MQTT_USER, mqtt_pass)
mqtt_client.connect(MQTT_BROKER, MQTT_PORT)

app = Flask(__name__)


EAR_THRESH = 0.25
WAIT_TIME = 2.0


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

drowsy_start = None

def get_EAR(landmarks, eye_idx, w, h):
    coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_idx]
    def dist(p1, p2): return np.linalg.norm(np.array(p1) - np.array(p2))
    ear = (dist(coords[1], coords[5]) + dist(coords[2], coords[4])) / (2.0 * dist(coords[0], coords[3]))
    return ear, coords

def generate_frames():
    global drowsy_start
    cap = cv2.VideoCapture(0)
    last_status = None  # untuk mencegah publish berulang

    while True:
        success, frame = cap.read()
        if not success:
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

            if avg_ear < EAR_THRESH:
                if drowsy_start is None:
                    drowsy_start = time.time()
                elif time.time() - drowsy_start > WAIT_TIME:
                #    cv2.putText(frame, "BANGUN!!!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    if last_status != "Drowsy":
                        mqtt_client.publish(MQTT_topic, "Drowsy Alert!")
                        last_status = "Drowsy"
            else:
                if last_status != "Tracking":
                    mqtt_client.publish(MQTT_topic, "Tracking")
                    last_status = "Tracking"
                drowsy_start = None

          #  cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        else:
            if last_status != "None":
                mqtt_client.publish(MQTT_topic, "None")
                last_status = "None"
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)