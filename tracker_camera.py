import cv2
import mediapipe as mp
import time
import statistics
import csv
import os
from datetime import datetime
from tkinter import messagebox

def run_camera_tracker(label_flight=None, label_height=None, label_force=None, mass_kg=70.0, push_time_s=0.25, distance_m=2.0):
    """
    Tracker salto con telecamera.
    label_flight: CTkLabel per tempo di volo
    label_height: CTkLabel per altezza in m e cm
    """
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)  # iVCam o webcam
    if not cap.isOpened():
        print("❌ Nessuna videocamera trovata.")
        return

    # Stato calibrazione (parte cliccando un pulsante on-screen)
    waiting_for_calibration = True
    calibrating = False
    baseline_hip_y = None
    baseline_feet_y = None
    calibration_values = []
    calibration_feet_values = []
    calibration_start = 0.0
    CALIBRATION_TIME = 3

    # UI OpenCV: finestra e pulsante cliccabile
    window_name = "Jump Tracker - Camera"
    cv2.namedWindow(window_name)
    # Rettangolo pulsante [x, y, w, h] (x,y verranno calcolati in base alla dimensione del frame)
    button_rect = [0, 0, 260, 60]

    def is_inside_button(px, py):
        x, y, w, h = button_rect
        return (x <= px <= x + w) and (y <= py <= y + h)

    def on_mouse(event, x, y, flags, param):
        nonlocal waiting_for_calibration, calibrating, baseline_y, calibration_values, calibration_start
        if event == cv2.EVENT_LBUTTONDOWN and waiting_for_calibration:
            if is_inside_button(x, y):
                waiting_for_calibration = False
                calibrating = True
                baseline_y = None
                calibration_values = []
                calibration_start = 0.0

    cv2.setMouseCallback(window_name, on_mouse)

    jumping = False
    min_y = None
    takeoff_time = None

    # Scala base a 2.0 m di distanza. Scala effettiva proporzionale alla distanza inserita
    BASE_DISTANCE_M = 2.0
    BASE_SCALE = 1.7
    SCALE = BASE_SCALE * (distance_m / BASE_DISTANCE_M)
    last_update = 0  # throttling GUI

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            hip_left = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
            hip_right = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
            # Piedi (foot index, più stabile per contatto a terra)
            foot_left = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_FOOT_INDEX]
            foot_right = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX]

            # Bacino: media tra le due anche se entrambe sufficientemente visibili,
            # altrimenti fallback sull'anca più visibile.
            both_visible = hip_left.visibility >= 0.5 and hip_right.visibility >= 0.5
            if both_visible:
                pelvis_y = (hip_left.y + hip_right.y) / 2.0
            else:
                use_left = hip_left.visibility >= hip_right.visibility
                hip_ref = hip_left if use_left else hip_right
                if hip_ref.visibility < 0.5:
                    cv2.putText(
                        frame,
                        "Bacino poco visibile. Mettiti di profilo e libera la vista",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow("Jump Tracker - Camera", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                    continue
                pelvis_y = hip_ref.y

            hip_y = pelvis_y

            # Piedi: media se entrambi sufficientemente visibili, altrimenti fallback
            feet_both_visible = foot_left.visibility >= 0.5 and foot_right.visibility >= 0.5
            if feet_both_visible:
                feet_y = (foot_left.y + foot_right.y) / 2.0
            else:
                use_left_foot = foot_left.visibility >= foot_right.visibility
                foot_ref = foot_left if use_left_foot else foot_right
                feet_y = foot_ref.y

            # Gestione calibrazione
            if waiting_for_calibration:
                # Aggiorna posizione pulsante in basso a sinistra rispetto al frame
                h_frame, w_frame = frame.shape[:2]
                w, h = button_rect[2], button_rect[3]
                x = 30
                y = max(10, h_frame - h - 30)
                button_rect[0], button_rect[1] = x, y

                # Disegna pulsante cliccabile
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 0), -1)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 100, 0), 2)
                cv2.putText(
                    frame,
                    "Avvia calibrazione",
                    (x + 12, y + int(h * 0.65)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
            elif calibrating:
                if calibration_start == 0.0:
                    calibration_start = time.time()
                calibration_values.append(hip_y)
                calibration_feet_values.append(feet_y)
                elapsed = time.time() - calibration_start
                cv2.putText(
                    frame,
                    f"Calibrazione... {elapsed:.1f}/{CALIBRATION_TIME}s",
                    (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                )
                if elapsed >= CALIBRATION_TIME:
                    baseline_hip_y = statistics.mean(calibration_values)
                    baseline_feet_y = statistics.mean(calibration_feet_values)
                    calibrating = False
                    print(f"Calibrazione completata! hip = {baseline_hip_y:.3f} | feet = {baseline_feet_y:.3f}")
            else:
                if not jumping:
                    if hip_y < (baseline_hip_y - 0.02):
                        jumping = True
                        min_y = hip_y
                        takeoff_time = time.time()
                        print("Take-off!")
                else:
                    if hip_y < min_y:
                        min_y = hip_y
                    # Termine salto: sia bacino che piedi tornano vicino alla baseline
                    near_hip = hip_y >= (baseline_hip_y - 0.01)
                    near_feet = feet_y >= (baseline_feet_y - 0.01)
                    if near_hip and near_feet:
                        landing_time = time.time()
                        flight_time = landing_time - takeoff_time
                        delta = baseline_hip_y - min_y
                        height_m = delta * SCALE
                        height_cm = height_m * 100

                        # Aggiorna GUI massimo 5 volte al secondo
                        now = time.time()
                        if now - last_update > 0.2:
                            if label_flight:
                                label_flight.configure(text=f"Tempo di volo: {flight_time:.2f} s")
                            if label_height:
                                label_height.configure(text=f"Altezza: {height_m:.2f} m | {height_cm:.0f} cm")
                            # Calcoli forza/impulso
                            g = 9.80665
                            v0 = (2 * g * height_m) ** 0.5 if height_m > 0 else 0.0
                            impulse = mass_kg * v0
                            avg_force = (impulse / max(push_time_s, 1e-3)) if v0 > 0 else 0.0
                            if label_force:
                                label_force.configure(text=f"Forza media: {avg_force:.0f} N | Impulso: {impulse:.1f} N·s")
                            last_update = now

                        # Salva risultati su CSV
                        csv_path = os.path.join(os.getcwd(), "jump_results.csv")
                        file_exists = os.path.exists(csv_path)
                        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
                            writer = csv.writer(f)
                            if not file_exists:
                                writer.writerow([
                                    "timestamp", "sorgente", "massa_kg", "tempo_spinta_s",
                                    "tempo_volo_s", "altezza_m", "altezza_cm", "impulso_Ns", "forza_media_N"
                                ])
                            writer.writerow([
                                datetime.now().isoformat(timespec="seconds"),
                                "camera",
                                f"{mass_kg:.2f}",
                                f"{push_time_s:.3f}",
                                f"{flight_time:.3f}",
                                f"{height_m:.3f}",
                                f"{height_cm:.0f}",
                                f"{impulse:.2f}",
                                f"{avg_force:.0f}",
                            ])

                        # Mostra popup con possibilità di ripetere
                        info = (
                            f"Tempo di volo: {flight_time:.2f} s\n"
                            f"Altezza: {height_m:.2f} m ({height_cm:.0f} cm)\n"
                            f"Impulso: {impulse:.1f} N·s\n"
                            f"Forza media: {avg_force:.0f} N\n\n"
                            f"Vuoi ripetere l'esercizio?"
                        )
                        redo = messagebox.askyesno("Risultati salto", info)

                        # Reset stato
                        jumping = False
                        min_y = None
                        takeoff_time = None

                        if redo:
                            # Richiedi nuova calibrazione
                            waiting_for_calibration = True
                            calibrating = False
                            baseline_y = None
                            calibration_values = []
                            calibration_start = 0.0
                            continue
                        else:
                            break

        # Overlay istruzioni
        cv2.putText(frame, "ESC: esci", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()