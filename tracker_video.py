import cv2
import mediapipe as mp
import time
import statistics
import csv
import os
from datetime import datetime
from tkinter import messagebox

def run_video_tracker(video_path, label_flight=None, label_height=None, label_force=None, mass_kg=70.0, push_time_s=0.25, distance_m=2.0):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Impossibile aprire il video.")
        return False

    # Stato calibrazione
    waiting_for_calibration = True  # richiede tasto per iniziare
    calibrating = False
    baseline_hip_y = None
    baseline_feet_y = None
    calibration_values = []
    calibration_feet_values = []
    calibration_start = 0.0
    CALIBRATION_TIME = 2

    jumping = False
    min_y = None
    takeoff_time = None

    BASE_DISTANCE_M = 2.0
    BASE_SCALE = 1.7
    SCALE = BASE_SCALE * (distance_m / BASE_DISTANCE_M)

    # Setup finestra e scaling con aspect ratio preservato (senza tagli)
    window_name = "Jump Tracker - Video"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    DISPLAY_MAX_W = 1280
    DISPLAY_MAX_H = 720

    def scale_with_aspect(image, max_w, max_h):
        h, w = image.shape[:2]
        scale = min(max_w / w, max_h / h)
        if scale >= 1.0:
            return image
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Stato riproduzione: avvia in pausa (non riprodurre automaticamente)
    paused = True
    last_frame = None
    rendered_frame = None  # cache del frame renderizzato quando in pausa
    # Pulsante pausa/riprendi su frame visualizzato (coordinate calcolate dopo scaling)
    button_rect = [30, 30, 200, 50]  # x, y, w, h in display coords

    def is_inside_button(px, py):
        x, y, w, h = button_rect
        return (x <= px <= x + w) and (y <= py <= y + h)

    def on_mouse(event, x, y, flags, param):
        nonlocal paused
        if event == cv2.EVENT_LBUTTONDOWN:
            if is_inside_button(x, y):
                paused = not paused

    cv2.setMouseCallback(window_name, on_mouse)

    redo = False
    while True:
        if not paused:
            success, frame = cap.read()
            if not success:
                break
            last_frame = frame
            rendered_frame = None  # invalida cache quando si riproduce
        else:
            # Mantieni l'ultimo frame quando in pausa
            if last_frame is None:
                success, frame = cap.read()
                if not success:
                    break
                last_frame = frame
            frame = last_frame

            # Se abbiamo già un frame renderizzato, mostra direttamente senza rieseguire Mediapipe (solo se NON stiamo calibrando)
            if rendered_frame is not None and not calibrating:
                display = scale_with_aspect(rendered_frame, DISPLAY_MAX_W, DISPLAY_MAX_H)
                # Disegna pulsante pausa/riprendi su display
                h_disp, w_disp = display.shape[:2]
                button_rect[0] = 20
                button_rect[2] = 200
                button_rect[3] = 50
                button_rect[1] = max(10, h_disp - button_rect[3] - 20)
                x, y, w_b, h_b = button_rect
                cv2.rectangle(display, (x, y), (x + w_b, y + h_b), (40, 40, 40), -1)
                cv2.rectangle(display, (x, y), (x + w_b, y + h_b), (200, 200, 200), 2)
                label = "Riprendi" if paused else "Pausa"
                cv2.putText(display, label, (x + 16, y + int(h_b * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(display, "ESC: scegli nuovo video", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                cv2.imshow(window_name, display)
                key = cv2.waitKey(20) & 0xFF
                if key in (32, ord('p'), ord('P')):
                    paused = not paused
                if key in (ord('c'), ord('C')) and waiting_for_calibration and paused:
                    # Avvia calibrazione in pausa (non riprendere)
                    waiting_for_calibration = False
                    calibrating = True
                    baseline_y = None
                    calibration_values = []
                    calibration_start = 0.0
                    rendered_frame = None  # forza ricalcolo overlay
                if key == 27:
                    redo = True
                    break
                continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            hip_left = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
            hip_right = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
            foot_left = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_FOOT_INDEX]
            foot_right = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX]

            # Bacino: media tra le due anche se entrambe visibili; altrimenti fallback su quella più visibile
            both_visible = hip_left.visibility >= 0.5 and hip_right.visibility >= 0.5
            if both_visible:
                pelvis_y = (hip_left.y + hip_right.y) / 2.0
            else:
                use_left = hip_left.visibility >= hip_right.visibility
                hip_ref = hip_left if use_left else hip_right
                if hip_ref.visibility < 0.5:
                    cv2.putText(frame, "Bacino poco visibile nel video. Vista laterale consigliata", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    # Se in pausa, memorizza una sola volta il frame renderizzato
                    if paused:
                        rendered_frame = frame.copy()
                    display = scale_with_aspect(frame if not paused else rendered_frame, DISPLAY_MAX_W, DISPLAY_MAX_H)
                    # Disegna pulsante pausa/riprendi su display
                    h_disp, w_disp = display.shape[:2]
                    button_rect[0] = 20
                    button_rect[2] = 200
                    button_rect[3] = 50
                    button_rect[1] = max(10, h_disp - button_rect[3] - 20)
                    x, y, w_b, h_b = button_rect
                    cv2.rectangle(display, (x, y), (x + w_b, y + h_b), (40, 40, 40), -1)
                    cv2.rectangle(display, (x, y), (x + w_b, y + h_b), (200, 200, 200), 2)
                    label = "Riprendi" if paused else "Pausa"
                    cv2.putText(display, label, (x + 16, y + int(h_b * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.imshow(window_name, display)
                    key = cv2.waitKey(20) & 0xFF
                    if key == 27:
                        redo = True
                        break
                    if key in (32, ord('p'), ord('P')):
                        paused = not paused
                    continue
                pelvis_y = hip_ref.y

            hip_y = pelvis_y
            # Piedi
            feet_both_visible = foot_left.visibility >= 0.5 and foot_right.visibility >= 0.5
            if feet_both_visible:
                feet_y = (foot_left.y + foot_right.y) / 2.0
            else:
                use_left_foot = foot_left.visibility >= foot_right.visibility
                foot_ref = foot_left if use_left_foot else foot_right
                feet_y = foot_ref.y

            # Gestione calibrazione (avviabile solo con video in pausa)
            if waiting_for_calibration:
                if paused:
                    cv2.putText(frame, "Premi C per avviare calibrazione", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                else:
                    cv2.putText(frame, "Metti in pausa (Space/P) per calibrare", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            elif calibrating:
                if calibration_start == 0.0:
                    calibration_start = time.time()
                calibration_values.append(hip_y)
                calibration_feet_values.append(feet_y)
                elapsed_cal = time.time() - calibration_start
                cv2.putText(frame, f"Calibrazione... {elapsed_cal:.1f}/{CALIBRATION_TIME}s", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                if elapsed_cal >= CALIBRATION_TIME:
                    baseline_hip_y = statistics.mean(calibration_values)
                    baseline_feet_y = statistics.mean(calibration_feet_values)
                    calibrating = False
                    paused = True  # resta in pausa al termine della calibrazione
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
                    near_hip = hip_y >= (baseline_hip_y - 0.01)
                    near_feet = feet_y >= (baseline_feet_y - 0.01)
                    if near_hip and near_feet:
                        landing_time = time.time()
                        flight_time = landing_time - takeoff_time
                        delta = baseline_hip_y - min_y
                        height_m = delta * SCALE
                        height_cm = height_m * 100

                        if label_flight:
                            label_flight.configure(text=f"Tempo di volo: {flight_time:.2f} s")
                        if label_height:
                            label_height.configure(text=f"Altezza: {height_m:.2f} m | {height_cm:.0f} cm")
                        g = 9.80665
                        v0 = (2 * g * height_m) ** 0.5 if height_m > 0 else 0.0
                        impulse = mass_kg * v0
                        avg_force = (impulse / max(push_time_s, 1e-3)) if v0 > 0 else 0.0
                        if label_force:
                            label_force.configure(text=f"Forza media: {avg_force:.0f} N | Impulso: {impulse:.1f} N·s")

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
                                "video",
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
                            f"Vuoi rifare l'analisi del video?"
                        )
                        redo = messagebox.askyesno("Risultati salto", info)

                        jumping = False
                        min_y = None
                        takeoff_time = None

                        if redo:
                            # Riavvolgi e richiedi nuova calibrazione
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            waiting_for_calibration = True
                            calibrating = False
                            baseline_y = None
                            calibration_values = []
                            calibration_start = 0.0
                            continue
                        else:
                            break

        # Overlay istruzioni
        cv2.putText(frame, "ESC: scegli nuovo video", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        # Se in pausa, memorizza il frame renderizzato (prima volta)
        if paused and rendered_frame is None:
            rendered_frame = frame.copy()
        base_frame = frame if not paused else rendered_frame
        display = scale_with_aspect(base_frame, DISPLAY_MAX_W, DISPLAY_MAX_H)
        # Aggiorna e disegna pulsante pausa/riprendi su display
        h_disp, w_disp = display.shape[:2]
        button_rect[0] = 20
        button_rect[2] = 200
        button_rect[3] = 50
        button_rect[1] = max(10, h_disp - button_rect[3] - 20)
        x, y, w_b, h_b = button_rect
        cv2.rectangle(display, (x, y), (x + w_b, y + h_b), (40, 40, 40), -1)
        cv2.rectangle(display, (x, y), (x + w_b, y + h_b), (200, 200, 200), 2)
        label = "Riprendi" if paused else "Pausa"
        cv2.putText(display, label, (x + 16, y + int(h_b * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord('c'), ord('C')) and waiting_for_calibration and paused:
            # Avvia calibrazione solo se in pausa; NON riprendere la riproduzione
            waiting_for_calibration = False
            calibrating = True
            baseline_y = None
            calibration_values = []
            calibration_start = 0.0
            rendered_frame = None
        if key in (32, ord('p'), ord('P')):
            paused = not paused
        if key == 27:  # ESC per selezionare subito un nuovo video
            redo = True
            break

    cap.release()
    cv2.destroyAllWindows()
    return redo
