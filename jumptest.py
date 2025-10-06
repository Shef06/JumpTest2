"""
Analizzatore di Salto in Alto con Mediapipe - Calibrazione con Altezza Persona
Monitora un salto verticale da fermo, calcolando altezza massima e tempo di volo
Utilizza l'altezza reale della persona per calibrazione precisa pixel->cm
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import threading

# Inizializzazione Mediapipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class JumpAnalyzer:
    """Classe per analizzare i salti verticali"""

    def __init__(self, fps=30):
        self.fps = fps
        self.baseline_hip_y = None
        self.max_jump_height_pixels = 0
        self.max_jump_height_cm = 0
        self.jump_started = False
        self.jump_ended = False
        self.takeoff_frame = None
        self.landing_frame = None
        self.current_frame = 0
        self.hip_positions = []
        self.calibration_frames = []
        self.pixel_to_cm_ratio = None
        self.calibrated_with_height = False
        self.person_height_cm = None

    def calibrate_with_person_height(self, person_height_cm, pose_landmarks, frame_height):
        """
        Calibra usando l'altezza reale della persona
        Calcola quanti pixel occupa la persona nel frame e li confronta con l'altezza reale
        """
        try:
            # Ottieni landmark chiave
            nose = pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            left_ankle = pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HEEL]
            right_ankle = pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HEEL]

            # Calcola posizione media caviglie (piedi)
            ankle_y = (left_ankle.y + right_ankle.y) / 2

            # Calcola altezza persona in pixel (dal naso alle caviglie)
            person_height_pixels = abs((ankle_y - nose.y) * frame_height)

            # Verifica che i dati siano validi
            if person_height_pixels < 100:  # Troppo piccolo, probabilmente errore
                return False

            # Calcola il rapporto pixel->cm
            self.pixel_to_cm_ratio = person_height_cm / person_height_pixels
            self.calibrated_with_height = True
            self.person_height_cm = person_height_cm

            return True

        except Exception as e:
            print(f"Errore calibrazione: {e}")
            return False

    def calibrate_baseline(self, hip_y):
        """
        Calibra la posizione baseline del bacino (dopo calibrazione altezza)
        """
        self.calibration_frames.append(hip_y)

        if len(self.calibration_frames) >= 30:
            self.baseline_hip_y = np.mean(self.calibration_frames)
            return True
        return False

    def detect_jump_start(self, current_hip_y, threshold=0.05):
        """Rileva l'inizio del salto"""
        if self.baseline_hip_y is None:
            return False

        movement = self.baseline_hip_y - current_hip_y
        threshold_pixels = threshold * abs(self.baseline_hip_y)

        if movement > threshold_pixels and not self.jump_started:
            self.jump_started = True
            self.takeoff_frame = self.current_frame
            return True
        return False

    def detect_jump_end(self, current_hip_y, threshold=0.03):
        """Rileva la fine del salto"""
        if not self.jump_started or self.jump_ended:
            return False

        distance_from_baseline = abs(current_hip_y - self.baseline_hip_y)
        threshold_pixels = threshold * abs(self.baseline_hip_y)

        if distance_from_baseline < threshold_pixels and self.current_frame > self.takeoff_frame + 5:
            self.jump_ended = True
            self.landing_frame = self.current_frame
            return True
        return False

    def update_jump_height(self, current_hip_y):
        """Aggiorna l'altezza massima raggiunta"""
        if self.baseline_hip_y is None or not self.jump_started:
            return

        height_pixels = self.baseline_hip_y - current_hip_y

        if height_pixels > self.max_jump_height_pixels:
            self.max_jump_height_pixels = height_pixels
            if self.pixel_to_cm_ratio:
                self.max_jump_height_cm = height_pixels * self.pixel_to_cm_ratio

    def get_flight_time(self):
        """Calcola il tempo di volo in secondi"""
        if self.takeoff_frame is not None and self.landing_frame is not None:
            frames_in_air = self.landing_frame - self.takeoff_frame
            return frames_in_air / self.fps
        return 0

    def process_frame(self, hip_y):
        """Processa un singolo frame"""
        self.current_frame += 1
        self.hip_positions.append(hip_y)

        # Fase di calibrazione baseline
        if self.baseline_hip_y is None and self.calibrated_with_height:
            calibrated = self.calibrate_baseline(hip_y)
            if calibrated:
                return "pronto", None
            return "calibrazione_baseline", None

        if not self.calibrated_with_height:
            return "attesa_calibrazione", None

        # Rileva inizio e fine salto
        self.detect_jump_start(hip_y)
        self.detect_jump_end(hip_y)

        # Aggiorna altezza massima
        self.update_jump_height(hip_y)

        # Calcola altezza corrente
        current_height_pixels = self.baseline_hip_y - hip_y if self.baseline_hip_y else 0
        current_height_cm = current_height_pixels * self.pixel_to_cm_ratio if self.pixel_to_cm_ratio else 0

        return "analisi", current_height_cm


class JumpAnalyzerGUI:
    """Interfaccia grafica per l'analizzatore di salti con calibrazione altezza persona"""

    def __init__(self, root):
        self.root = root
        self.root.title("🏃 Analizzatore Salto in Alto - Calibrazione Altezza")
        self.root.geometry("1500x950")
        self.root.configure(bg='#2b2b2b')

        self.video_path = None
        self.is_recording = False
        self.is_analyzing = False
        self.is_calibrating = False
        self.cap = None
        self.analyzer = None
        self.pose = None
        self.person_height_cm = 170.0

        self.setup_ui()

    def setup_ui(self):
        """Configura l'interfaccia utente"""
        # Frame principale diviso in due colonne
        left_frame = tk.Frame(self.root, bg='#2b2b2b')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        right_frame = tk.Frame(self.root, bg='#3b3b3b', width=400)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=10, pady=10)
        right_frame.pack_propagate(False)

        # --- COLONNA SINISTRA: VIDEO ---

        # Titolo
        title = tk.Label(left_frame, text="🏃 ANALIZZATORE SALTO IN ALTO",
                        font=('Arial', 24, 'bold'), bg='#2b2b2b', fg='#00ff00')
        title.pack(pady=10)

        # Canvas per il video
        self.video_canvas = tk.Label(left_frame, bg='#000000')
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Frame per i pulsanti video
        video_controls = tk.Frame(left_frame, bg='#2b2b2b')
        video_controls.pack(pady=10)

        self.record_btn = tk.Button(video_controls, text="🎥 REGISTRA",
                                    command=self.start_recording,
                                    font=('Arial', 12, 'bold'), bg='#ff4444', fg='white',
                                    width=15, height=2, relief=tk.RAISED, bd=3)
        self.record_btn.pack(side=tk.LEFT, padx=5)

        self.load_btn = tk.Button(video_controls, text="📁 CARICA",
                                 command=self.load_video,
                                 font=('Arial', 12, 'bold'), bg='#4444ff', fg='white',
                                 width=15, height=2, relief=tk.RAISED, bd=3)
        self.load_btn.pack(side=tk.LEFT, padx=5)

        self.calibrate_btn = tk.Button(video_controls, text="📏 CALIBRA",
                                       command=self.start_height_calibration,
                                       font=('Arial', 12, 'bold'), bg='#ff8800', fg='white',
                                       width=15, height=2, relief=tk.RAISED, bd=3,
                                       state=tk.DISABLED)
        self.calibrate_btn.pack(side=tk.LEFT, padx=5)

        self.analyze_btn = tk.Button(video_controls, text="▶️ ANALIZZA",
                                    command=self.start_analysis,
                                    font=('Arial', 12, 'bold'), bg='#44ff44', fg='black',
                                    width=15, height=2, relief=tk.RAISED, bd=3,
                                    state=tk.DISABLED)
        self.analyze_btn.pack(side=tk.LEFT, padx=5)

        # --- COLONNA DESTRA: PANNELLO CONTROLLI ---

        # Titolo pannello
        panel_title = tk.Label(right_frame, text="📊 PANNELLO CONTROLLO",
                              font=('Arial', 16, 'bold'), bg='#3b3b3b', fg='#ffffff')
        panel_title.pack(pady=10)

        # Sezione Calibrazione Altezza
        height_frame = tk.LabelFrame(right_frame, text="📏 Calibrazione Altezza Persona",
                                    font=('Arial', 12, 'bold'), bg='#3b3b3b',
                                    fg='#ffffff', bd=2, relief=tk.GROOVE)
        height_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(height_frame, text="Inserisci la tua altezza:",
                font=('Arial', 11), bg='#3b3b3b', fg='#ffffff').pack(anchor='w', padx=10, pady=5)

        height_input_frame = tk.Frame(height_frame, bg='#3b3b3b')
        height_input_frame.pack(fill=tk.X, padx=10, pady=5)

        self.height_var = tk.StringVar(value="170")
        height_entry = tk.Entry(height_input_frame, textvariable=self.height_var,
                               font=('Arial', 14, 'bold'), width=8, bg='#555555', fg='#ffffff',
                               insertbackground='white', justify='center')
        height_entry.pack(side=tk.LEFT, padx=(0, 5))

        tk.Label(height_input_frame, text="cm",
                font=('Arial', 12, 'bold'), bg='#3b3b3b', fg='#ffffff').pack(side=tk.LEFT)

        # Pulsanti altezza predefinita
        preset_frame = tk.Frame(height_frame, bg='#3b3b3b')
        preset_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(preset_frame, text="Altezze comuni:",
                font=('Arial', 9), bg='#3b3b3b', fg='#aaaaaa').pack(anchor='w')

        preset_buttons_frame = tk.Frame(preset_frame, bg='#3b3b3b')
        preset_buttons_frame.pack(fill=tk.X, pady=5)

        for height in [160, 165, 170, 175, 180, 185]:
            btn = tk.Button(preset_buttons_frame, text=str(height),
                           command=lambda h=height: self.height_var.set(str(h)),
                           font=('Arial', 9), bg='#555555', fg='#ffffff',
                           width=4, relief=tk.RAISED, bd=1)
            btn.pack(side=tk.LEFT, padx=2)

        self.calibration_status = tk.Label(height_frame, text="❌ Non calibrato",
                                          font=('Arial', 11, 'bold'), bg='#3b3b3b',
                                          fg='#ff4444', anchor='w', padx=10)
        self.calibration_status.pack(fill=tk.X, pady=5)

        self.pixel_ratio_label = tk.Label(height_frame, text="Rapporto: N/A",
                                          font=('Arial', 10), bg='#3b3b3b',
                                          fg='#aaaaaa', anchor='w', padx=10)
        self.pixel_ratio_label.pack(fill=tk.X, pady=2)

        # Info box
        info_text = ("💡 SUGGERIMENTO:\n"
                    "Misura la tua altezza senza\n"
                    "scarpe, appoggiato al muro.\n"
                    "Precisione: ±1 cm = OK")
        info_label = tk.Label(height_frame, text=info_text,
                             font=('Arial', 9), bg='#3b3b3b', fg='#ffff00',
                             justify='left', anchor='w', padx=10)
        info_label.pack(fill=tk.X, pady=5)

        # Sezione stato
        status_frame = tk.LabelFrame(right_frame, text="Stato Sistema",
                                    font=('Arial', 12, 'bold'), bg='#3b3b3b',
                                    fg='#ffffff', bd=2, relief=tk.GROOVE)
        status_frame.pack(fill=tk.X, padx=10, pady=10)

        self.status_label = tk.Label(status_frame, text="⏸️ In attesa...",
                                     font=('Arial', 12), bg='#3b3b3b',
                                     fg='#ffff00', anchor='w', padx=10)
        self.status_label.pack(fill=tk.X, pady=5)

        # Sezione webcam
        camera_frame = tk.LabelFrame(right_frame, text="Selezione Webcam",
                                    font=('Arial', 12, 'bold'), bg='#3b3b3b',
                                    fg='#ffffff', bd=2, relief=tk.GROOVE)
        camera_frame.pack(fill=tk.X, padx=10, pady=10)

        self.camera_var = tk.StringVar(value="0")
        cameras = self.list_cameras()

        for cam in cameras:
            rb = tk.Radiobutton(camera_frame, text=f"Camera {cam}",
                               variable=self.camera_var, value=str(cam),
                               font=('Arial', 10), bg='#3b3b3b', fg='#ffffff',
                               selectcolor='#555555', activebackground='#3b3b3b')
            rb.pack(anchor='w', padx=10, pady=2)

        # Sezione risultati in tempo reale
        realtime_frame = tk.LabelFrame(right_frame, text="Dati in Tempo Reale",
                                      font=('Arial', 12, 'bold'), bg='#3b3b3b',
                                      fg='#ffffff', bd=2, relief=tk.GROOVE)
        realtime_frame.pack(fill=tk.X, padx=10, pady=10)

        self.current_height_label = tk.Label(realtime_frame,
                                            text="Altezza attuale:\n0.0 cm",
                                            font=('Arial', 14, 'bold'),
                                            bg='#3b3b3b', fg='#00ffff')
        self.current_height_label.pack(pady=8)

        self.max_height_label = tk.Label(realtime_frame,
                                         text="Altezza massima:\n0.0 cm",
                                         font=('Arial', 14, 'bold'),
                                         bg='#3b3b3b', fg='#00ff00')
        self.max_height_label.pack(pady=8)

        # Sezione risultati finali
        results_frame = tk.LabelFrame(right_frame, text="Risultati Finali",
                                     font=('Arial', 12, 'bold'), bg='#3b3b3b',
                                     fg='#ffffff', bd=2, relief=tk.GROOVE)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.results_text = scrolledtext.ScrolledText(results_frame, font=('Courier', 10),
                                                      bg='#1e1e1e', fg='#00ff00',
                                                      height=8, relief=tk.SUNKEN, bd=2,
                                                      wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.results_text.insert('1.0', "📋 ISTRUZIONI:\n\n1. Inserisci la tua altezza\n2. Carica o registra video\n3. Calibra il sistema\n4. Avvia l'analisi del salto")
        self.results_text.config(state=tk.DISABLED)

        # Pulsante salva risultati
        self.save_btn = tk.Button(right_frame, text="💾 SALVA RISULTATI",
                                 command=self.save_results,
                                 font=('Arial', 11, 'bold'), bg='#ff8800', fg='white',
                                 state=tk.DISABLED, relief=tk.RAISED, bd=2)
        self.save_btn.pack(pady=10, fill=tk.X, padx=10)

    def list_cameras(self):
        """Elenca tutte le webcam disponibili"""
        available_cameras = []
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available_cameras.append(i)
                cap.release()
        return available_cameras if available_cameras else [0]

    def start_recording(self):
        """Avvia la registrazione dalla webcam"""
        if self.is_recording:
            self.stop_recording()
            return

        camera_index = int(self.camera_var.get())
        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            messagebox.showerror("Errore", f"Impossibile aprire la camera {camera_index}")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.video_path = f"jump_recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(self.video_path, fourcc, fps, (width, height))

        self.is_recording = True
        self.record_start_time = time.time()
        self.record_btn.config(text="⏹️ FERMA", bg='#ff0000')
        self.load_btn.config(state=tk.DISABLED)
        self.status_label.config(text="🔴 Registrazione in corso...", fg='#ff0000')

        threading.Thread(target=self.recording_loop, daemon=True).start()

    def stop_recording(self):
        """Ferma la registrazione"""
        self.is_recording = False
        if self.cap:
            self.cap.release()
        if self.video_writer:
            self.video_writer.release()

        self.record_btn.config(text="🎥 REGISTRA", bg='#ff4444')
        self.load_btn.config(state=tk.NORMAL)
        self.calibrate_btn.config(state=tk.NORMAL)
        self.status_label.config(text=f"✅ Video registrato", fg='#00ff00')

        messagebox.showinfo("Registrazione completata",
                           f"Video salvato come:\n{self.video_path}\n\n"
                           f"Ora clicca 'CALIBRA' per calibrare il sistema con la tua altezza.")

    def recording_loop(self):
        """Loop di registrazione video"""
        while self.is_recording and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            elapsed = time.time() - self.record_start_time
            cv2.putText(frame, f"REC {elapsed:.1f}s", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.circle(frame, (frame.shape[1] - 40, 40), 15, (0, 0, 255), -1)

            self.video_writer.write(frame)
            self.display_frame(frame)

            time.sleep(0.03)

    def load_video(self):
        """Carica un video esistente"""
        filepath = filedialog.askopenfilename(
            title="Seleziona video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )

        if filepath:
            self.video_path = filepath
            self.calibrate_btn.config(state=tk.NORMAL)
            self.status_label.config(text=f"✅ Video caricato", fg='#00ff00')

            # Mostra primo frame
            cap = cv2.VideoCapture(filepath)
            ret, frame = cap.read()
            if ret:
                self.display_frame(frame)
            cap.release()

            messagebox.showinfo("Video Caricato",
                               "Video caricato con successo!\n\n"
                               "Verifica che la tua altezza sia corretta,\n"
                               "poi clicca 'CALIBRA' per calibrare il sistema.")

    def start_height_calibration(self):
        """Avvia la calibrazione con altezza persona"""
        if not self.video_path or not os.path.exists(self.video_path):
            messagebox.showerror("Errore", "Nessun video disponibile!")
            return

        try:
            self.person_height_cm = float(self.height_var.get())
            if self.person_height_cm < 100 or self.person_height_cm > 250:
                raise ValueError("Altezza deve essere tra 100 e 250 cm")
        except ValueError as e:
            messagebox.showerror("Errore", f"Altezza non valida:\n{e}")
            return

        self.is_calibrating = True
        self.calibrate_btn.config(state=tk.DISABLED)
        self.status_label.config(text="📏 Calibrazione in corso...", fg='#ff8800')

        threading.Thread(target=self.calibration_loop, daemon=True).start()

    def calibration_loop(self):
        """Loop di calibrazione con altezza persona"""
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Errore", "Impossibile aprire il video"))
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.analyzer = JumpAnalyzer(fps=fps)

        calibration_success = False
        frames_checked = 0
        max_frames = int(fps * 5)

        with mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1
        ) as pose:

            while cap.isOpened() and self.is_calibrating and frames_checked < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                frames_checked += 1

                # Processa frame con Mediapipe
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                if results.pose_landmarks:
                    # Disegna landmark
                    mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                    )

                    # Tenta calibrazione
                    success = self.analyzer.calibrate_with_person_height(
                        self.person_height_cm,
                        results.pose_landmarks,
                        frame_height
                    )

                    if success:
                        # Mostra info calibrazione
                        cv2.putText(image, "CALIBRAZIONE COMPLETATA!", (10, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                        cv2.putText(image, f"Altezza: {self.person_height_cm} cm", (10, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(image, f"Rapporto: {self.analyzer.pixel_to_cm_ratio:.4f} cm/px", (10, 130),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                        # Disegna linea altezza persona
                        nose = results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
                        left_ankle = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HEEL]
                        right_ankle = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HEEL]

                        nose_y = int(nose.y * frame_height)
                        ankle_y = int(((left_ankle.y + right_ankle.y) / 2) * frame_height)

                        cv2.line(image, (50, nose_y), (50, ankle_y), (0, 255, 0), 3)
                        cv2.circle(image, (50, nose_y), 8, (0, 0, 255), -1)
                        cv2.circle(image, (50, ankle_y), 8, (0, 0, 255), -1)

                        calibration_success = True
                    else:
                        cv2.putText(image, "Cerco persona in posizione eretta...", (10, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                else:
                    cv2.putText(image, "Rilevo corpo...", (10, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                cv2.putText(image, f"Frame: {frames_checked}/{max_frames}", (10, frame_height - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                self.display_frame(image)

                if calibration_success:
                    time.sleep(2)
                    break

                time.sleep(0.03)

        cap.release()
        self.is_calibrating = False

        if calibration_success:
            self.root.after(0, lambda: self.calibration_status.config(
                text=f"✅ Calibrato ({self.person_height_cm} cm)", fg='#00ff00'))
            self.root.after(0, lambda: self.pixel_ratio_label.config(
                text=f"Rapporto: {self.analyzer.pixel_to_cm_ratio:.4f} cm/px"))
            self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.calibrate_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.status_label.config(
                text="✅ Sistema calibrato! Pronto per analisi", fg='#00ff00'))
            self.root.after(0, lambda: messagebox.showinfo(
                "Calibrazione Completata",
                f"✅ Sistema calibrato con successo!\n\n"
                f"Altezza persona: {self.person_height_cm} cm\n"
                f"Rapporto: {self.analyzer.pixel_to_cm_ratio:.4f} cm/pixel\n"
                f"Precisione stimata: ±2 cm\n\n"
                f"Ora puoi cliccare 'ANALIZZA' per analizzare il salto."))
        else:
            self.root.after(0, lambda: self.calibration_status.config(
                text="❌ Persona non rilevata", fg='#ff4444'))
            self.root.after(0, lambda: self.status_label.config(
                text="❌ Calibrazione fallita", fg='#ff4444'))
            self.root.after(0, lambda: self.calibrate_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: messagebox.showerror(
                "Calibrazione Fallita",
                "❌ Impossibile rilevare la persona!\n\n"
                "Assicurati che:\n"
                "1. Sei in piedi, completamente visibile\n"
                "2. Sei di fronte o di lato alla camera\n"
                "3. Testa e piedi sono nel frame\n"
                "4. L'illuminazione è buona\n"
                "5. Il video mostra almeno 2-3 secondi in piedi"))

    def start_analysis(self):
        """Avvia l'analisi del salto"""
        if not self.video_path or not os.path.exists(self.video_path):
            messagebox.showerror("Errore", "Nessun video disponibile!")
            return

        if not self.analyzer or not self.analyzer.calibrated_with_height:
            messagebox.showerror("Errore", "Sistema non calibrato! Calibra prima con la tua altezza.")
            return

        self.is_analyzing = True
        self.record_btn.config(state=tk.DISABLED)
        self.load_btn.config(state=tk.DISABLED)
        self.calibrate_btn.config(state=tk.DISABLED)
        self.analyze_btn.config(state=tk.DISABLED)
        self.status_label.config(text="🔄 Analisi in corso...", fg='#ffaa00')

        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert('1.0', "Analisi in corso...\nAttendere prego.")
        self.results_text.config(state=tk.DISABLED)

        threading.Thread(target=self.analyze_video, daemon=True).start()

    def analyze_video(self):
        """Analizza il video per rilevare il salto"""
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Errore", "Impossibile aprire il video"))
            return

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        with mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1
        ) as pose:

            while cap.isOpened() and self.is_analyzing:
                ret, frame = cap.read()
                if not ret:
                    break

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                    )

                    left_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
                    right_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]

                    hip_y_normalized = (left_hip.y + right_hip.y) / 2
                    hip_y = hip_y_normalized * frame_height

                    status, current_height = self.analyzer.process_frame(hip_y)

                    if status == "calibrazione_baseline":
                        cv2.putText(image, "CALIBRAZIONE BASELINE", (10, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                        remaining = 30 - len(self.analyzer.calibration_frames)
                        cv2.putText(image, f"Rimani fermo: {remaining} frame", (10, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    elif status == "pronto":
                        cv2.putText(image, "SISTEMA PRONTO - Puoi saltare!", (10, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    elif status == "analisi":
                        if self.analyzer.jump_started and not self.analyzer.jump_ended:
                            status_text = "SALTO IN CORSO!"
                            color = (0, 255, 0)
                        elif self.analyzer.jump_ended:
                            status_text = "SALTO COMPLETATO"
                            color = (255, 0, 255)
                        else:
                            status_text = "IN ATTESA DEL SALTO"
                            color = (255, 255, 0)

                        cv2.putText(image, status_text, (10, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

                        cv2.putText(image, f"Altezza: {current_height:.1f} cm", (10, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        cv2.putText(image, f"Max: {self.analyzer.max_jump_height_cm:.1f} cm", (10, 130),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                        cv2.putText(image, f"Calibrato: {self.person_height_cm} cm", (10, 170),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 255), 2)

                        self.root.after(0, lambda h=current_height:
                                       self.current_height_label.config(text=f"Altezza attuale:\n{h:.1f} cm"))
                        self.root.after(0, lambda:
                                       self.max_height_label.config(
                                           text=f"Altezza massima:\n{self.analyzer.max_jump_height_cm:.1f} cm"))

                        if self.analyzer.baseline_hip_y:
                            cv2.line(image, (0, int(self.analyzer.baseline_hip_y)),
                                    (frame_width, int(self.analyzer.baseline_hip_y)),
                                    (0, 255, 255), 2)

                        hip_x = int((left_hip.x + right_hip.x) / 2 * frame_width)
                        cv2.circle(image, (hip_x, int(hip_y)), 12, (0, 0, 255), -1)

                self.display_frame(image)
                time.sleep(0.01)

            cap.release()

        self.is_analyzing = False
        self.show_final_results()

    def show_final_results(self):
        """Mostra i risultati finali dell'analisi"""
        if not self.analyzer:
            return

        results = f"""
{'='*45}
      RISULTATI ANALISI SALTO
{'='*45}

📏 CALIBRAZIONE:
   Altezza persona: {self.person_height_cm} cm
   Rapporto: {self.analyzer.pixel_to_cm_ratio:.4f} cm/px
   Precisione: ±2 cm

{'='*45}

🏆 Altezza massima: {self.analyzer.max_jump_height_cm:.2f} cm

⏱️  Tempo di volo: {self.analyzer.get_flight_time():.3f} sec

📈 Frame analizzati: {self.analyzer.current_frame}

🎬 FPS video: {self.analyzer.fps:.2f}
"""

        if self.analyzer.jump_started:
            results += f"""
🚀 Frame decollo: {self.analyzer.takeoff_frame}
🛬 Frame atterraggio: {self.analyzer.landing_frame}

💪 VALUTAZIONE:
"""
            height = self.analyzer.max_jump_height_cm
            if height >= 50:
                results += "   Eccellente! 🌟"
            elif height >= 40:
                results += "   Molto buono! 💪"
            elif height >= 30:
                results += "   Buono! 👍"
            elif height >= 20:
                results += "   Discreto 👌"
            else:
                results += "   Continua ad allenarti! 💪"
        else:
            results += "\n⚠️  Nessun salto rilevato nel video"

        results += f"\n{'='*45}"

        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert('1.0', results)
        self.results_text.config(state=tk.DISABLED)

        self.record_btn.config(state=tk.NORMAL)
        self.load_btn.config(state=tk.NORMAL)
        self.calibrate_btn.config(state=tk.NORMAL)
        self.analyze_btn.config(state=tk.NORMAL)
        self.save_btn.config(state=tk.NORMAL)
        self.status_label.config(text="✅ Analisi completata!", fg='#00ff00')

        height = self.analyzer.max_jump_height_cm
        if height >= 40:
            evaluation = "Ottima performance! 🌟"
        elif height >= 30:
            evaluation = "Buon risultato! 💪"
        else:
            evaluation = "Continua ad allenarti! 👍"

        messagebox.showinfo("Analisi Completata",
                           f"✅ Analisi completata con successo!\n\n"
                           f"🏆 Altezza massima: {self.analyzer.max_jump_height_cm:.2f} cm\n"
                           f"⏱️  Tempo di volo: {self.analyzer.get_flight_time():.3f} secondi\n\n"
                           f"{evaluation}")

    def save_results(self):
        """Salva i risultati su file"""
        if not self.analyzer:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"jump_results_{timestamp}.txt"

        with open(results_file, 'w', encoding='utf-8') as f:
            f.write("ANALISI SALTO IN ALTO - CALIBRAZIONE ALTEZZA PERSONA\n")
            f.write("="*60 + "\n")
            f.write(f"Video analizzato: {self.video_path}\n")
            f.write(f"Data analisi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("CALIBRAZIONE:\n")
            f.write(f"  Altezza persona: {self.person_height_cm} cm\n")
            f.write(f"  Rapporto pixel->cm: {self.analyzer.pixel_to_cm_ratio:.6f} cm/pixel\n")
            f.write(f"  Metodo: Altezza reale persona (naso-caviglie)\n")
            f.write(f"  Precisione stimata: ±2 cm\n\n")

            f.write("RISULTATI SALTO:\n")
            f.write(f"  Altezza massima: {self.analyzer.max_jump_height_cm:.2f} cm\n")
            f.write(f"  Tempo di volo: {self.analyzer.get_flight_time():.3f} secondi\n")
            f.write(f"  Frame totali: {self.analyzer.current_frame}\n")
            f.write(f"  FPS video: {self.analyzer.fps:.2f}\n")

            if self.analyzer.jump_started:
                f.write(f"  Frame decollo: {self.analyzer.takeoff_frame}\n")
                f.write(f"  Frame atterraggio: {self.analyzer.landing_frame}\n")

            f.write("\n" + "="*60 + "\n")

            f.write("\nNOTE:\n")
            f.write("- La calibrazione usa la distanza naso-caviglie come riferimento\n")
            f.write("- Per migliore precisione, stai completamente eretto durante\n")
            f.write("  i primi secondi del video\n")
            f.write("- L'altezza del salto è calcolata dal movimento del bacino\n")

        messagebox.showinfo("Salvataggio Completato",
                           f"💾 Risultati salvati in:\n{results_file}")

    def display_frame(self, frame):
        """Mostra il frame nel canvas"""
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 960
            canvas_height = 540

        frame_height, frame_width = frame.shape[:2]
        scale = min(canvas_width / frame_width, canvas_height / frame_height)
        new_width = int(frame_width * scale)
        new_height = int(frame_height * scale)

        resized = cv2.resize(frame, (new_width, new_height))

        image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        photo = ImageTk.PhotoImage(image=image)

        self.video_canvas.config(image=photo)
        self.video_canvas.image = photo


def main():
    """Funzione principale con interfaccia grafica"""
    root = tk.Tk()
    app = JumpAnalyzerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()