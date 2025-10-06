import customtkinter as ctk
from tkinter import filedialog, messagebox, simpledialog
from tracker_camera import run_camera_tracker
from tracker_video import run_video_tracker
import os

# Dialog per chiedere distanza e peso in un'unica interfaccia
def ask_distance_and_weight(parent, default_distance="2.0", default_weight="70.0"):
    result = {"distance": None, "weight": None}
    cancelled = True

    top = ctk.CTkToplevel(parent)
    top.title("Parametri")
    top.geometry("320x180")
    top.resizable(False, False)
    top.grab_set()

    frame = ctk.CTkFrame(top)
    frame.pack(fill="both", expand=True, padx=16, pady=16)

    lbl_distance = ctk.CTkLabel(frame, text="Distanza (m)")
    lbl_distance.grid(row=0, column=0, padx=8, pady=(4, 4), sticky="e")
    ent_distance = ctk.CTkEntry(frame, width=120)
    ent_distance.insert(0, default_distance)
    ent_distance.grid(row=0, column=1, padx=8, pady=(4, 4), sticky="w")

    lbl_weight = ctk.CTkLabel(frame, text="Peso (kg)")
    lbl_weight.grid(row=1, column=0, padx=8, pady=(4, 12), sticky="e")
    ent_weight = ctk.CTkEntry(frame, width=120)
    ent_weight.insert(0, default_weight)
    ent_weight.grid(row=1, column=1, padx=8, pady=(4, 12), sticky="w")

    def on_ok():
        nonlocal cancelled
        result["distance"] = ent_distance.get()
        result["weight"] = ent_weight.get()
        cancelled = False
        top.destroy()

    def on_cancel():
        nonlocal cancelled
        cancelled = True
        top.destroy()

    btn_ok = ctk.CTkButton(frame, text="OK", command=on_ok, width=100)
    btn_ok.grid(row=2, column=0, padx=8, pady=4, sticky="e")
    btn_cancel = ctk.CTkButton(frame, text="Annulla", command=on_cancel, width=100)
    btn_cancel.grid(row=2, column=1, padx=8, pady=4, sticky="w")

    frame.grid_columnconfigure(0, weight=1)
    frame.grid_columnconfigure(1, weight=1)

    top.protocol("WM_DELETE_WINDOW", on_cancel)
    parent.wait_window(top)

    try:
        distance_m = float(result["distance"]) if result["distance"] is not None else None
    except Exception:
        distance_m = None
    try:
        mass_kg = float(result["weight"]) if result["weight"] is not None else None
    except Exception:
        mass_kg = None

    return distance_m, mass_kg, cancelled

# Funzioni bottoni
def start_camera():
    app.withdraw()
    # Parametri di default
    push_time_s = 0.25
    default_mass = 70.0
    # Interfaccia unica distanza+peso
    distance_m, mass_kg, cancelled = ask_distance_and_weight(app, default_distance="2.0", default_weight=f"{default_mass}")
    if cancelled:
        app.deiconify()
        messagebox.showinfo("Operazione annullata", "Operazione annullata")
        return
    if distance_m is None:
        distance_m = 2.0
    if mass_kg is None:
        mass_kg = default_mass

    run_camera_tracker(
        label_flight=None,
        label_height=None,
        label_force=None,
        mass_kg=mass_kg,
        push_time_s=push_time_s,
        distance_m=distance_m,
    )
    app.deiconify()

def start_video():
    while True:
        file_path = filedialog.askopenfilename(
            title="Seleziona un video",
            filetypes=[("File video", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not (file_path and os.path.exists(file_path)):
            messagebox.showerror("Errore", "File non valido o non trovato.")
            return

        app.withdraw()
        # Parametri di default
        default_mass = 60.0
        push_time_s = 0.25
        # Interfaccia unica distanza+peso
        distance_m, mass_kg, cancelled = ask_distance_and_weight(app, default_distance="2.0", default_weight=f"{default_mass}")
        if cancelled:
            app.deiconify()
            messagebox.showinfo("Operazione annullata", "Operazione annullata")
            return
        if distance_m is None:
            distance_m = 2.0
        if mass_kg is None:
            mass_kg = default_mass

        redo = run_video_tracker(
            file_path,
            label_flight=None,
            label_height=None,
            label_force=None,
            mass_kg=mass_kg,
            push_time_s=push_time_s,
            distance_m=distance_m,
        )
        app.deiconify()
        if not redo:
            break

# Setup finestra principale
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Jump Tracker")
app.geometry("500x500")
app.minsize(400, 400)

# Grid responsive
app.grid_rowconfigure(0, weight=1)
app.grid_rowconfigure(1, weight=4)
app.grid_rowconfigure(2, weight=1)
app.grid_columnconfigure(0, weight=1)

# Titolo
title_label = ctk.CTkLabel(app, text="Jump Tracker", font=("Arial Rounded MT Bold", 28))
title_label.grid(row=0, column=0, pady=20, sticky="n")

# Frame centrale per i bottoni
frame_buttons = ctk.CTkFrame(app)
frame_buttons.grid(row=1, column=0, sticky="nsew", padx=80, pady=20)
frame_buttons.grid_rowconfigure((0,1,2), weight=1)
frame_buttons.grid_columnconfigure(0, weight=1)

# Bottoni
btn_camera = ctk.CTkButton(frame_buttons, text="🎥 Usa Telecamera", font=("Arial", 18),
                            corner_radius=15, width=200, height=60, command=start_camera)
btn_camera.grid(row=0, column=0, pady=15, sticky="n")

btn_video = ctk.CTkButton(frame_buttons, text="📂 Carica Video", font=("Arial", 18),
                          corner_radius=15, width=200, height=60, command=start_video)
btn_video.grid(row=1, column=0, pady=15, sticky="n")

btn_exit = ctk.CTkButton(frame_buttons, text="❌ Esci", font=("Arial", 16),
                         width=150, height=50, fg_color="red", hover_color="#b30000",
                         corner_radius=12, command=app.quit)
btn_exit.grid(row=2, column=0, pady=20, sticky="n")

app.mainloop()
