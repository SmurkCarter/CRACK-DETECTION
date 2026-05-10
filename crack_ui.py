import tkinter as tk
from tkinter import filedialog
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk

# ==========================
# SETTINGS
# ==========================
IMG_SIZE = 227
MODEL_PATH = "hybrid_crack_model.h5"

# ==========================
# LOAD MODEL
# ==========================
model = load_model(MODEL_PATH)

# ==========================
# HYBRID MEDIAN FILTER
# ==========================
def hybrid_median_filter(image):
    median3 = cv2.medianBlur(image, 3)
    median5 = cv2.medianBlur(image, 5)
    hybrid = cv2.addWeighted(median3, 0.5, median5, 0.5, 0)
    return hybrid

# ==========================
# PREPROCESS IMAGE
# ==========================
def preprocess_image(path):
    image = cv2.imread(path)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    
    # Apply Hybrid Filter
    image = hybrid_median_filter(image)
    
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)
    
    return image

# ==========================
# CLASSIFY FUNCTION
# ==========================
def classify_image():
    file_path = filedialog.askopenfilename()
    
    if file_path:
        img_array = preprocess_image(file_path)
        prediction = model.predict(img_array)[0][0]
        
        if prediction > 0.5:
            label = "Crack Detected"
            confidence = prediction * 100
            result_color = "red"
        else:
            label = "No Crack"
            confidence = (1 - prediction) * 100
            result_color = "green"
        
        result_label.config(
            text=f"{label}\nConfidence: {confidence:.2f}%",
            fg=result_color
        )
        
        # Show image
        img_display = Image.open(file_path)
        img_display = img_display.resize((300, 300))
        img_display = ImageTk.PhotoImage(img_display)
        
        image_panel.config(image=img_display)
        image_panel.image = img_display

# ==========================
# CREATE UI WINDOW
# ==========================
root = tk.Tk()
root.title("Hybrid Crack Detection System")
root.geometry("500x600")
root.configure(bg="#f0f0f0")

title_label = tk.Label(
    root,
    text="Surface Crack Detection",
    font=("Arial", 18, "bold"),
    bg="#f0f0f0"
)
title_label.pack(pady=10)

upload_button = tk.Button(
    root,
    text="Upload Image",
    command=classify_image,
    font=("Arial", 14),
    bg="#007BFF",
    fg="white",
    padx=10,
    pady=5
)
upload_button.pack(pady=20)

image_panel = tk.Label(root)
image_panel.pack()

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 14, "bold"),
    bg="#f0f0f0"
)
result_label.pack(pady=20)

root.mainloop()