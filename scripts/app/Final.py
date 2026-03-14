import tkinter as tk
from tkinter import simpledialog, messagebox, filedialog
import os

# Add this line to import ttk module for themed widgets
from tkinter import ttk

import tensorflow as tf
import cv2
import numpy as np

root: tk.Tk
username_entry: tk.Entry
password_entry: tk.Entry
result_label: tk.Label
username_label: tk.Label
password_label: tk.Label
login_button: tk.Button
dropdown: ttk.Combobox
label_result: tk.Label
entry_filepath: tk.Label
dropdown_var: tk.StringVar
selected_option: str
filepath: str

def load_model(model_path):
    script_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    model_candidates = [
        os.path.join(script_root, "models", model_path),
        os.path.join(script_root, "models", model_path, model_path),
        model_path,
    ]
    last_error = None
    for candidate in model_candidates:
        if os.path.exists(candidate):
            try:
                return tf.keras.models.load_model(candidate, compile=False)
            except Exception as exc:
                last_error = exc
                try:
                    return tf.saved_model.load(candidate)
                except Exception:
                    pass
    if last_error is not None:
        raise last_error
    raise FileNotFoundError(f"Model not found. Tried: {model_candidates}")

def predict_image(model, file_path):
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {file_path}")

    input_shape = getattr(model, "input_shape", None)
    if input_shape is not None and len(input_shape) == 4:
        img = np.expand_dims(img, axis=-1)
    img = np.invert(np.array([img]))
    if hasattr(model, "predict"):
        prediction = model.predict(img)
        return np.argmax(prediction)

    infer = model.signatures["serving_default"]
    outputs = infer(tf.convert_to_tensor(img, dtype=tf.float32))
    prediction = next(iter(outputs.values())).numpy()
    return np.argmax(prediction)

def get_alphabet(file_path):
    model = load_model("model_hand.h5")
    word_dict = {i: chr(65 + i) for i in range(26)}
    val = predict_image(model, file_path)
    print(f"Predicted Alphbet : {val}")
    return word_dict[val]

def get_number(file_path):
    model = load_model("numb.h5")
    val = predict_image(model, file_path)
    print(f"Predicted Number : {val}")
    return val

def get_fashion(file_path):
    model = load_model("fasion.model")
    cloth_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    val = predict_image(model, file_path)
    return cloth_names[val]

def login():

    global username_entry, password_entry

    entered_username = username_entry.get()
    entered_password = password_entry.get()

    # Replace this with your authentication logic
    if entered_username in ['admin', 'user'] and entered_password in ['123', '123']:
        result_label.config(text="Login successful")
        open_new_page(entered_username)
    else:
        result_label.config(text="Login failed")

def remove_widgets():

    global username_entry, password_entry, password_label, username_label, login_button

    username_label.grid_forget()
    username_entry.grid_forget()
    password_label.grid_forget()
    password_entry.grid_forget()
    result_label.grid_forget()
    login_button.grid_forget()
    
def resize():
    global root

    # Calculate screen width and height
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()

    # Set the size to 33% of screen width and height
    window_width = int(screen_width * 0.33)
    window_height = int(screen_height * 0.66)

    # Calculate the x and y position for the window to be centered
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2

    # Set the dimensions and position of the window
    root.geometry(f"{window_width}x{window_height}+{x}+{y}")


def open_new_page(username):
    global root, entry_filepath, dropdown_var, label_result, selected_option, filepath
    remove_widgets()
    resize()
    root.title(f"Welcome Mr, {username}!")

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    welcome_label = tk.Label(root, text=f"Welcome, {username}!")
    welcome_label.grid(row=0, column=0, columnspan=2, pady=(10, 20), padx=10)

    dropdown_var = tk.StringVar(root)
    dropdown_var.set("Number")  # Default value

    label_dropdown = tk.Label(root, text="Select Predicton Type :")
    label_dropdown.grid(row=1, column=0, padx=10, pady=10)

    dropdown = ttk.Combobox(root, textvariable=dropdown_var, values=["Number", "Alphabet"], state="readonly")
    dropdown.grid(row=1, column=1, padx=10, pady=10)
    dropdown.bind("<<ComboboxSelected>>", dropdown_changed)

    button_select_file = tk.Button(root, text="Select Image File to Be Predicted ", command=get_file_path)
    button_select_file.grid(row=2, column=0, padx=10, pady=10)

    entry_filepath = tk.Entry(root, width=20)
    entry_filepath.grid(row=2, column=1, padx=10, pady=10)

    predit_button = tk.Button(root, text='Predict Using AI', command= handle_button_click)
    predit_button.grid(row=3, column=0, columnspan=2, padx=10, pady=10)

    label_result = tk.Label(root, text="")
    label_result.grid(row=5, column=0, columnspan=2, padx=10, pady=10)

    root.grid_rowconfigure(2, weight=1)
    
    root.mainloop()
   
def get_file_path():
    global entry_filepath, filepath
    filepath = filedialog.askopenfilename()
    if filepath:
        entry_filepath.delete(0, tk.END)  # Clear any existing text
        entry_filepath.insert(0, filepath)  # Insert the new file path

def dropdown_changed(event):
    global dropdown_var, label_result, selected_option
    selected_option = dropdown_var.get()

def handle_button_click():
    global dropdown_var, selected_option, filepath, label_result

    selected_option = dropdown_var.get()

    print(selected_option )
    print(filepath)

    if selected_option == "Number":
        result = get_number(filepath)
        label_result.config(text=str(result))
    elif selected_option == "Alphabet":
        result = get_alphabet(filepath)
        label_result.config(text=str(result))

def main():
    global root, username_entry, password_entry, username_label, password_label, result_label, password_label, login_button

    root = tk.Tk()
    
    root.title("Login Page")
   
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    resize()

    username_label = tk.Label(root, text="Username")
    username_label.grid(row=0, column=0, sticky="w", pady=10, padx=10)
    username_entry = tk.Entry(root)
    username_entry.grid(row=0, column=1, sticky="ew", pady=10, padx=10)

    password_label = tk.Label(root, text="Password")
    password_label.grid(row=1, column=0, sticky="w", pady=10, padx=10)
    password_entry = tk.Entry(root, show="*")
    password_entry.grid(row=1, column=1, sticky="ew", pady=10, padx=10)

    result_label = tk.Label(root, text="")
    login_button = tk.Button(root, text="Login", command=login)
    login_button.grid(row=2, columnspan=2, pady=10, padx=10)

    
    result_label.grid(row=3, columnspan=2,pady=10, padx=10)

    root.grid_rowconfigure(4, weight=1)

    root.mainloop()

if __name__ == "__main__":
    main()
