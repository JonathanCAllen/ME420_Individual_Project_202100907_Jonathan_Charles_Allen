import os
import pandas as pd
import numpy as np
import joblib
import tkinter as tk
from tkinter import messagebox

class SurrogateConsole:
    def __init__(self, root):
        self.root = root
        self.root.title("NACA 4-Digit Aerodynamic Surrogate Console (Cruise Regime)")
        self.root.geometry("450x550")
        self.root.configure(padx=20, pady=20)
        
        # Load the Cruise Models
        self.models = {}
        self.load_models()
        
        # Build the UI
        self.create_widgets()
        
    def load_models(self):
        model_dir = r"C:\Users\Public\ML_Test_Update\ML_Models_Cruise"
        targets = ['cl', 'cd', 'cm']
        
        try:
            for target in targets:
                path = os.path.join(model_dir, f'xgb_model_cruise_{target}.joblib')
                self.models[target] = joblib.load(path)
            print("Models loaded successfully.")
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Could not load models from {model_dir}.\n{e}")
            self.root.destroy()

    def create_widgets(self):
        # --- HEADER ---
        header = tk.Label(self.root, text="XGBoost Aerodynamic Predictor", font=("Helvetica", 16, "bold"))
        header.pack(pady=(0, 20))
        
        # --- INPUT FRAME ---
        input_frame = tk.LabelFrame(self.root, text="Flight & Geometric Parameters", font=("Helvetica", 10, "bold"), padx=15, pady=15)
        input_frame.pack(fill="x", pady=10)
        
        # Input Variables dictionary - Cleaned labels
        self.inputs = {
            'm': tk.StringVar(value="0"),
            'p': tk.StringVar(value="0"),
            't': tk.StringVar(value="12"),
            'Alpha': tk.StringVar(value="0.0"),
            'Re': tk.StringVar(value="6000000")
        }
        
        for label_text, var in self.inputs.items():
            row = tk.Frame(input_frame)
            row.pack(fill="x", pady=5)
            tk.Label(row, text=label_text, width=22, anchor="w").pack(side="left")
            tk.Entry(row, textvariable=var, width=15, justify="right").pack(side="right")
            
        # --- PREDICT BUTTON ---
        btn_predict = tk.Button(self.root, text="Calculate Coefficients", font=("Helvetica", 12, "bold"), 
                                bg="#2980b9", fg="white", command=self.predict, height=2)
        btn_predict.pack(fill="x", pady=20)
        
        # --- OUTPUT FRAME ---
        output_frame = tk.LabelFrame(self.root, text="Predicted Aerodynamics", font=("Helvetica", 10, "bold"), padx=15, pady=15)
        output_frame.pack(fill="x", pady=10)
        
        self.outputs = {
            'Lift Coefficient (Cl)': tk.StringVar(value="---"),
            'Drag Coefficient (Cd)': tk.StringVar(value="---"),
            'Pitching Moment (Cm)': tk.StringVar(value="---")
        }
        
        for label_text, var in self.outputs.items():
            row = tk.Frame(output_frame)
            row.pack(fill="x", pady=5)
            tk.Label(row, text=label_text, width=20, anchor="w", font=("Helvetica", 10)).pack(side="left")
            tk.Label(row, textvariable=var, font=("Courier", 12, "bold"), fg="#2c3e50").pack(side="right")

    def predict(self):
        try:
            # 1. Read Inputs using updated clean keys
            m = float(self.inputs['m'].get())
            p = float(self.inputs['p'].get())
            t = float(self.inputs['t'].get())
            alpha = float(self.inputs['Alpha'].get())
            re = float(self.inputs['Re'].get())
            
            # 2. Input Validation (Soft warnings)
            if alpha < -5.0 or alpha > 10.0:
                messagebox.showwarning("Extrapolation Warning", "Alpha is outside the cruise training regime (-5 to +10). Predictions may be inaccurate.")
                
            # 3. Format for XGBoost
            features = ['m', 'p', 't', 'Alpha', 'Re']
            input_df = pd.DataFrame([[m, p, t, alpha, re]], columns=features)
            
            # 4. Predict
            cl_pred = self.models['cl'].predict(input_df)[0]
            cd_pred = self.models['cd'].predict(input_df)[0]
            cm_pred = self.models['cm'].predict(input_df)[0] * -1.0  # Inverted for aerodynamic convention
            
            # 5. Update Output UI
            self.outputs['Lift Coefficient (Cl)'].set(f"{cl_pred:.5f}")
            self.outputs['Drag Coefficient (Cd)'].set(f"{cd_pred:.5f}")
            self.outputs['Pitching Moment (Cm)'].set(f"{cm_pred:.5f}")
            
        except ValueError:
            messagebox.showerror("Input Error", "Please ensure all inputs are valid numerical values.")
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred during prediction:\n{e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SurrogateConsole(root)
    root.mainloop()