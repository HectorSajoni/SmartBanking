import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib

#Cargar el modelo
data = joblib.load("FinalFia\modelo_prestamos_rfe.joblib")
modelo = data["modelo"]
caracteristicas = data["caracteristicas"]

def predecir():
    try:
        ApplicantIncome = float(entry_applicant_income.get()) / 18
        CoapplicantIncome = float(entry_coapplicant_income.get()) / 18
        LoanAmount = float(entry_loan_amount.get()) / (18 * 1000)
        Loan_Amount_Term = float(entry_loan_term.get())
        Credit_History = int(credit_history_var.get())

        # Mapear de lo visible a lo que el modelo espera
        Married_raw = married_var.get()
        Married = "No" if Married_raw == "Soltero(a)" else "Yes"
        Dependents = dependents_var.get()
        Education = education_var.get()
        Property_Area = property_area_var.get()

        datos = {
            "ApplicantIncome": ApplicantIncome,
            "CoapplicantIncome": CoapplicantIncome,
            "LoanAmount": LoanAmount,
            "Loan_Amount_Term": Loan_Amount_Term,
            "Credit_History": Credit_History,
            "Married": Married,
            "Dependents": Dependents,
            "Education": Education,
            "Property_Area": Property_Area,
        }
        df = pd.DataFrame([datos])

        df_encoded = pd.get_dummies(df, drop_first=True)
        for col in caracteristicas:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        df_encoded = df_encoded[caracteristicas]

        prediccion = modelo.predict(df_encoded)[0]
        resultado = "APROBADO" if prediccion == 1 else "RECHAZADO"
        messagebox.showinfo("Resultado de la predicción", f"El préstamo es: {resultado}")
    except Exception as e:
        messagebox.showerror("Error", f"Revise que los datos estén correctos.\nDetalles: {e}")

#Ventana principal
root = tk.Tk()
root.title("Smart Banking")
root.geometry("500x600")
root.configure(bg="#f0f4f8")

#Título 
tk.Label(root, text="Smart Banking", font=("Arial", 22, "bold"), fg="#007acc", bg="#f0f4f8").pack(pady=10)

#Canvas con scrollbar
canvas = tk.Canvas(root, bg="#f0f4f8", highlightthickness=0)
scroll_y = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
canvas.pack(side="left", fill="both", expand=True)
scroll_y.pack(side="right", fill="y")

scroll_frame = tk.Frame(canvas, bg="#ffffff", padx=20, pady=20, relief=tk.RIDGE, bd=2)
window_frame = canvas.create_window((0, 0), window=scroll_frame, anchor="nw", tags="frame")

def on_configure(event):
    canvas.configure(scrollregion=canvas.bbox('all'))
    canvas.itemconfig("frame", width=canvas.winfo_width())

scroll_frame.bind('<Configure>', on_configure)
canvas.bind('<Configure>', on_configure)

style = {"bg": "#ffffff", "font": ("Arial", 10)}

#Entradas
tk.Label(scroll_frame, text="Ingreso solicitante (MXN):", **style).pack(anchor="w", fill="x")
entry_applicant_income = tk.Entry(scroll_frame)
entry_applicant_income.pack(fill="x", pady=5)

tk.Label(scroll_frame, text="Ingreso co-solicitante (MXN):", **style).pack(anchor="w", fill="x")
entry_coapplicant_income = tk.Entry(scroll_frame)
entry_coapplicant_income.pack(fill="x", pady=5)

tk.Label(scroll_frame, text="Monto del préstamo (MXN):", **style).pack(anchor="w", fill="x")
entry_loan_amount = tk.Entry(scroll_frame)
entry_loan_amount.pack(fill="x", pady=5)

tk.Label(scroll_frame, text="Plazo del préstamo (días):", **style).pack(anchor="w", fill="x")
entry_loan_term = tk.Entry(scroll_frame)
entry_loan_term.pack(fill="x", pady=5)

tk.Label(scroll_frame, text="Historial crediticio:", **style).pack(anchor="w")
credit_history_var = tk.StringVar(value="1")
tk.Radiobutton(scroll_frame, text="Bueno (1)", variable=credit_history_var, value="1", bg="#ffffff").pack(anchor="w")
tk.Radiobutton(scroll_frame, text="Malo (0)", variable=credit_history_var, value="0", bg="#ffffff").pack(anchor="w")

tk.Label(scroll_frame, text="Estado civil:", **style).pack(anchor="w")
married_var = tk.StringVar(value="Soltero(a)")
tk.Radiobutton(scroll_frame, text="Soltero(a)", variable=married_var, value="Soltero(a)", bg="#ffffff").pack(anchor="w")
tk.Radiobutton(scroll_frame, text="Casado(a)", variable=married_var, value="Casado(a)", bg="#ffffff").pack(anchor="w")

tk.Label(scroll_frame, text="Número de dependientes:", **style).pack(anchor="w")
dependents_var = tk.StringVar(value="0")
for dep in ["0", "1", "2", "3+"]:
    tk.Radiobutton(scroll_frame, text=dep, variable=dependents_var, value=dep, bg="#ffffff").pack(anchor="w")

tk.Label(scroll_frame, text="Educación:", **style).pack(anchor="w")
education_var = tk.StringVar(value="Graduate")
tk.Radiobutton(scroll_frame, text="Graduado", variable=education_var, value="Graduate", bg="#ffffff").pack(anchor="w")
tk.Radiobutton(scroll_frame, text="No graduado", variable=education_var, value="Not Graduate", bg="#ffffff").pack(anchor="w")

tk.Label(scroll_frame, text="Área de propiedad:", **style).pack(anchor="w")
property_area_var = tk.StringVar(value="Urban")
for area in ["Urban", "Semiurban", "Rural"]:
    tk.Radiobutton(scroll_frame, text=area, variable=property_area_var, value=area, bg="#ffffff").pack(anchor="w")

tk.Button(scroll_frame, text="Predecir préstamo", command=predecir, bg="#4caf50", fg="white", font=("Arial", 12, "bold")).pack(pady=15, fill="x")

root.mainloop()
