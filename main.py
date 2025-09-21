import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras import backend as K
import tkinter as tk
from tkinter import ttk, messagebox

# ------------------------
# 1️⃣ Generate Realistic Synthetic Data (2025 market)
# ------------------------
np.random.seed(42)
n_samples = 600

experience = np.random.randint(0, 15, n_samples)
education_levels = ['10th', '12th', 'Graduate', 'Masters']
job_roles = ['Software Engineer', 'Data Analyst', 'AI Engineer', 'HR', 'Manager', 'Sales']
genders = ['Male', 'Female']

edu_random = np.random.choice(education_levels, n_samples)
job_random = np.random.choice(job_roles, n_samples)
gender_random = np.random.choice(genders, n_samples)

# Market-based realistic factors
edu_factor = {'10th': 18000, '12th': 25000, 'Graduate': 40000, 'Masters': 60000}
job_factor = {'Software Engineer': 7000, 'Data Analyst': 5000, 'AI Engineer': 12000,
              'HR': 4000, 'Manager': 10000, 'Sales': 3000}

salary = []
for i in range(n_samples):
    base = 15000
    s = base + experience[i]*2000 + edu_factor[edu_random[i]] + job_factor[job_random[i]]
    s += np.random.randint(-3000, 3000)  # small noise
    salary.append(s)

df = pd.DataFrame({
    'Experience': experience,
    'Education': edu_random,
    'JobRole': job_random,
    'Gender': gender_random,
    'Salary': salary
})

# ------------------------
# 2️⃣ Preprocessing
# ------------------------
df = pd.get_dummies(df, columns=['Education', 'JobRole', 'Gender'])
X = df.drop('Salary', axis=1)
y = df['Salary'].values.reshape(-1,1)

scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y)

# ------------------------
# 3️⃣ Neural Network Model
# ------------------------
model = Sequential()
model.add(Input(shape=(X_scaled.shape[1],)))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='linear'))

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.fit(X_scaled, y_scaled, epochs=70, batch_size=8, verbose=0)

# ------------------------
# 4️⃣ Tkinter GUI
# ------------------------
def predict_salary():
    try:
        exp = float(exp_entry.get())
        edu = edu_combobox.get()
        job = job_combobox.get()
        gender = gender_combobox.get()

        new_emp = pd.DataFrame(0, index=[0], columns=X.columns)
        new_emp['Experience'] = exp

        # One-hot encoding mapping
        edu_col = f'Education_{edu}'
        job_col = f'JobRole_{job}'
        gender_col = f'Gender_{gender}'

        for col in [edu_col, job_col, gender_col]:
            if col in new_emp.columns:
                new_emp[col] = 1

        # Scaling
        new_emp_scaled = scaler_X.transform(new_emp)

        # Predict
        pred_scaled = model.predict(new_emp_scaled)
        pred = scaler_y.inverse_transform(pred_scaled)
        messagebox.showinfo("Predicted Salary", f"₹ {int(pred[0][0])}")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# GUI
root = tk.Tk()
root.title("AI Salary Predictor")
root.geometry("420x400")

tk.Label(root, text="Experience (years):").pack(pady=5)
exp_entry = tk.Entry(root)
exp_entry.pack()

tk.Label(root, text="Education:").pack(pady=5)
edu_combobox = ttk.Combobox(root, values=education_levels)
edu_combobox.pack()
edu_combobox.current(0)

tk.Label(root, text="Job Role:").pack(pady=5)
job_combobox = ttk.Combobox(root, values=job_roles)
job_combobox.pack()
job_combobox.current(0)

tk.Label(root, text="Gender:").pack(pady=5)
gender_combobox = ttk.Combobox(root, values=genders)
gender_combobox.pack()
gender_combobox.current(0)

tk.Button(root, text="Predict Salary", command=predict_salary).pack(pady=20)

root.mainloop()
K.clear_session()
