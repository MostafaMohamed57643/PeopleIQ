from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

np.random.seed(42)
n = 200
data = pd.DataFrame({
    'Salary': np.random.randint(3000, 20000, n),
    'Work_Hours': np.random.randint(6, 14, n),
    'Experience': np.random.randint(1, 20, n),
    'Performance': np.random.randint(1, 10, n),
    'Absences': np.random.randint(0, 10, n),
    'Resigned': np.random.randint(0, 2, n)
})

X = data.drop('Resigned', axis=1)
y = data['Resigned']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestClassifier()
model.fit(X_train, y_train)

class Employee(BaseModel):
    salary: int
    hours: int
    experience: int
    performance: int
    absences: int

@app.post("/predict")
def predict(emp: Employee):
    input_data = pd.DataFrame([[
        emp.salary, emp.hours, emp.experience,
        emp.performance, emp.absences
    ]], columns=['Salary', 'Work_Hours', 'Experience', 'Performance', 'Absences'])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100
    
    return {
        "risk": "high" if prediction == 1 else "low",
        "probability": round(probability, 1)
    }

@app.get("/")
def root():
    return {"message": "PeopleIQ API is running!"}