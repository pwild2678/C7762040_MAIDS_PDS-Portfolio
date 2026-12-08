'''scaling used in code to improve accuracy scores'''

import numpy as np
import pandas as pd
import gradio as gr
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings('ignore')

data = pd.read_csv('../data/diabetes.csv')
print(data.head())
print(data.columns)

x = data.drop(['Outcome'], axis=1)
y = data['Outcome']

x_train, x_test, y_train, y_test= train_test_split(x,y) #split data

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test) # changed from fit_transform to ensure that  test matches the exact same rules as train with .transform

model = MLPClassifier(max_iter=1000, alpha=1)
model.fit(x_train_scaled, y_train)
print("Model Accuracy on training set:", model.score(x_train_scaled, y_train)) #changed to scaled data
print("Model Accuracy on Test Set:", model.score(x_test_scaled, y_test)) #changed to scaled data

def diabetes(Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age):
        x = np.array([Pregnancies,Glucose,BloodPressure,SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]).reshape(1, -1) # moved reshape to array as the scaler is before the predictor
        x_scaled = scaler.transform(x) # converts the user input to the same scaled data shape as the trained data
        prediction = model.predict(x_scaled)
        return prediction #return int(prediction[0]) would remove the square brackets in the app.

outputs = gr.Textbox()
app = gr.Interface(fn=diabetes,
inputs=['number','number','number','number','number','number','number','number'],
outputs=outputs,description="This is a diabetes model")

app.launch(share=True)