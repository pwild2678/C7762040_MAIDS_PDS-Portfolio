import pandas as pd

data = {
    "Hours_Studied": [1,2,3,4,5,6,7,8,9,10], #feature (x)
    "Exam_Score": [40,42,50,55,60,65,70,75,85,90] #target variable (y)
}

df = pd.DataFrame(data)

#print(df)

import matplotlib.pyplot as plt

plt.scatter(df["Hours_Studied"], df["Exam_Score"], color='Red') # plot changed to red
plt.xlabel("Hours Studied", color='blue') # blue x-axis
plt.ylabel("Exam Score", color='blue') # blue y-axis
plt.title("Study Hours vs Exam Score", style='italic', fontsize=20) # header updated with italic and larger font
#plt.show()

X = df[["Hours_Studied"]]
y = df["Exam_Score"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Predictions: ", predictions) # added title

from sklearn.metrics import mean_squared_error, r2_score

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Squared Error:", mse)

print("R² Score:", r2)

plt.scatter(X, y)

plt.plot(X, model.predict(X), color="red")

plt.title("Linear Regression: Hours Studied vs Exam Score") #added title
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.grid(True, linestyle="--", alpha=0.4) #added grid
plt.show()

prediction = model.predict([[7.5]])

print("Prediction for someone who studies for 7.5 hours: ", prediction)

