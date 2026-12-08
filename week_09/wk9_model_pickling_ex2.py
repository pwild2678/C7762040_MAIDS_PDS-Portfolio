# Save Model Using Pickle
import pandas as pd
from sklearn import model_selection
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
import pickle
df = pd.read_excel('../data/AirQualityUCI.xlsx')

X = df.iloc[:, 2:14]
Y = df.iloc[:, 14]
test_size = 0.33
seed = 7

X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, Y, test_size=test_size, random_state=seed)
# Fit the model on training set
model = RandomForestRegressor(n_estimators=100, random_state=seed)
model.fit(X_train, Y_train)

# save the model to disk
filename = '../data/finalized_model_AQ.sav'
pickle.dump(model, open(filename, 'wb'))

loaded_model = pickle.load(open(filename, 'rb'))
result = loaded_model.score(X_test, Y_test)
print(result)
