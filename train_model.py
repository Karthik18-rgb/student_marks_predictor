import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/student_scores.csv")

X = df[['Hours_Studied']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

pipe = Pipeline([
    ('scaler',StandardScaler()),
    ('model',LinearRegression())
])

pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance: ")
print("MSE: ", round(mse, 2))
print("R2 Score: ", round(r2, 2))

joblib.dump(pipe,"model/student_marks_model.pkl")
print("Model saved successfully")