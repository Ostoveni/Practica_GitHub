
# Script que permite hacer predicciones con el modelo entrenado

# Generar predicciones

model.predict(...)

#Cargar otro modelo de regresion
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

reg = LinearRegression().fit(X, y)

reg.score(X, y)  # Devuelve el coeficiente de determinación R^2 del modelo
reg.coef_
reg.intercept_
reg.predict([[6]])  # Devuelve la predicción para el valor 6



