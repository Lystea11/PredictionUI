import joblib
import sklearn
from sklearn.ensemble import RandomForestRegressor

# Example: If you still have access to the model and dataset, re-train it
model = RandomForestRegressor()  # or load your existing trained model
model.fit(X_train, y_train)  # fit with your training data

# Re-save the model
joblib.dump(model, "rfr_model.pkl")
