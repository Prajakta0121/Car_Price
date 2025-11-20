# 1. Import Necessary Libraries
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# 2. Load Dataset
df = pd.read_csv('car_classification_dataset.csv')

# 3. Encode Categorical Columns
le = LabelEncoder()
categorical_columns = ['Brand', 'Fuel_Type', 'Transmission', 'Class']

for col in categorical_columns:
    if col in df.columns:
        df[col] = le.fit_transform(df[col])

# 4. Define Features (X) and Target (y)
X = df[['Brand', 'Model_Year', 'Engine_Size', 'Fuel_Type',
        'Transmission', 'Mileage', 'Class']]
y = df['Price']

# 5. Initialize and Train Linear Regression Model
lin_reg_model = LinearRegression()
lin_reg_model.fit(X, y)

# 6. Example Prediction (optional)
#pred = lin_reg_model.predict([[2, 2020, 20.5, 1, 1, 15, 3]])
#print(pred)

# 7. Save the Trained Model
with open('dtc_trained_model.pkl', 'wb') as fh:
    pickle.dump(lin_reg_model, fh)

print("Linear Regression Model Trained & Saved Successfully!")
