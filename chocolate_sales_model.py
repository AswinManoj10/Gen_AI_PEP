import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
file_path = 'Chocolate Sales (2).csv'
df = pd.read_csv(file_path)

# Clean target column
if df['Amount'].dtype == 'object':
    df['Amount'] = df['Amount'].replace(r'[$,]', '', regex=True).astype(float)

# Convert Date to useful features
try:
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
except Exception:
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Create time-based features
# Drop rows with invalid dates if needed
# df = df.dropna(subset=['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

# Define features and target
X = df[['Sales Person', 'Country', 'Product', 'Year', 'Month', 'Day', 'Boxes Shipped']]
y = df['Amount']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define categorical and numeric columns
categorical_features = ['Sales Person', 'Country', 'Product']
numeric_features = ['Year', 'Month', 'Day', 'Boxes Shipped']

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', SimpleImputer(strategy='median'), numeric_features)
    ]
)

# Define the model
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
])

# Train the model
model.fit(X_train, y_train)

# Predict on test set
predictions = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print('Train/Test split done')
print('Test size:', len(X_test))
print('MAE:', round(mae, 2))
print('RMSE:', round(rmse, 2))
print('R2 Score:', round(r2, 4))
print('\nSample predictions:')
print(predictions[:10])
