import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("Loading data...")
df = pd.read_csv('../data/hotel_bookings.csv')

print("Cleaning data...")
df = df.drop_duplicates()
df.drop(['company', 'reservation_status', 'reservation_status_date', 'agent'], axis=1, inplace=True, errors='ignore')

# Handle fast fill
# df['country'].fillna(df['country'].mode()[0], inplace=True)
# df['children'].fillna(0, inplace=True)
# df['children'] = df['children'].astype(int)

df['country']  = df['country'].fillna(df['country'].mode()[0])
df['children'] = df['children'].fillna(0)
df['children'] = pd.to_numeric(df['children'], errors='coerce').fillna(0).astype(int)

X = df.drop('is_canceled', axis=1)
y = df['is_canceled']

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

num_cols = X.select_dtypes(include=['int64', 'int32', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ]
)

print("Training model...")
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)) # Reduced for speed
])

model.fit(X_train, y_train)

# Save model
print("Saving model...")
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/best_model.pkl')
print("Model saved to ../models/best_model.pkl successfully!")
