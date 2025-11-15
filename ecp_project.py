###############################################
#Step 1: Importing required libraries         #
###############################################
print("Step 1: Required libraries imported successfully")
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as IMBPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# Regression Models
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor

from warnings import simplefilter
simplefilter("ignore")
######################################################
# Step 2: Loading energy dataset                     #
######################################################
print("Step 2: Dataset loaded successfully")
df = pd.read_csv("energy_consumption.csv")   
######################################################
# Step 3: Feature Engineering (if required)          #
######################################################
print("Step 3: Basic feature engineering done successfully")
# Convert boolean to int (if any exist)
for col in df.select_dtypes(include=['bool']).columns:
    df[col] = df[col].astype(int)
######################################################
# Step 4: Prepare Features (X) and Target (y)        #
######################################################
print("Step 4: Preparing X and y done successfully")
X = df.drop(['Energy_Consumption'], axis=1)     
y = df['Energy_Consumption']
######################################################
# Step 5: Train-Test Splitting                      
######################################################
print("Step 5: Splitting X_train, X_test, y_train, y_test done successfully")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.3, random_state = 0
)
######################################################
# Step 6: Model Pipeline Function                    #
######################################################
print("Step 6: model_pipeline function created successfully")


def model_pipeline(X, model, k_features=8):

    numeric_cols = X.select_dtypes(exclude=['object']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', MinMaxScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('numeric', numeric_pipeline, numeric_cols),
        ('categorical', categorical_pipeline, categorical_cols)
    ])

    steps = [
        ('preprocessor', preprocessor),
        ('feature_selection', SelectKBest(score_func=f_regression, k=k_features)),
        ('model', model)
    ]

    return IMBPipeline(steps=steps)
######################################################
# Step 7: Model Selection Function                    #
######################################################
print("Step 7: select_model function created successfully")
def select_model(X, y):
    regressors = {
        "RandomForestRegressor": RandomForestRegressor(),
        "DecisionTreeRegressor": DecisionTreeRegressor(),
        "KNeighborsRegressor": KNeighborsRegressor(),
        "Ridge": Ridge(),
        "SVR": SVR(),
        "GradientBoostingRegressor": GradientBoostingRegressor()
    }
    df_results = pd.DataFrame(columns=['model', 'run_time', 'r2'])
    for key in regressors:
        print(f"\nEvaluating: {key}")
        start_time = time.time()
        pipeline = model_pipeline(X, regressors[key])
        cv_r2 = cross_val_score(pipeline, X, y, cv=5, scoring='r2')
        row = {
            'model': key,
            'run_time': round((time.time() - start_time)/60, 2),
            'r2': cv_r2.mean()
        }
        df_results = pd.concat([df_results, pd.DataFrame([row])], ignore_index=True)
    df_results = df_results.sort_values(by='r2', ascending=False)
    return df_results





######################################################
# Step 8: Running Model Selection                    #
######################################################
print("Step 8: Model selection started\n")
models = select_model(X_train, y_train)
print("\nStep 8: Model selection completed")
print(models)
######################################################
# Step 9: Train Best Model                           #
######################################################
print("\nStep 9: Training best model started")
best_model_name = models.iloc[0]['model']
model_map = {
    "RandomForestRegressor": RandomForestRegressor(),
    "DecisionTreeRegressor": DecisionTreeRegressor(),
    "KNeighborsRegressor": KNeighborsRegressor(),
    "Ridge": Ridge(),
    "SVR": SVR(),
    "GradientBoostingRegressor": GradientBoostingRegressor()
}
best_model = model_map[best_model_name]
final_pipeline = model_pipeline(X_train, best_model)
final_pipeline.fit(X_train, y_train)
print("Step 9: Best model trained successfully")
######################################################
# Step 10: Predictions                               #
######################################################
print("\nStep 10: Predictions generated successfully")
y_pred = final_pipeline.predict(X_test)
######################################################
# Step 11: Regression Metrics                         #
######################################################
print("\nStep 11: Regression Metrics")
r2 = r2_score(y_test, y_pred)
# rmse = mean_squared_error(y_test, y_pred,squared=False)
mse = mean_squared_error(y_test, y_pred)   # MSE
rmse = np.sqrt(mse)    
mae = mean_absolute_error(y_test, y_pred)
print()
print("R2 Score:", r2)
print("RMSE:", rmse)
print("MAE:", mae)
print()


