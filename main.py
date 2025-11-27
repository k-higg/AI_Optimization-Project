import os
from idlelib.pyparse import trans

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

def import_data():
    if os.path.exists("./resources/dataset.csv"):
        df = pd.read_csv('./resources/dataset.csv')
    else:
        raise FileExistsError("dataset.csv does not exist in resources.")
    return df

def prepare_data(df):
    if "datetimeEpoch" in df.columns:
        df["datetimeEpoch"] = df["datetimeEpoch"].astype(int)
        df = df.sort_values("datetimeEpoch").reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df["datetimeEpoch"], unit="s")
    else:
        raise ValueError("datetimeEpoch column not found.")

    drop_columns = ["description", "sunriseEpoch", "sunsetEpoch"]
    for column in drop_columns:
        if column in df.columns:
            df = df.drop(columns=[column])

    if "isWeekend" in df.columns:
        df["isWeekend"] = df["isWeekend"].replace({"TRUE": 1, "FALSE": 0})
        df["isWeekend"] = df["isWeekend"].astype(int)

    return df

def create_time_features(df):
    if "month" in df.columns:
        df["month"] = df["month"].astype(int)

    if "dayOfWeek" in df.columns:
        df["dayOfWeek"] = df["dayOfWeek"].astype(int)

    df["day"] = df["datetime"].dt.day
    df["weekOfYear"] = df["datetime"].dt.isocalendar().week.astype(int)

    return df

def add_lag_features(df, column_to_lags, lags=[1, 2, 3, 6, 24]):
    for column in column_to_lags:
        for lag in lags:
            new_column = f"{column}_{lag}"
            df[new_column] = df[column].shift(lag)
        df[f"{column}_roll_mean_3"] = df[column].rolling(window=3, min_periods=1).mean().shift(1)
        df[f"{column}_roll_std_3"] = df[column].rolling(window=3, min_periods=1).std().shift(1).fillna(0)
    return df

def train_model(X_train, y_train, X_val, y_val, params=None, num_boost_round=500, early_stopping_rounds=20):
    if params is None:
        params = {
            "objective": "reg:squarederror",
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "seed": 42
        }
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    evaluations = [(dtrain, "train"), (dval, "valid")]
    model = xgb.train(params, dtrain, num_boost_round=num_boost_round, evals=evaluations, early_stopping_rounds=early_stopping_rounds, verbose_eval=False)

    return model

def optimize_model(X_train, y_train, X_val, y_val, n_iter=5):
    param_grid = {
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0]
    }
    sampler = list(ParameterSampler(param_grid, n_iter=n_iter, random_state=42))

    best_rmse = float("inf")
    best_model, best_params = None, None

    for param in sampler:
        trial_params = {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "seed": 42,
            **param
        }

        model = train_model(X_train, y_train, X_val, y_val, params=trial_params)
        predictions = model.predict(xgb.DMatrix(X_val))
        score = rmse(y_val, predictions)
        if score < best_rmse:
            best_rmse, best_model, best_params = score, model, param

    print(f"Best parameters: {best_params}, Val RMSE: {best_rmse}")
    return best_model, best_params

def bagging_ensemble(X_train, y_train, X_val, y_val, n_iter=5):
    models = []
    for i in range(n_iter):
        boot_index = np.random.choice(len(X_train), size=len(X_train), replace=True)
        X_boot, y_boot = X_train.iloc[boot_index], y_train.iloc[boot_index]
        model = train_model(X_train, y_train, X_val, y_val)
        models.append(model)
    return models

def bagging_predictions(models, i):
    predictions = np.column_stack([model.predict(xgb.DMatrix(i)) for model in models])
    return np.mean(predictions, axis=1)

def rmse(y_true, y_prediction):
    return np.sqrt(mean_squared_error(y_true, y_prediction))

def mape(y_true, y_prediction):
    epsilon = 1e-8
    return np.mean(np.abs((y_true - y_prediction) / (y_true + epsilon))) * 100

def print_pm_feature_importances(model_pm):
    print("Feature importance (pm2.5 model): ")
    try:
        importances = model_pm.get_score(importance_type="gain")
        top_ten = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
        for key, value in top_ten:
            print(f"{key}: {value:.4f}")
    except Exception as e:
        print(e)

def main():
    df = import_data()
    df = prepare_data(df)
    df = create_time_features(df)

    numerical_features = ["temp", "tempmax", "tempmin", "feelslike", "dew", "windgust", "windspeed", "pressure", "cloudcover", "solarradiation", "solarenergy", "uvindex", "pm2.5", "no2", "co2"]
    numerical_features = [columns for columns in numerical_features if columns in df.columns]

    columns_to_lags = [columns for columns in ["pm2.5", "no2", "co2", "temp", "humidity"] if columns in df.columns]
    df = add_lag_features(df, columns_to_lags, lags=[1, 2, 3, 6, 24])
    df = df.dropna().reset_index(drop=True)

    features = [columns for columns in df.columns if columns not in ["datetimeEpoch", "datetime"]]
    features = [columns for columns in features if pd.api.types.is_numeric_dtype(df[columns])]

    df = df.sort_values("datetimeEpoch").reset_index(drop=True)
    df_length = len(df)
    test_fraction = 0.2
    split_index = int((1 - test_fraction) * df_length)

    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    val_fraction = 0.1
    val_index = int((1 - val_fraction) * len(train_df))
    train_df_sub = train_df.iloc[:val_index]
    val_df = train_df.iloc[val_index:]

    print(f"Rows: total={df_length}, train={len(train_df_sub)}, val={len(val_df)}, test={len(test_df)}")

    target_temp = "temp"
    target_pm = "pm2.5"
    target_hr = "healthRiskScore"
    assert target_temp in df.columns, f"{target_temp} not in dataset"
    assert target_pm in df.columns, f"{target_pm} not in dataset"
    assert target_hr in df.columns, f"{target_hr} not in dataset"

    X_train = train_df_sub[features]
    y_train_temp = train_df_sub[target_temp]
    y_train_pm = train_df_sub[target_pm]
    y_train_hr = train_df_sub[target_hr]

    X_val = val_df[features]
    y_val_temp = val_df[target_temp]
    y_val_pm = val_df[target_pm]
    y_val_hr = val_df[target_hr]

    X_test = test_df[features]
    y_test_temp = test_df[target_temp]
    y_test_pm = test_df[target_pm]
    y_test_hr = test_df[target_hr]

    print("temp training...")
    model_temp = train_model(X_train, y_train_temp, X_val, y_val_temp)
    y_prediction_temp = model_temp.predict(xgb.DMatrix(X_test))
    rmse_temp = rmse(y_test_temp, y_prediction_temp)
    mape_temp = mape(y_test_temp, y_prediction_temp)
    print(f"temp rmse: {rmse_temp:.4f}, mape: {mape_temp:.2f}%")

    print("pm2.5 training...")
    model_pm = train_model(X_train, y_train_pm, X_val, y_val_pm)
    y_prediction_pm = model_pm.predict(xgb.DMatrix(X_test))
    rmse_pm = rmse(y_test_pm, y_prediction_pm)
    mape_pm = mape(y_test_pm, y_prediction_pm)
    print(f"pm2.5 rmse: {rmse_pm:.4f}, mape: {mape_pm:.2f}%")

    print("healthRiskScore training...")
    model_hr = train_model(X_train, y_train_hr, X_val, y_val_hr)
    y_prediction_hr = model_hr.predict(xgb.DMatrix(X_test))
    rmse_hr = rmse(y_test_hr, y_prediction_hr)
    mape_hr = mape(y_test_hr, y_prediction_hr)
    print(f"healthRiskScore rmse: {rmse_hr:.4f}, mape: {mape_hr:.2f}%")

    reg_params = {
        "objective": "reg:squarederror",
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "alpha": 0.5,
        "tree_method": "hist",
        "seed": 42
    }

    print("temp training with regulation...")
    regularized_temp = train_model(X_train, y_train_temp, X_val, y_val_temp, params=reg_params)
    y_reg_prediction_temp = regularized_temp.predict(xgb.DMatrix(X_test))
    rmse_reg_temp = rmse(y_test_temp, y_reg_prediction_temp)
    mape_reg_temp = mape(y_test_temp, y_reg_prediction_temp)
    print(f"temp regularized rmse: {rmse_temp:.4f}, mape: {mape_temp:.2f}%")

    print("pm2.5 training with regulation...")
    regularized_pm = train_model(X_train, y_train_pm, X_val, y_val_pm, params=reg_params)
    y_reg_prediction_pm = regularized_pm.predict(xgb.DMatrix(X_test))
    rmse_reg_pm = rmse(y_test_pm, y_reg_prediction_pm)
    mape_reg_pm = mape(y_test_pm, y_reg_prediction_pm)
    print(f"pm2.5 regularized rmse: {rmse_reg_pm:.4f}, mape: {mape_reg_pm:.2f}%")

    print("healthRiskScore training with regulation...")
    regularized_hr = train_model(X_train, y_train_hr, X_val, y_val_hr, params=reg_params)
    y_reg_prediction_hr = regularized_hr.predict(xgb.DMatrix(X_test))
    rmse_reg_hr = rmse(y_test_hr, y_reg_prediction_hr)
    mape_reg_hr = mape(y_test_hr, y_reg_prediction_hr)
    print(f"healthRiskScore regulaized rmse: {rmse_reg_hr:.4f}, mape: {mape_reg_hr:.2f}%")

    print("Optimizing temp model...")
    optim_model_temp, best_params_temp = optimize_model(X_train, y_train_temp, X_val, y_val_temp)
    y_optim_temp = optim_model_temp.predict(xgb.DMatrix(X_test))
    rmse_optim_temp = rmse(y_test_temp, y_optim_temp)
    mape_optim_temp = mape(y_test_temp, y_optim_temp)

    print("Optimizing pm2.5 model...")
    optim_model_pm, best_params_pm = optimize_model(X_train, y_train_pm, X_val, y_val_pm)
    y_optim_prediction_pm = optim_model_pm.predict(xgb.DMatrix(X_test))
    rmse_optim_pm = rmse(y_test_pm, y_optim_prediction_pm)
    mape_optim_pm = mape(y_test_pm, y_optim_prediction_pm)

    print("Optimizing healthRiskScore model...")
    optim_model_hr, best_params_hr = optimize_model(X_train, y_train_hr, X_val, y_val_hr)
    y_optim_prediction_hr = optim_model_hr.predict(xgb.DMatrix(X_test))
    rmse_optim_hr = rmse(y_test_hr, y_optim_prediction_hr)
    mape_optim_hr = mape(y_test_hr, y_optim_prediction_hr)

    print("Bagging ensemble temp model...")
    ensemble_models_temp = bagging_ensemble(X_train, y_train_temp, X_val, y_val_temp, n_iter=5)
    y_ensemble_prediction_temp = bagging_predictions(ensemble_models_temp, X_test)
    rmse_ensemble_temp = rmse(y_test_temp, y_ensemble_prediction_temp)
    mape_ensemble_temp = mape(y_test_temp, y_ensemble_prediction_temp)

    print("Bagging ensemble pm2.5 model...")
    ensemble_models_pm = bagging_ensemble(X_train, y_train_pm, X_val, y_val_pm, n_iter=5)
    y_ensemble_prediction_pm = bagging_predictions(ensemble_models_pm, X_test)
    rmse_ensemble_pm = rmse(y_test_pm, y_ensemble_prediction_pm)
    mape_ensemble_pm = mape(y_test_pm, y_ensemble_prediction_pm)

    print("Bagging ensemble healthRiskScore model...")
    ensemble_models_hr = bagging_ensemble(X_train, y_train_hr, X_val, y_val_hr, n_iter=5)
    y_ensemble_prediction_hr = bagging_predictions(ensemble_models_hr, X_test)
    rmse_ensemble_hr = rmse(y_test_hr, y_ensemble_prediction_hr)
    mape_ensemble_hr = mape(y_test_hr, y_ensemble_prediction_hr)

    os.makedirs("artifacts", exist_ok=True)
    model_temp.save_model("./artifacts/model_temp.model")
    model_pm.save_model("./artifacts/model_pm2_5.xgb")
    model_hr.save_model("./artifacts/model_healthrisk.xgb")
    regularized_temp.save_model("./artifacts/regularized_temp.model")
    regularized_pm.save_model("./artifacts/regularized_pm2_5.xgb")
    regularized_hr.save_model("./artifacts/regularized_healthrisk.xgb")
    optim_model_temp.save_model("./artifacts/optim_model_temp.model")
    optim_model_pm.save_model("./artifacts/optim_model_pm2_5.xgb")
    optim_model_hr.save_model("./artifacts/optim_model_healthrisk.xgb")

    results_df = test_df[["datetimeEpoch"]].copy()
    results_df["y_true_temp"] = y_test_temp.values
    results_df["y_prediction_temp"] = y_prediction_temp
    results_df["y_true_pm2.5"] = y_test_pm.values
    results_df["y_prediction_pm2.5"] = y_prediction_pm
    results_df["y_true_hr"] = y_test_hr.values
    results_df["y_prediction_hr"] = y_prediction_hr
    results_df.to_csv("./artifacts/test_predictions.csv", index=False)

    metrics = {
        "temp_rmse": rmse_temp,
        "temp_mape": mape_temp,
        "pm2.5_rmse": rmse_pm,
        "pm2.5_mape": mape_pm,
        "healthRiskScore_rmse": rmse_hr,
        "healthRiskScore_mape": mape_hr,
        "train_rows": len(train_df_sub),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
    }
    pd.Series(metrics).to_csv("./artifacts/metrics.csv", header=True)

    eval_results = {
        "temp_baseline": (rmse_temp, mape_temp),
        "temp_regularized": (rmse_reg_temp, mape_reg_temp),
        "temp_optimized": (rmse_optim_temp, mape_optim_temp),
        "temp_ensemble": (rmse_ensemble_temp, mape_ensemble_temp),
        "pm2.5_baseline": (rmse_pm, mape_pm),
        "pm2.5_regularized": (rmse_reg_pm, mape_reg_pm),
        "pm2.5_optimized": (rmse_optim_pm, mape_optim_pm),
        "pm2.5_ensemble": (rmse_ensemble_pm, mape_ensemble_pm),
        "healthRiskScore_baseline": (rmse_hr, mape_hr),
        "healthRiskScore_regularized": (rmse_reg_hr, mape_reg_hr),
        "healthRiskScore_optimized": (rmse_optim_hr, mape_optim_hr),
        "healthRiskScore_ensemble": (rmse_ensemble_hr, mape_ensemble_hr)
    }

    for model_name, (rmse_value, mape_value) in eval_results.items():
        print(f"{model_name} RMSE: {rmse_value:.4f}, MAPE: {mape_value:.2f}%")

    pd.DataFrame([{"model": key, "rmse": value[0], "mape": value[1]} for key, value in eval_results.items()]).to_csv("./artifacts/eval_results.csv", index=False)

    print("Artifacts saved to ./artifacts")
    print_pm_feature_importances(model_pm)

if __name__ == "__main__":
    main()
