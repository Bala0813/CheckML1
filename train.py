import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


def load_data(file_path):
    dataframe = pd.read_csv(file_path)
    return dataframe


def preprocess_data(dataframe):
    cleaned_dataframe = dataframe.drop(columns=["order_id", "order_date", "customer_name", "product_name"])
    cleaned_dataframe = pd.get_dummies(cleaned_dataframe, dtype=int)
    return cleaned_dataframe


def train_model(features, target):
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
    model.fit(features, target)
    return model


def save_model(model, file_path):
    joblib.dump(model, file_path)
    return file_path


if __name__ == "__main__":
    training_dataframe = load_data("data/ecommerce_sales_data.csv")

    cleaned_dataframe = preprocess_data(training_dataframe)

    cleaned_dataframe.to_csv("data/cleaned_sales_data.csv", index=False)

    features = cleaned_dataframe.drop(columns=["total_revenue"])
    target = cleaned_dataframe["total_revenue"]

    features_train, features_test, target_train, target_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = train_model(features_train, target_train)

    predictions_test = model.predict(features_test)
    mae = mean_absolute_error(target_test, predictions_test)
    r2 = r2_score(target_test, predictions_test)

    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"R2 Score: {r2:.4f}")

    saved_path = save_model(model, "trained_model.pkl")
    print(f"Model saved to: {saved_path}")

    prediction_dataframe = load_data("data/ecommerce_prediction_data.csv")
    original_prediction_dataframe = prediction_dataframe.copy()

    cleaned_prediction_dataframe = preprocess_data(prediction_dataframe)

    training_columns = features.columns
    cleaned_prediction_dataframe = cleaned_prediction_dataframe.reindex(columns=training_columns, fill_value=0)

    predicted_revenue = model.predict(cleaned_prediction_dataframe)

    original_prediction_dataframe["predicted_revenue"] = predicted_revenue.round(2)
    original_prediction_dataframe.to_csv("predicted_customers.csv", index=False)

    print(f"Predictions saved to: predicted_customers.csv")
    print(f"Sample predictions:")
    print(original_prediction_dataframe[["order_id", "customer_name", "unit_price", "quantity", "discount_percentage", "predicted_revenue"]].head(10).to_string(index=False))
