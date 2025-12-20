import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


def main():
    print("Crop Prediction System Started\n")

    # =========================
    # Load dataset
    # =========================
    try:
        data = pd.read_csv("datafile.csv")
    except FileNotFoundError:
        print("ERROR: datafile.csv not found in the project directory")
        return

    data.columns = data.columns.str.strip()

    print("Dataset Columns:")
    print(data.columns)
    print()

    # =========================
    # Target and features
    # =========================
    target_col = "Crop"
    feature_cols = data.columns[1:]

    # Convert features to numeric
    data[feature_cols] = data[feature_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    # Drop missing values
    data = data.dropna()

    # Encode target labels
    le = LabelEncoder()
    data[target_col] = le.fit_transform(data[target_col])

    X = data[feature_cols].values
    y = data[target_col].values

    # =========================
    # Train model on full data
    # =========================
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)

    print("Model Training Completed")
    print("Note: Model trained on full dataset due to limited samples\n")

    # =========================
    # Prediction using real sample
    # =========================
    sample = X[0].reshape(1, -1)
    predicted_class = model.predict(sample)
    predicted_crop = le.inverse_transform(predicted_class)[0]

    print("Sample Input (Year-wise Production):")
    print(pd.Series(X[0], index=feature_cols))
    print()

    print("Predicted Crop:")
    print(predicted_crop)

    print("\nCrop Prediction System Finished")


# =========================
# PYCHARM ENTRY POINT
# =========================
if __name__ == "__main__":
    main()
