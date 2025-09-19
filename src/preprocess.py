import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess(data: pd.DataFrame,cfg):
   
    data = data.copy()
    # Split features and target
    X = data.drop(columns=[cfg.dataset.target])
    y = data[cfg.dataset.target ]

    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.training.test_size, random_state=cfg.training.random_state
    )

    # Standardize numeric features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test
