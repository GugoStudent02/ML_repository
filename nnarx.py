import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from scipy.io import loadmat
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from keras_flops import get_flops


def create_windows(u, y, window=30):
    X, Y = [], []
    for i in range(window, len(u)):
        past_u = u[i-window:i]     # (window, 6)
        past_y = y[i-window:i]     # (window, 6)

        # Flatten → (window * 12,)
        X.append( np.hstack([past_u, past_y]).flatten() )
        Y.append( y[i] )  # next-step y(t)

    return np.array(X), np.array(Y)


def main():
    # Load the MATLAB dataset
    data = loadmat("forward_identification_without_raw_data.mat")

    u_train = data["u_train"].T
    y_train = data["y_train"].T

    u_test = data["u_test"].T
    y_test = data["y_test"].T

    print("Data loaded successfully.")

    u_scaler = StandardScaler()
    y_scaler = StandardScaler()
    u_test_scaler = StandardScaler()
    y_test_scaler = StandardScaler()

    u_norm = u_scaler.fit_transform(u_train)
    y_norm = y_scaler.fit_transform(y_train)
    u_test_norm = u_test_scaler.fit_transform(u_test)
    y_test_norm = y_test_scaler.fit_transform(y_test)

    X_train, Y_train = create_windows(u_norm, y_norm, window=30)
    X_test, Y_test = create_windows(u_test_norm, y_test_norm, window=30)

    print("X_train shape:", X_train.shape)
    print("Y_train shape:", Y_train.shape)

    print("X_test shape:", X_test.shape)
    print("Y_test shape:", Y_test.shape)

    input_dim = X_train.shape[1]

    model = Sequential([
        InputLayer(input_shape=(input_dim,)),
        Dense(256, activation='relu'),
        Dense(256, activation='relu'),
        Dense(128, activation='relu'),
        Dense(6)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.summary()


    start_time = time.time()
    history = model.fit(
        X_train, Y_train,
        epochs=50,
        batch_size=128,
        validation_split=0.1,
        shuffle=False
    )
    end_time = time.time()

    test_loss = model.evaluate(X_test, Y_test, verbose=0)
    y_pred_test = model.predict(X_test, verbose=0)

    y_pred_test_real = y_scaler.inverse_transform(y_pred_test)
    y_test_real = y_scaler.inverse_transform(Y_test)

    mae_test = mean_absolute_error(y_test_real, y_pred_test_real)

    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train & Validation Loss')
    plt.show()
    

    print(f"Training time: {end_time - start_time:.2f} seconds")
    print("Test MSE:", test_loss)
    print("Test MAE (deg):", mae_test)



if __name__ == "__main__":
    main()