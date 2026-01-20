import time
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from scipy.io import loadmat
from ptflops import get_model_complexity_info
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader



def create_windows(u, y, window=30):
    X, Y = [], []
    for i in range(window, len(u)):
        past_u = u[i-window:i]     # (window, 6)
        past_y = y[i-window:i]     # (window, 6)

        # Flatten → (window * 12,)
        X.append(np.hstack([past_u, past_y]).flatten())
        Y.append(y[i])  # next-step y(t)

    return np.array(X), np.array(Y)


def main():
    # ---------------- DATA KISMI AYNI ----------------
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
    X_test, Y_test   = create_windows(u_test_norm, y_test_norm, window=30)

    print("X_train shape:", X_train.shape)
    print("Y_train shape:", Y_train.shape)
    print("X_test shape:", X_test.shape)
    print("Y_test shape:", Y_test.shape)

    input_dim = X_train.shape[1]
    output_dim = Y_train.shape[1]

    # ANN Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    class ANN(nn.Module):
        def __init__(self, input_dim, output_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, output_dim)
            )

        def forward(self, x):
            return self.net(x)

    model = ANN(input_dim, output_dim).to(device)
    print(model)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 0.1 validation split
    n_samples = X_train.shape[0]
    val_size = int(0.1 * n_samples)

    X_tr, Y_tr = X_train[:-val_size], Y_train[:-val_size]
    X_val, Y_val = X_train[-val_size:], Y_train[-val_size:]

    # numpy → tensor
    X_tr_tensor = torch.tensor(X_tr, dtype=torch.float32)
    Y_tr_tensor = torch.tensor(Y_tr, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    Y_val_tensor = torch.tensor(Y_val, dtype=torch.float32)

    train_dataset = TensorDataset(X_tr_tensor, Y_tr_tensor)
    val_dataset   = TensorDataset(X_val_tensor, Y_val_tensor)

    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

    epochs = 50
    history_loss = []
    history_val_loss = []

    # Training loop
    start_time = time.time()

    for epoch in range(epochs):
        # Train
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        epoch_loss = sum(train_losses) / len(train_losses)

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                v_loss = criterion(preds, yb)
                val_losses.append(v_loss.item())

        epoch_val_loss = sum(val_losses) / len(val_losses)

        history_loss.append(epoch_loss)
        history_val_loss.append(epoch_val_loss)

        print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.6f} - val_loss: {epoch_val_loss:.6f}")

    end_time = time.time()

    macs, params = get_model_complexity_info(
        model,
        (input_dim,),
        as_strings=True,
        print_per_layer_stat=True,
        verbose=True
    )

    # Test Evaluation
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32).to(device)

        y_pred_test_tensor = model(X_test_tensor)
        test_loss = criterion(y_pred_test_tensor, Y_test_tensor).item()

        y_pred_test = y_pred_test_tensor.cpu().numpy()

    y_pred_test_real = y_scaler.inverse_transform(y_pred_test)
    y_test_real = y_scaler.inverse_transform(Y_test)

    mae_test = mean_absolute_error(y_test_real, y_pred_test_real)

    # Loss Graph
    plt.plot(history_loss, label='Train Loss')
    plt.plot(history_val_loss, label='Validation Loss')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train & Validation Loss')
    plt.show()

    print(f"Training time: {end_time - start_time:.2f} seconds")
    print("Test MSE:", test_loss)
    print("Test MAE (deg):", mae_test)
    print("Model MACs :", macs)
    print("Model Params:", params)


if __name__ == "__main__":
    main()
