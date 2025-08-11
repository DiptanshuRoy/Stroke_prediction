import torch
import torch.nn as nn
from torchvision import transforms
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import torch.nn.functional as F

# Reproducibility
torch.manual_seed(42)

# Load the data
data_path = Path('../data/processed/clean.csv')
df = pd.read_csv(data_path)
print(df['stroke'].value_counts(normalize=True))

# Standardize features
scale = StandardScaler()
X = df.drop('stroke', axis=1)
y = df['stroke']
X = scale.fit_transform(X)

# Split the dataset
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42, stratify=y_trainval)

# Convert to PyTorch tensors
train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                               torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1))
val_dataset = torch.utils.data.TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                             torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1))
test_dataset = torch.utils.data.TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                                              torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Define the model
class nn_model(nn.Module):
    def __init__(self):
        super(nn_model, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(X.shape[1], 64),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        return self.net(x)  # No sigmoid here because we use BCEWithLogitsLoss

model = nn_model()

# Weighted binary loss for class imbalance
# Weights are applied to the POSITIVE class only with pos_weight in BCEWithLogitsLoss
pos_weight = torch.tensor([y_train.value_counts()[0] / y_train.value_counts()[1]])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
n_epoch = 500
for epoch in range(n_epoch):
    model.train()
    running_loss = 0.0
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation accuracy every 10 epochs
    if (epoch + 1) % 10 == 0:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                logits = model(x_batch)
                probs = torch.sigmoid(logits)
                predicted = (probs > 0.5).float()
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}/{n_epoch}, Loss: {running_loss:.4f}, Val Accuracy: {accuracy:.2f}%")

# Evaluate on test set
model.eval()
y_true = []
y_pred_list = []

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        logits = model(x_batch)
        probs = torch.sigmoid(logits)
        predicted = (probs > 0.5).float()
        y_true.extend(y_batch.cpu().numpy())
        y_pred_list.extend(predicted.cpu().numpy())

# Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred_list, digits=4))
