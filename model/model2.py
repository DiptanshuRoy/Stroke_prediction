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
from imblearn.over_sampling import SMOTE

# Reproducibility
torch.manual_seed(42)

# Load the data
data_path = Path('../data/processed/clean.csv')
df = pd.read_csv(data_path)
print(df['stroke'].value_counts(normalize=True))

# Standardize features
scale = StandardScaler()
X = df.drop(['stroke'], axis=1)
y = df['stroke']
X = scale.fit_transform(X)

# Split the dataset
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42, stratify=y_trainval)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_re, y_train_re = smote.fit_resample(X_train, y_train)

# Convert to PyTorch tensors
train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train_re, dtype=torch.float32),
                                               torch.tensor(y_train_re.values, dtype=torch.float32).unsqueeze(1))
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
            nn.Linear(X.shape[1], 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

model = nn_model()

class_counts = y_train.value_counts().sort_index().to_numpy()
total = class_counts.sum()
class_weights = torch.tensor([total / c for c in class_counts], dtype=torch.float32)

criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights[1])  # Stroke class is 1

# Focal Loss
#class FocalLoss(nn.Module):
    #def __init__(self, alpha=5, gamma=1):
        #super(FocalLoss, self).__init__()
        #self.alpha = alpha
        #self.gamma = gamma

    #def forward(self, inputs, targets):
        #BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        #pt = torch.exp(-BCE_loss)
        #return (self.alpha * (1 - pt) ** self.gamma * BCE_loss).mean()

#criterion = FocalLoss(alpha=9, gamma=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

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

    scheduler.step()

    # Validation accuracy every 10 epochs
    if (epoch + 1) % 10 == 0:
        model.eval()
        correct = 0
        total = 0
        threshold = 0.3
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                logits = model(x_batch)
                probs = torch.sigmoid(logits)
                predicted = (probs > threshold).float()
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}/{n_epoch}, Loss: {running_loss:.4f}, Val Accuracy: {accuracy:.2f}%, LR: {scheduler.get_last_lr()[0]:.6f}")

# Evaluate on test set
model.eval()
y_true = []
y_pred_list = []

threshold = 0.3
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        logits = model(x_batch)
        probs = torch.sigmoid(logits)
        predicted = (probs > threshold).float()
        y_true.extend(y_batch.cpu().numpy())
        y_pred_list.extend(predicted.cpu().numpy())

print("\nClassification Report:")
print(classification_report(y_true, y_pred_list, digits=4))
