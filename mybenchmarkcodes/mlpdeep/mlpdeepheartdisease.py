import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load data & replace impossible 0s with NaN
df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

# 2. Target (0 = Healthy, 1 = Heart Disease) & feature split
y = (df["num"] > 0).astype(int).values
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")

X_train, X_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.25, random_state=42
)

# 3. Preprocessing pipeline (dense output for PyTorch)
num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)

preprocessor = make_column_transformer(
    (num_pipe, make_column_selector(dtype_include="number")),
    (cat_pipe, make_column_selector(dtype_exclude="number")),
)

X_train = preprocessor.fit_transform(X_train)
X_test  = preprocessor.transform(X_test)

# 4. Convert to PyTorch float32 tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)

# 5. Exact MLPdeep architecture
class MLPdeep(nn.Module):
    def __init__(self, input_size=8, hidden_size=8):
        super().__init__()
        self.layer1  = nn.Linear(input_size, hidden_size)
        self.layer2  = nn.Linear(hidden_size, hidden_size)
        self.layer3  = nn.Linear(hidden_size, hidden_size)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        self.output  = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.dropout(self.relu(self.layer1(x)))
        x = self.dropout(self.relu(self.layer2(x)))
        x = self.relu(self.layer3(x))
        return self.output(x).squeeze()

# 6. Exact hyperparameters
torch.manual_seed(42)
model = MLPdeep(input_size=X_train.shape[1], hidden_size=8)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.018)

# 7. Training loop
for epoch in range(200):
    model.train()
    logits = model(X_train)
    loss = criterion(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f}")

# 8. Evaluation & parameter count
model.eval()
with torch.no_grad():
    train_preds = (torch.sigmoid(model(X_train)) >= 0.5).float()
    test_preds  = (torch.sigmoid(model(X_test)) >= 0.5).float()

    print(f"\nTrain Accuracy: {(train_preds == y_train).float().mean():.4f}")
    print(f"Test Accuracy:  {(test_preds == y_test).float().mean():.4f}")

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")
