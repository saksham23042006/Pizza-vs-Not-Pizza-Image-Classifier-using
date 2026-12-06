import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score


# 1. Set Dataset Path

pizza_folder = r"C:\Users\Admin\Downloads\archive (1)\pizza_not_pizza\pizza"

not_pizza_folder = r"C:\Users\Admin\Downloads\archive (1)\pizza_not_pizza\not_pizza"

image_size = 150

images = []
labels = []


# 2. Load Pizza Images

for image_name in os.listdir(pizza_folder):

    image_path = os.path.join(pizza_folder, image_name)

    image = cv2.imread(image_path)

    if image is not None:

        image = cv2.resize(image, (image_size, image_size))

        images.append(image)
        labels.append(1)


# 3. Load Not Pizza Images

for image_name in os.listdir(not_pizza_folder):

    image_path = os.path.join(not_pizza_folder, image_name)

    image = cv2.imread(image_path)

    if image is not None:

        image = cv2.resize(image, (image_size, image_size))

        images.append(image)
        labels.append(0)


# 4. Convert Images into Arrays

images = np.array(images)
labels = np.array(labels)

print("Total Images:", len(images))


# 5. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


# 6. Normalize Images

X_train = X_train / 255.0
X_test = X_test / 255.0


# Convert Images into PyTorch Format

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


# Change Image Format

X_train = X_train.permute(0, 3, 1, 2)
X_test = X_test.permute(0, 3, 1, 2)


# 7. Create DataLoader

train_data = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True
)


# 8. Create CNN Model

model = nn.Sequential(

    nn.Conv2d(3, 32, 3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 32, 3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),

    nn.Linear(64 * 17 * 17, 64),
    nn.ReLU(),

    nn.Linear(64, 1)

)


# 9. Define Loss and Optimizer

loss_function = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 10. Train CNN Model

epochs = 10

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        output = model(images).squeeze(1)

        loss = loss_function(output, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        "Epoch:",
        epoch + 1,
        "Loss:",
        round(total_loss, 4)
    )


# 11. Save Model

torch.save(model.state_dict(), "pizza_model.pth")

print("Model Saved Successfully!")


# 12. Test Model

model.eval()

with torch.no_grad():

    predictions = model(X_test).squeeze(1)

    predictions = torch.sigmoid(predictions)

    predictions = (predictions >= 0.5).int()

    accuracy = accuracy_score(
        y_test.numpy(),
        predictions.numpy()
    )

print("Model Accuracy:", accuracy * 100, "%")


# 13. Confusion Matrix

cm = confusion_matrix(
    y_test.numpy(),
    predictions.numpy()
)

print("Confusion Matrix:")
print(cm)


# 14. Display Training Result

plt.figure(figsize=(6, 4))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.colorbar()

plt.show()


# 15. Predict One Image

image_path = r"C:\Users\Admin\Downloads\test_pizza.jpg"

image = cv2.imread(image_path)

if image is not None:

    image = cv2.resize(image, (150, 150))

    image = image / 255.0

    image = torch.tensor(image, dtype=torch.float32)

    image = image.permute(2, 0, 1)

    image = image.unsqueeze(0)

    model.eval()

    with torch.no_grad():

        result = model(image)

        result = torch.sigmoid(result)

    plt.imshow(cv2.cvtColor(
        cv2.imread(image_path),
        cv2.COLOR_BGR2RGB
    ))

    plt.axis("off")
    plt.show()

    if result.item() >= 0.5:

        print("Prediction: PIZZA")

    else:

        print("Prediction: NOT PIZZA")

else:

    print("Image Not Found!")