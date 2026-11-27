
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

print(model)

# import torch
# from torchvision import datasets,transforms
# import matplotlib.pyplot as plt

# #convert image into tenser
# transform=transforms.ToTensor()

# #Download the training dataset
# train_data=datasets.MNIST(
#     root="./data",
#     train=True,
#     download=True,
#     transform=transform
# )

# #Download the test dataset
# test_data=datasets.MNIST(
#     root="./data",
#     train=False,
#     download=True,
#     transform=transform
# )

# print("tr_i",len(train_data))
# print("ts_i",len(test_data))


# image, label = train_data[0]

# # print("Image shape:", image.shape)
# # print("Actual digit:", label)

# #plt.imshow(image.squeeze(), cmap="gray")
# #plt.title(f"Digit: {label}")
# #plt.show()
# image, label = train_data[0]    

# flattened_image = image.view(-1)

# print("Original shape:", image.shape)
# print("Flattened shape:", flattened_image.shape)
