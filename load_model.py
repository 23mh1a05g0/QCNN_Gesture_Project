import torch
from model import QCNN

model = QCNN()

model.load_state_dict(
    torch.load("qcnn_model.pth", map_location="cpu")
)

model.eval()

print("Model Loaded Successfully!")