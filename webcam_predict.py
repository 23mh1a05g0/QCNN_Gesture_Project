import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image

from model import QCNN

# Load trained model
model = QCNN()
model.load_state_dict(
    torch.load("qcnn_model.pth", map_location="cpu")
)
model.eval()

# ASL classes
classes = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','del','nothing','space'
]

# Word mapping
gesture_map = {
    "A": "Hello",
    "B": "Hi",
    "C": "Bye",
    "D": "Sorry",
    "E": "Stop",
    "F": "Thanks",
    "G": "Yes",
    "H": "No",
    "I": "Help",
    "J": "Welcome"
}

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    # Hand ROI box
    x1 = int(w * 0.30)
    y1 = int(h * 0.20)

    x2 = int(w * 0.70)
    y2 = int(h * 0.80)

    roi = frame[y1:y2, x1:x2]

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    # Preprocess ROI
    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)

    img = transform(img)
    img = img.unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output, dim=1).item()

    letter = classes[pred]

    # Show only words
    if letter in gesture_map:
        text = gesture_map[letter]
    else:
        text = "Unknown"

    cv2.putText(
        frame,
        f"Gesture: {text}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "QCNN Gesture Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()