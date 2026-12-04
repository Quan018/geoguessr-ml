import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

# Load a model that has already learned visual patterns.
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)

# Remove its original classifier, keeping its image processing.
model.fc = torch.nn.Identity()
model.eval()

# Use your Mac's GPU.
device = torch.device("mps")
model = model.to(device)

# Open a photo and prepare it in the format the model expects.
image = Image.open("data/464804747946887.jpg").convert("RGB")
prepare_image = weights.transforms()
image_tensor = prepare_image(image).unsqueeze(0).to(device)

# Extract the image's learned numerical representation.
with torch.inference_mode():
    features = model(image_tensor)

print("Image dimensions:", image.size)
print("Prepared input shape:", image_tensor.shape)
print("Extracted features shape:", features.shape)

print("First 10 feature values:", features[0, :10].tolist())

# Our new classifier: 512 input features → 10 country scores.
classifier = torch.nn.Linear(512, 10).to(device)
classifier.eval()

with torch.inference_mode():
    scores = classifier(features)
    probabilities = torch.softmax(scores, dim=1)

print("Classifier output shape:", scores.shape)
print("Country probabilities:", probabilities[0].tolist())
