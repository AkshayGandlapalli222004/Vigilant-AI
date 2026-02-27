from transformers import DetrImageProcessor, DetrForObjectDetection
from PIL import Image
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Load DETR model locally (will download first time)
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

# Load your image
image = Image.open("jemma.png")

inputs = processor(images=image, return_tensors="pt")

outputs = model(**inputs)

# Convert outputs
target_sizes = torch.tensor([image.size[::-1]])
results = processor.post_process_object_detection(
    outputs,
    target_sizes=target_sizes,
    threshold=0.8
)[0]

# Draw detections
fig, ax = plt.subplots(1)
ax.imshow(image)

labels_detected = []

for score, label, box in zip(
    results["scores"],
    results["labels"],
    results["boxes"]
):
    box = box.tolist()
    label_name = model.config.id2label[label.item()]
    labels_detected.append(label_name)

    rect = patches.Rectangle(
        (box[0], box[1]),
        box[2] - box[0],
        box[3] - box[1],
        linewidth=2,
        edgecolor='r',
        facecolor='none'
    )
    ax.add_patch(rect)
    ax.text(box[0], box[1],
            f"{label_name} {score:.2f}",
            color='red')

plt.show(block=False)
plt.pause(3)   # show image for 3 seconds
plt.close()

print("Detected labels:", labels_detected)

import requests
import json

unique_labels = list(set(labels_detected))

prompt = f"Detected objects: {unique_labels}. Describe the scene naturally in one sentence."

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "mistral",
        "prompt": prompt,
        "stream": False
    }
)

result = response.json()

print("\nScene Description:")
print(result["response"])