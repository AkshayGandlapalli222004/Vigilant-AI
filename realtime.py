import cv2
import torch
from transformers import DetrImageProcessor, DetrForObjectDetection
import time
import requests
import subprocess

# -----------------------
# Device (Apple GPU)
# -----------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# -----------------------
# Load DETR
# -----------------------
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
model.to(device)
model.eval()

# -----------------------
# Webcam
# -----------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

frame_count = 0
last_results = None
last_llm_time = 0
scene_description = "Analyzing scene..."
previous_labels = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # -----------------------
    # Run detection every 10 frames
    # -----------------------
    if frame_count % 10 == 0:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        inputs = processor(images=rgb_frame, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor([rgb_frame.shape[:2]]).to(device)

        results = processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=0.8
        )[0]

        last_results = results

    labels_detected = []

    # -----------------------
    # Draw detections
    # -----------------------
    if last_results is not None:
        for score, label, box in zip(
            last_results["scores"],
            last_results["labels"],
            last_results["boxes"]
        ):
            box = box.tolist()
            label_name = model.config.id2label[label.item()]
            labels_detected.append(label_name)

            cv2.rectangle(
                frame,
                (int(box[0]), int(box[1])),
                (int(box[2]), int(box[3])),
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                label_name,
                (int(box[0]), int(box[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    # -----------------------
    # Scene change detection
    # -----------------------
    current_labels = sorted(list(set(labels_detected)))

    if (
        current_labels != previous_labels
        and current_labels
        and time.time() - last_llm_time > 5
    ):
        prompt = (
            f"Detected objects: {current_labels}. "
            f"Describe the scene naturally in one short sentence."
        )

        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "mistral",
                    "prompt": prompt,
                    "stream": False
                }
            )

            scene_description = response.json()["response"].strip()
            previous_labels = current_labels
            last_llm_time = time.time()

            # -----------------------
            # Voice narration (macOS)
            # Stop previous speech first
            # -----------------------
            subprocess.run(["killall", "say"], stderr=subprocess.DEVNULL)
            subprocess.Popen(["say", scene_description])

        except:
            scene_description = "LLM connection error"

    # -----------------------
    # Display narration
    # -----------------------
    cv2.putText(
        frame,
        scene_description[:90],
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.imshow("Real-Time Vision + Mistral (Press Q to Quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()