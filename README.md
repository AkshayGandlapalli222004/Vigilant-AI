🛡️ Vigilant-AI
Real-Time Vision-Language Security Assistant (Fully Offline)

Vigilant-AI is an intelligent real-time monitoring system that combines computer vision and a locally running large language model to detect environmental changes, reason about potential intrusions, and provide live voice alerts — completely offline.

🚀 Key Features

🎥 Real-time object detection using DETR ResNet-50

🧠 Intelligent scene change detection

🤖 Local LLM reasoning via Mistral

🔊 Live voice narration and alerts

🔒 Fully offline execution (no cloud APIs)

⚡ CPU / GPU support (MPS on macOS, CPU on Windows, CUDA optional)

🏗️ System Architecture
Webcam
   ↓
Object Detection (DETR)
   ↓
Scene Change Detection Logic
   ↓
Local LLM (Mistral via Ollama)
   ↓
Text-to-Speech Output
🛠️ Tech Stack

Python

OpenCV

PyTorch

Hugging Face Transformers

Ollama

Mistral LLM

pyttsx3 (Text-to-Speech)

📦 Installation Guide
1️⃣ Install Ollama

Download and install:

👉 https://ollama.com/download

Verify installation:

ollama --version
2️⃣ Pull the Mistral Model
ollama pull mistral

Test the model:

ollama run mistral

Exit with:

Ctrl + D
3️⃣ Install Python Dependencies

Inside the project folder:

pip install -r requirements.txt

If needed, install manually:

pip install torch torchvision torchaudio
pip install transformers
pip install opencv-python
pip install pillow
pip install numpy
pip install pyttsx3
pip install accelerate
▶️ Running the Project

Navigate to the project directory:

python realtime.py

The webcam will activate. When a significant scene change is detected, the system:

Detects visible objects

Summarizes the scene

Sends context to the LLM

Generates reasoning

Speaks the output aloud

🧠 How Vigilant-AI Works

Object Detection Layer
Detects and labels objects in each frame using DETR.

Scene Intelligence Layer
Compares consecutive frames to determine meaningful environmental changes.

Language Reasoning Layer
Sends structured scene data to the local LLM for contextual interpretation.

Voice Response Layer
Converts LLM output into natural speech in real time.

💻 Hardware Support
Platform	Acceleration
Windows	CPU
macOS (Apple Silicon)	MPS
NVIDIA GPU	CUDA (if installed)
🔒 Privacy & Security

No cloud APIs used

No data leaves your device

Fully local model inference

Works offline after initial setup

Ideal for private environments and sensitive deployments.
