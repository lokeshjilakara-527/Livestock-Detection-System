#  Livestock AI Monitoring System

An AI-powered livestock monitoring platform that combines deep learning, computer vision, and a web dashboard to detect animals, identify registered livestock, and monitor wildlife intrusion.

The system uses a trained YOLO11 model for animal detection, ResNet50-based image embeddings for individual animal identification, FastAPI for backend services, and React.js for the frontend dashboard.

---

##  Table of Contents

1. Project Overview
2. Features
3. Technology Stack
4. System Architecture
5. Project Structure
6. Prerequisites
7. Installation
8. Backend Setup and Execution
9. Frontend Setup and Execution
10. Live Camera Monitoring
11. Model Training
12. Model Evaluation
13. API Documentation
14. Database Configuration
15. Troubleshooting
16. Limitations and Future Enhancements
---

## 1. Project Overview

Livestock AI Monitoring System is designed to automate livestock monitoring using artificial intelligence.

The application combines animal detection, individual animal identification, wildlife intrusion detection, and a web-based monitoring dashboard.

The system processes frames from a live camera, detects animals, identifies registered livestock when a matching identity is available, and generates alerts for wildlife intrusion.

## 2. Features

### Animal Detection
- Detects multiple domestic livestock and wildlife categories.
- Uses a custom-trained YOLO11 object detection model.
- Displays detected animal classes and confidence scores.

### Individual Animal Identification
- Identifies registered animals using image embeddings.
- Uses ResNet50 feature extraction.
- Compares extracted features with registered animal references.
- Supports individual animal records and identity matching.

### Wildlife Intrusion Detection
- Detects wildlife entering the monitored area.
- Identifies wildlife classes using the trained detection model.
- Generates intrusion alerts.
- Maintains alert information for monitoring.

### Live Camera Monitoring
- Captures frames from the browser camera.
- Sends frames to backend detection services.
- Displays detection results through the web dashboard.

### Animal Management
- Register new animals.
- Store animal information and reference images.
- View registered animal records.
- Track individual animal identification results.

### Monitoring Dashboard
- Displays livestock information.
- Shows live detection results.
- Displays wildlife alerts and monitoring history.
- Provides a centralized interface for livestock management.

### Temperature Monitoring
- Includes a temperature-monitoring software module.
- Actual body-temperature measurement requires compatible thermal imaging hardware.
- An RGB heatmap is only a visual representation and does not measure actual body temperature.

---

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | React.js, JavaScript |
| Frontend Build Tool | Vite |
| Backend Framework | FastAPI |
| Object Detection | YOLO11 |
| Deep Learning | PyTorch |
| Individual Identification | ResNet50 |
| Computer Vision | OpenCV |
| Database | SQLite, MongoDB |
| API Server | Uvicorn |
| Data Processing | NumPy |

---

## 4. System Architecture

```text
             LIVE CAMERA
                  |
                  v
          REACT FRONTEND
                  |
             Camera Frames
                  |
                  v
          FASTAPI BACKEND
                  |
          +-------+-------+
          |               |
          v               v
    YOLO11 DETECTION   IMAGE PROCESSING
          |               |
          v               v
    ANIMAL CLASS      RESNET50 FEATURES
          |               |
          |               v
          |         IDENTITY MATCHING
          |               |
          +-------+-------+
                  |
                  v
          INTRUSION MONITORING
                  |
          +-------+-------+
          |               |
          v               v
     ANIMAL RECORDS    ALERTS
          |               |
          +-------+-------+
                  |
                  v
            WEB DASHBOARD
```

---

## 5. Project Structure

```text
Livestock-Detection-System/
│
├── config/
│   ├── classes.yaml
│   ├── detection.yaml
│   ├── reid.yaml
│   └── render.yaml
│
├── frontend/
│   └── frontend/
│       ├── public/
│       ├── src/
│       │   ├── components/
│       │   ├── pages/
│       │   ├── lib/
│       │   ├── services/
│       │   ├── App.jsx
│       │   └── App.css
│       ├── index.html
│       ├── package.json
│       └── vite.config.js
│
├── preprocessing/
│   ├── build_yolo_dataset.py
│   ├── check_split_leakage.py
│   ├── class_montage.py
│   ├── class_preview.py
│   ├── inspect_dataset.py
│   └── split_dataset.py
│
├── runs/
│   └── yolo11/
│       └── livestock_wildlife_retry/
│           └── weights/
│               └── best.pt
│
├── scripts/
│   ├── diagnostics/
│   ├── experiments/
│   ├── tests/
│   ├── live_wildlife_detection.py
│   └── predict_wildlife.py
│
├── src/
│   ├── api/
│   │   ├── main.py
│   │   ├── animal_routes.py
│   │   ├── history_routes.py
│   │   ├── live_routes.py
│   │   └── temperature_routes.py
│   │
│   ├── database/
│   │   ├── db.py
│   │   ├── models.py
│   │   └── mongodb.py
│   │
│   ├── detection/
│   ├── identification/
│   ├── intrusion/
│   ├── temperature/
│   ├── tracking/
│   └── utils/
│
├── tests/
├── tools/
├── training/
│
├── live_detection.py
├── train_yolo11.py
├── evaluate_yolo11.py
├── requirements.txt
├── requirements-render.txt
├── pytest.ini
├── yolo11s.pt
└── README.md
```

---

## 6. Prerequisites

Install the following software before running the project.

| Software | Purpose |
|---|---|
| Python 3.11+ | Backend and AI modules |
| Node.js and npm | Frontend |
| Git | Repository management |
| MongoDB | Database, if using Atlas |
| Google Chrome | Web application and camera access |
| VS Code | Recommended development environment |

A CUDA-compatible NVIDIA GPU is recommended for faster model inference and training. CPU execution may be slower.

---

## 7. Installation and Setup

### Step 1: Clone the Repository

Open PowerShell or the VS Code terminal.

```powershell
git clone https://github.com/lokeshjilakara-527/Livestock-Detection-System.git
```

Navigate to the project directory:

```powershell
cd Livestock-Detection-System
```

### Step 2: Create a Python Virtual Environment

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use:

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
```

Alternatively, activate the environment using Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Step 3: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 4: Install Backend Dependencies

```powershell
pip install -r requirements.txt
```

This installs the Python libraries required by the backend, detection, identification, and computer vision modules.

### Step 5: Verify the Installation

```powershell
python -c "import torch, cv2, fastapi, ultralytics; print('Dependencies installed successfully')"
```

---

## 8. Backend Setup and Execution

The backend is developed using FastAPI.

It handles API requests, animal detection, identification, database operations, and monitoring services.

### Step 1: Open the Project Root

Make sure the terminal is inside:

```text
Livestock-Detection-System/
```

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 2: Configure Environment Variables

If the database configuration requires MongoDB Atlas, configure the connection string using the environment variable expected by `src/database/mongodb.py`.

Do not upload your real database credentials to GitHub.

Keep secrets in a local `.env` file or environment variables, and follow the variable names used by the source code.

### Step 3: Start the FastAPI Server

Run:

```powershell
python -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

If successful, the backend will be available at:

**Backend URL:**

http://127.0.0.1:8000

**Swagger API Documentation:**

http://127.0.0.1:8000/docs

**Alternative API Documentation:**

http://127.0.0.1:8000/redoc

Keep this terminal running while using the application.

---

## 9. Frontend Setup and Execution

The frontend is developed using React.js and Vite.

### Step 1: Open a Second Terminal

Do not close the backend terminal.

Open another PowerShell terminal in VS Code.

### Step 2: Navigate to the Frontend Directory

```powershell
cd frontend/frontend
```

### Step 3: Install Frontend Dependencies

```powershell
npm install
```

### Step 4: Start the React Development Server

```powershell
npm run dev
```

Vite will display the frontend URL in the terminal.

Usually:

http://localhost:5173

Open this address in Google Chrome.

Keep both backend and frontend terminals running.

---

## 10. Running the Complete Application

Follow these steps every time you want to run the project.

### Terminal 1 – Backend

From the project root:

```powershell
.venv\Scripts\Activate.ps1

python -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 – Frontend

From the project root:

```powershell
cd frontend/frontend

npm run dev
```

If dependencies have not been installed yet, run `npm install` before `npm run dev`.

### Open the Application

Visit:

http://localhost:5173

Allow browser camera access when prompted if you want to use live camera monitoring.

**Important:** The frontend and backend must both be running for features that depend on the API.

---

## 11. Model Training

The project uses a custom-trained YOLO11 model for livestock and wildlife detection.

### Dataset Preparation

The dataset is not included in this repository. Obtain the dataset separately and arrange its images, labels, and YAML configuration.

Dataset preparation scripts are available in:

```text
preprocessing/
```

### Start Training

From the project root:

```powershell
python train_yolo11.py
```

The training script uses its configured dataset and training settings.

### Model Weights

The trained model is stored at:

```text
runs/yolo11/livestock_wildlife_retry/weights/best.pt
```

The YOLO11 base model is:

```text
yolo11s.pt
```

Make sure the required model files are present before starting detection.

---

## 12. Model Evaluation

To evaluate the trained model, run:

```powershell
python evaluate_yolo11.py
```

The evaluation script uses the configured model and dataset paths.

The YOLO command-line equivalent, when the dataset YAML is available, is:

```powershell
yolo detect val model="runs/yolo11/livestock_wildlife_retry/weights/best.pt" data="data/combined_wildlife_v8/data.yaml" imgsz=640 device=0
```

### Evaluation Results

The model was evaluated on 2,026 validation images containing 2,326 labelled instances.

| Evaluation Metric | Result |
|---|---:|
| Precision | 80.9% |
| Recall | 71.4% |
| mAP@50 | 78.9% |
| mAP@50-95 | 65.7% |

These values are object-detection evaluation metrics, not classification accuracy.

---

## 13. API Documentation

FastAPI automatically provides interactive API documentation.

After starting the backend, visit:

http://127.0.0.1:8000/docs

The API modules are organized under:

```text
src/api/
```

| Module | Responsibility |
|---|---|
| main.py | FastAPI application entry point |
| animal_routes.py | Animal-related API operations |
| history_routes.py | Monitoring history |
| live_routes.py | Live monitoring operations |
| temperature_routes.py | Temperature-related operations |

Use the Swagger interface to inspect available routes, request methods, parameters, and responses.

---

## 14. Database Configuration

The project includes database modules for SQLite and MongoDB.

Relevant files:

```text
src/database/db.py
src/database/models.py
src/database/mongodb.py
```

For MongoDB Atlas:

1. Create a MongoDB Atlas account.
2. Create a database cluster.
3. Configure database access.
4. Configure network access.
5. Obtain the MongoDB connection URI.
6. Add the connection URI using the environment variable expected by the project code.
7. Start the backend and verify the database connection.

Never publish database passwords, API keys, or private connection strings.

---

## 15. Troubleshooting

### Problem 1: Python Module Not Found

Install the dependencies again:

```powershell
pip install -r requirements.txt
```

Make sure the virtual environment is activated.

### Problem 2: Backend Port Already in Use

Run the backend on another port:

```powershell
python -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8001
```

Update the frontend API configuration if the backend port changes.

### Problem 3: Frontend Cannot Connect to Backend

Check that:

- The FastAPI server is running.
- The backend URL in the frontend configuration is correct.
- The frontend API requests use the correct port.
- CORS configuration permits the frontend origin.

### Problem 4: Camera Not Working

- Use Google Chrome.
- Allow camera permission.
- Check that another application is not using the camera.
- Verify that the browser can access the camera.

### Problem 5: Model File Not Found

Check that the required `.pt` files exist in their configured paths.

### Problem 6: MongoDB Connection Error

- Verify the connection URI.
- Check the Atlas database username and password.
- Check Atlas network access settings.
- Confirm that the required environment variable is configured.

---

## 16. Limitations and Future Enhancements

- Thermal camera integration is required for actual animal body-temperature measurement.
- Identification performance depends on image quality and registered reference images.
- Detection performance can improve with larger and more diverse datasets.
- Future work can include mobile notifications, GPS tracking, and additional livestock categories.
---

## License

Add the appropriate license information if the project is distributed as open source.
