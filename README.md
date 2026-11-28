# Road Damage Detection System

A YOLOv8-based computer vision app that detects potholes and drains from road images, estimates damage severity, and generates a maintenance report with a live map.

![Python](https://img.shields.io/badge/Python-000000?style=flat-square&logo=python&logoColor=3776AB)
![YOLOv8](https://img.shields.io/badge/YOLOv8-000000?style=flat-square&logo=ultralytics&logoColor=00FFCC)
![Streamlit](https://img.shields.io/badge/Streamlit-000000?style=flat-square&logo=streamlit&logoColor=FF4B4B)
![Folium](https://img.shields.io/badge/Folium-000000?style=flat-square&logo=leaflet&logoColor=199900)
[![Live Demo](https://img.shields.io/badge/Live_Demo-000000?style=flat-square&logo=streamlit&logoColor=FF4B4B)](https://road-damage-detection-ljrk3ska9i3uuh8aetpcck.streamlit.app/)

**Live app:** https://road-damage-detection-ljrk3ska9i3uuh8aetpcck.streamlit.app/

## Features

- Detects potholes and drains in uploaded road images using a custom-trained YOLOv8 model (mAP50: 0.861)
- Estimates severity (Minor, Moderate, Severe) based on how much of the frame the damage covers
- Generates a sortable maintenance report with confidence scores and severity, downloadable as a CSV
- Plots detections on an interactive map with severity-coded markers
- Supports batch upload of multiple images at once

## How it works

1. Upload one or more road images (JPG, PNG, WEBP, and other common formats)
2. The YOLOv8 model runs detection on each image and identifies potholes and drains
3. Detected potholes are scored for severity based on how much of the frame they cover
4. Results are shown as annotated images, a sortable maintenance report, and a map view

## Tech stack

Python · Streamlit · Ultralytics YOLOv8 · Folium / streamlit-folium · Pandas · NumPy

## Local setup

```bash
git clone https://github.com/huzaifashamsi05/Road-Damage-Detection.git
cd Road-Damage-Detection
pip install -r requirements.txt
streamlit run app.py
```

`packages.txt` lists the system packages (`libgl1`, `libglib2.0-0t64`) that OpenCV/Ultralytics need at the OS level — Streamlit Community Cloud installs these automatically from this file, but a local Linux setup may need `apt install libgl1 libglib2.0-0`.

## Note on GPS data

The map view in this demo uses simulated GPS coordinates. A production deployment would read GPS from the camera device at the time of capture.

## Limitations

- Trained on a limited dataset, so accuracy may vary on road types or lighting conditions not well represented in training
- Severity is estimated from bounding box area, a simple heuristic rather than a calibrated depth or width measurement

---
More of my work: [github.com/huzaifashamsi05](https://github.com/huzaifashamsi05) · [Portfolio](https://portfolio-showcase-api-server-gilt.vercel.app)
