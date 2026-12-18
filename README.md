# FairCool · an AC that sees who feels cold

> A camera reads what people in a room are wearing, a comfort model estimates who wants it warmer or cooler, and the AC picks the fairest setpoint between 24 and 27 °C. Everything runs in the browser.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11n-pose%20%2B%20cls-111F68?style=flat)
![LightGBM](https://img.shields.io/badge/LightGBM-comfort%20model-9ACD32?style=flat)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?style=flat&logo=onnx&logoColor=white)

**Live demo:** https://debosli.github.io/faircool/

## Why

Shared rooms always have someone in a jacket and someone in a t-shirt. A single thermostat setting leaves one of them uncomfortable, and the classic PMV formula used in building standards is only weakly predictive for real people, especially in tropical climates. FairCool estimates each person's comfort and chooses the temperature that leaves the fewest people unhappy.

## How it works

```
camera frame
   │
   ├─ YOLO11n-pose ──────────── finds every person (17 keypoints)
   │
   ├─ YOLO11n-cls (retrained) ── short sleeves / long sleeves / jacket  →  clothing insulation (clo)
   │
   └─ M1 comfort model (LightGBM, 6 features: air temp, humidity, air speed, clo, activity, outdoor temp)
          │
          └─ P(cooler) · P(no change) · P(warmer) per person
                 │
                 └─ fairness rule picks the setpoint (24 to 27 °C) with the lowest total discomfort
```

All three models are exported to ONNX or JSON and run client side with ONNX Runtime Web. No server, no images leave the device.

## Results

**Comfort model (M1)**, trained on the ASHRAE Global Thermal Comfort Database II (26,666 votes from 185 buildings):

| Model | Macro F1 (5 fold CV) | Holdout macro F1 | Tropical holdout macro F1 |
|---|---|---|---|
| Majority class baseline | 0.231 | 0.227 | |
| PMV formula (ISO 7730 / ASHRAE 55) | 0.339 | 0.336 | 0.399 |
| **FairCool M1 (LightGBM)** | **0.443** | **0.457** | **0.531** |

**Clothing classifier**, final layer retrained on top of YOLO11n-cls:

| | Accuracy | Macro F1 |
|---|---|---|
| Before retraining | 69.6% | 0.495 |
| **After retraining** | **79.5%** | **0.683** |
| Webcam-like test images | 77.8% (was 47.1%) | |

## Run it locally

The page needs to be served over HTTP so the browser can load the models.

```bash
git clone https://github.com/debosli/faircool.git
cd faircool
python -m http.server 8000
```

Then open http://localhost:8000, pick a sample photo or allow the camera.

## Project structure

```
├── index.html        # the full demo app (UI + inference pipeline)
├── models/           # comfort model, ONNX vision models, metrics
├── samples/          # example photos for the demo
└── vendor/           # ONNX Runtime Web (WASM build)
```

## Context

Built as the final project for the Machine Learning course at Universitas Bunda Mulia. The idea comes from real work in my family's air conditioning service business, where comfort complaints in shared offices are a daily topic.

## Credits

ASHRAE Global Thermal Comfort Database II · Ultralytics YOLO11 · ONNX Runtime Web. Sample photos: COCO and Ultralytics.

## License

Code is released under the MIT License. Datasets and pretrained weights keep their original licenses.
