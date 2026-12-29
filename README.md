# Lane Detection System

A U-Net lane detection model with fewer than 2 million parameters, trained on the TuSimple dataset. It uses CLAHE contrast enhancement and comes with a desktop app that detects lanes in images, videos and live camera feeds.

Final year project by Omar Mohamed, Universiti Tunku Abdul Rahman (UTAR).

## Workflow

![Workflow diagram](docs/workflow.png)

1. **Pre-processing:** CLAHE improves contrast, a region of interest mask removes most of the sky, and the frame is resized to 256 x 256.
2. **Segmentation:** the U-Net gives each pixel a lane probability, and a 0.5 threshold turns this into a binary mask.
3. **Post-processing:** gaps are closed, small regions are removed, and a curve is fitted to each lane.
4. **Output:** the lanes are drawn on the original frame.

## Results

Tested on 2,782 TuSimple images using a Tesla T4 GPU.

| Model | Parameters | IoU | Dice | Precision | FPS |
|:-|:-|:-|:-|:-|:-|
| Standard U-Net with CLAHE (used in the app) | 1,946,993 | 0.535 | 0.691 | 0.651 | 13.7 |
| Depthwise separable U-Net with CLAHE | 389,500 | 0.513 | 0.672 | 0.640 | 11.4 |
| Depthwise separable U-Net without CLAHE | 389,500 | 0.513 | 0.672 | 0.636 | 10.6 |

* CLAHE made almost no difference on the well lit TuSimple images.
* The smaller model was not faster, so fewer parameters did not mean quicker inference on this GPU.

![Sample prediction](docs/sample_prediction.png)

Left to right: pre-processed input, true lanes, predicted lanes.

## Run the app

```
git clone https://github.com/omar-mohd/lane-detection-system.git
cd lane-detection-system/Presentation
pip install tensorflow opencv-python pillow numpy
python laneV4.py
```

Choose **Live Camera**, **Upload Image** or **Upload Video**. You can try it with `testingcombined_compressed.mp4`.

## Repository contents

| Path | Contents |
|:-|:-|
| `Presentation` | Desktop app, trained models and demo videos |
| `standard_conv_clahe` | Results for the standard U-Net with CLAHE |
| `training results without CLAHE` | Results for the model trained without CLAHE |
| `VALIDATE_FYP` | Lane labels for 14 glare, night and rain photos |
| `*.ipynb` | Google Colab training notebooks, one per model |

To retrain, download the TuSimple dataset and update the paths in the `config.py` cell of a notebook.
