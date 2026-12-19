# Xplore

Xplore is a chest radiograph learning tool developed as a Diagnostic Radiography honours project at the Singapore Institute of Technology. Students can inspect anatomical landmarks, adjust segmentation overlays and compare their own image critique with a structured PACEMAN report for a demonstration case.

> [!IMPORTANT]
> **Generate your own three PyTorch checkpoint files (`.pth`) before starting the backend.** The repository does not include the trained checkpoints. Installing the dependencies alone will not create them. Follow [Step 2](#2-generate-the-three-pth-files) first. The API checks for all three files at startup, even when you use a bundled demonstration image.

## What happens when you upload an image?

1. The React viewer sends the image to the local FastAPI service. The service converts it to greyscale and runs the segmentation models.
2. The viewer displays the original image. You can zoom, pan, reset the view, toggle overlays and adjust opacity.
3. After segmentation succeeds, the viewer looks for a **pre-generated** PACEMAN text file with the same filename stem. You can switch between **Raw Report** and **Technical Evaluation**.

Xplore generates the segmentation overlays during the session. The 20 bundled PACEMAN reports were prepared in advance using ChatGPT. The application does not call a live language model, generate an automatic PACEMAN score or produce a new report for an arbitrary upload.

**Educational use only.** A visible overlay does not establish anatomical accuracy. The reports are learning examples. Do not use Xplore for diagnosis, patient management or clinical image acceptance decisions.

## Local setup

Use Python 3.11, a compatible PyTorch and torchvision installation, Node.js 22 and npm as a starting environment. The Python requirements are unpinned. Training can take considerable time on a CPU. The custom models use CUDA when available and otherwise use the CPU.

### 1. Install the backend dependencies

Run these commands in a terminal. The examples use a virtual environment in the repository root.

```bash
git clone https://github.com/Keithyuri/Xplore.git
cd Xplore
python -m venv .venv
```

Activate the environment using the command for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

From the repository root, run the following.

```bash
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

### 2. Generate the three PTH files

Run the [training script](backend/tests/test_multiple_landmarks_with_different_loss_Current.py) **from the `backend/tests` directory**. It resolves the dataset and output folders relative to the working directory. Despite its filename, this script trains three models and writes checkpoints.

```bash
cd backend/tests
python test_multiple_landmarks_with_different_loss_Current.py
```

The repository includes 100 PNG images in `dataset/images/png/` and their corresponding masks in `dataset/masks/fixed_png/`. For example, `chest_xray_1.png` pairs with `chest_xray_1_mask.png`. Preserve the mask pixel values when preparing any replacement data.

| Training target | Mask value | Required output in `separate_binary_training_results/` |
| --- | ---: | --- |
| Spinous processes | 255 | `best_spinous_model.pth` |
| Costophrenic angles | 192 | `best_costo_model.pth` |
| Blunted costophrenic angles | 64 | `best_blunted_model.pth` |

Each model is a single-channel U-Net with a ResNet-18 encoder. The script uses 512 × 512 inputs, a seeded 80/20 image split, up to 100 epochs per model and early stopping after 30 epochs without improvement. It saves the best model state for each target. Internet access may be needed for the initial ImageNet encoder weights.

**Wait for training to finish and confirm all three files exist.** A training log alone is insufficient. Back up existing checkpoints before retraining because the filenames are reused. Newly trained weights may yield different results from the original project.

### 3. Start the segmentation API

In the same terminal, move from `backend/tests` to `backend`.

```bash
cd ..
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

[The backend](backend/main.py) looks for each checkpoint in `backend/tests/separate_binary_training_results/` first, then in `backend/separate_binary_training_results/`. It also loads TorchXRayVision’s ChestX-Det PSPNet. The pretrained PSPNet weights download automatically on first use if uncached. This download is separate from the three custom checkpoints.

Open [the API status page](http://127.0.0.1:8000/) and check for `Radiography Segmentation API is running`. Leave the terminal running. Interactive API documentation is available at [Swagger UI](http://127.0.0.1:8000/docs).

### 4. Start the viewer

Open a **second terminal** in the repository root.

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) or the local URL printed by Vite. The [frontend API client](frontend/src/services/api.ts) calls `http://127.0.0.1:8000/segment` directly. Run the browser and API on the same machine for this setup.

## Try a demonstration case

1. Select **Upload** and choose [chest_test_original_1.png](frontend/public/images/chest_test_original_1.png) from `frontend/public/images/`.
2. Wait for processing to finish. Enable **Rotation** to view the clavicles and spinous processes together. Adjust the opacity to compare the overlay with the original image.
3. Switch between **Raw Report** and **Technical Evaluation**. The matching text is [chest_test_original_1.txt](frontend/public/reports/chest_test_original_1.txt).

The 20 demonstration images are separate from the 20 validation images used during training. The demonstration cases illustrate how the software works. They do not supply independent segmentation accuracy measurements. The training split is image-based, so it does not guarantee patient-level separation.

### How report matching works

The viewer replaces the uploaded filename extension with `.txt` and requests the result from `frontend/public/reports/`. It does not verify image content. **An unrelated image with a demonstration filename can display the wrong report.** Keep each sample paired with its original name. New filenames have no case-specific report unless you supply one.

To add a prepared report, save a matching text file using this structure. Keep the delimiter lines exactly as shown.

```text
=== RAW ===
Full written critique for this image.

=== TECHNICAL ===
# POSITION
## Rotation
Observation and supporting evidence.
## Inspiration
Visible posterior rib count and assessment.

# AREA COVERAGE
## Lung apices
Observation and any suggested correction.
```

## Segmentation and API reference

| Component | Function |
| --- | --- |
| TorchXRayVision ChestX-Det PSPNet | Produces anatomical masks for the lungs, clavicles and scapulae. |
| Three custom U-Nets | Predict spinous processes, costophrenic angles and blunted costophrenic angles. |
| Viewer controls | Rotation, Clavicles, Spinous Process, Costophrenic Angle, Scapula, Overlapping Lung Fields and Centering. |

The current API uses probability thresholds greater than 0.30 for spinous processes and 0.50 for costophrenic angles. Blunted pixels must exceed 0.50 in both the blunted and costophrenic predictions. Those pixels are removed from the ordinary costophrenic mask. The API returns a separate blunted overlay, but the current viewer has no dedicated toggle for it.

| Request | Expected result |
| --- | --- |
| `GET /` | JSON status message once model loading succeeds. |
| `POST /segment` | Multipart field `file`. Returns JSON with Base64-encoded PNG masks, transparent overlays and a composite grid under `all_output_grid`. |

To test the API directly from the repository root with the backend running, use the following command.

```bash
curl -f -F "file=@frontend/public/images/chest_test_original_1.png" http://127.0.0.1:8000/segment -o segmentation.json
```

On Windows PowerShell, use `curl.exe`. The JSON file contains image data and should be handled like the source image.

## Image handling and troubleshooting

**Use only authorised, de-identified images with non-identifying filenames.** The API writes a greyscale copy of each upload, masks, overlays and a grid under `backend/segmentation_debug_outputs/`. Folder names include the sanitised filename stem and a timestamp. Keep these files out of version control and remove them when no longer needed. The local API has permissive CORS settings and no application login. Keep it on localhost.

| Symptom | What to check |
| --- | --- |
| Startup stops with `FileNotFoundError` | Complete Step 2. Check all three exact filenames and the directories searched by the API. |
| Training finds no PNGs or masks | Start the script in `backend/tests`. Check that each image has a corresponding `_mask.png` file. |
| First launch stalls while loading PSPNet | Check network access to the TorchXRayVision release assets and write access to the local model cache. |
| Upload fails or the viewer shows an error | Confirm the status page responds on port 8000. Try a supplied PNG and inspect the API terminal. |
| An image cannot be decoded | Use PNG or JPEG. The chooser lists DICOM, but the API uses OpenCV greyscale decoding and has no dedicated DICOM reader in the upload path. |
| Report missing or unexpected | Check the filename stem, capitalisation and report delimiters. Verify the image actually belongs to that report. |

## Project files and credits

- [Backend entry point](backend/main.py) — FastAPI routes, model loading and output generation.
- [Viewer](frontend/src/components/xray/XRayViewer.tsx) and [case controls](frontend/src/hooks/useCase.ts) — zoom, pan, visibility and opacity.
- [Sample images](frontend/public/images/) and [prepared reports](frontend/public/reports/) — 20 paired teaching cases.
- [NIH ChestX-ray14](https://www.kaggle.com/datasets/nih-chest-xrays/data) — source radiographs.
- [TorchXRayVision](https://github.com/mlmed/torchxrayvision) and [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) — segmentation components. Review upstream terms before redistributing data or weights.
