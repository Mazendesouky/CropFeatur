# CropFeature

A small FastAPI-based tool to remove image backgrounds and produce a centered face crop using a MediaPipe segmentation model.

## What this project does

- Accepts image uploads and removes the background (producing a white background) using a MediaPipe segmentation TFLite model.
- Produces a centered, resized face crop suitable for ID-photo-like outputs.
- Exposes simple HTTP endpoints using FastAPI.

## Repo structure

- `main.py` — app entrypoint that runs uvicorn and serves `app.app:app`.
- `app/`
  - `app.py` — FastAPI application and endpoint definitions.
- `background_remove_and_crop/`
  - `helpers/segmentation.py` — wrapper around MediaPipe segmentation model.
  - `processors/background_remove.py` — background removal utilities.
  - `processors/resize_and_crop.py` — face-centric crop and resize utilities.
- `Model/model_weights/selfie_multiclass_256x256.tflite` — MediaPipe segmentation model used by the helper.
- `uploads/` — runtime folder where uploaded files are saved.

## Requirements

The project depends on the Python packages in `requirements.txt`:

- numpy
- mediapipe
- opencv-python
- uvicorn
- fastapi
- pillow

Make sure you have Python 3.8+ and pip installed.

## Install

From the project root, create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # PowerShell
pip install -r requirements.txt
```

If you use cmd.exe or bash adapt the activate command appropriately.

## Run the app

You can start the server in two ways:

- Start via the provided entrypoint (recommended for dev because it enables reload=true):

```powershell
python main.py
```

- Or run uvicorn directly:

```powershell
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at http://0.0.0.0:8000/ (or http://127.0.0.1:8000/ locally).

## API Endpoints

1) GET /
- Health/hello endpoint. Returns a small JSON object.

2) POST /remove-background
- Accepts a multipart/form-data file field named `file`.
- Saves the uploaded file to `./uploads` and performs background removal.
- Returns a JSON response with keys `status`, `input_file`, and `output_file` which point to local file paths under `./uploads`.

3) POST /resize
- Accepts a multipart/form-data file field named `file`.
- Saves the uploaded file and runs the face-centering crop logic (returns a cropped image saved under `./uploads`).
- Returns a JSON response similar to `/remove-background` with `input_file` and `output_file` paths.

### Example using curl (PowerShell)

```powershell
curl -F "file=@C:\path\to\photo.jpg" http://127.0.0.1:8000/remove-background -o response.json
```

### Example using Python (requests)

```python
import requests

url = "http://127.0.0.1:8000/remove-background"
with open("/path/to/photo.jpg", "rb") as f:
    files = {"file": ("photo.jpg", f, "image/jpeg")}
    r = requests.post(url, files=files)
    print(r.json())
```

## Model

This project expects the MediaPipe TFLite model at:

```
Model/model_weights/selfie_multiclass_256x256.tflite
```

If you move it, update the path in `background_remove_and_crop/helpers/segmentation.py` accordingly.

## Notes & Known Issues

- The endpoints currently save the uploaded file to `./uploads/{filename}` but then call the processors using a hardcoded sample filename (e.g. `uploads\pin_607493437264593115.jpg`). This means uploads are saved but not actually processed unless you replace that hardcoded filename. You should update `app/app.py` to pass `input_path` into `BackgroundRemove` / `CropFace` instead of the fixed filename. Example fix:

```py
# replace this:
image = BackgroundRemove("uploads\pin_607493437264593115.jpg")
# with this:
image = BackgroundRemove(input_path)
```

- The server returns local filesystem paths in responses. If deploying remotely, you may want to expose processed images via static routes or return binary image bytes instead.

- Mediapipe may require additional system dependencies depending on your platform. If you encounter issues installing `mediapipe`, check the official MediaPipe installation docs.

## Suggestions / Next steps

- Fix the hardcoded filename bug in `app/app.py` so uploaded files are actually processed.
- Add a static file route (via FastAPI) to serve processed images, or return image bytes directly in the response.
- Add unit tests for the processors (happy-path + fallback cases).
- Add command-line examples or a tiny web UI for testing uploads.

## License & Author

Add your license and author info here. If you want, tell me how you'd like the author/license lines to read and I will update the README.

---

If you'd like, I can (1) commit this README to the repo (already drafted here), (2) fix the hardcoded filename bug in `app/app.py`, and (3) add a simple static route to serve processed images. Which of these should I do next?