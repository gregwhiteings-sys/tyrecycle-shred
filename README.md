# TyreShred Lab — Master V2 trial update

The supplied Master V2 segmentation model is selected automatically at confidence 0.20, with 1024-pixel inference. Open a photo or capture a frame: numbered outlines and the count appear automatically. Measurement still requires valid ruler or known-sheet calibration.

**Review every outline before issuing a report.** This is a trial replacement, not a demonstrated accuracy improvement. Supplied held-out results: E sheet 147 predicted /154 reference; G main view 34/33; G top view 0/5. A metal-only image produced 24 false detections. Aggregate mask precision 78.6%, recall 84.4% across five test views; only two independent positive layouts. Counts alone can hide misses and false positives. Physical measurement accuracy is not validated.

Click **Use previous pilot** to switch back to the earlier model at confidence 0.40. Click **Change trained model** and select models/best.pt to return to Master V2. A model selection uses the confidence from its adjacent model_info.json. The confidence control remains adjustable. Existing ruler/known-sheet workflows, manual corrections and review-before-export remain available.

The original Colab metrics and dataset summary are in model_review. The summary's trained_model_provided:false describes the dataset release before training, not this app's supplied trained model. The app loads PT by default. The uploaded results ZIP also contains verified ONNX weights with static batch 1, 1024 square input. Repository model parts are assembled and SHA256-verified automatically before packaging; Windows users receive the normal best.pt file.

## Automatic metric-ruler reading

Photo/camera captures now start a background ruler check alongside piece counting. The reader requires at least four consistent numeric markings, explicit nearby cm/mm units, and visible ruler edges/ticks. It rejects conflicting scales and does not guess units. Successful readings apply an approximate global mm/pixel scale to the detected pieces. The status explains the result; unclear readings retain count-only mode and the existing two-tap ruler fallback.

A single ruler does not correct sheet perspective or raised/curled pieces. For tilted photos use the known-sheet four-corner option. Verify physical measurements during pilot use. OCR works offline using bundled models; photos are not uploaded.

## Count first — no calibration required

Open a photo or capture a camera frame. Segmentation runs automatically over the photo and shows bright numbered masks, boxes and a large piece count. No ruler taps or area selection are needed to count. Optional area controls restrict the count to the sheet when the background is visible. The default count includes edge pieces; switch on boundary exclusion to count only complete pieces.

To measure sizes, expand **Add measurements in mm**. Enter the distance between two ruler ticks, then tap those marks. The existing detections are measured without clearing the count. Alternatively enter the known sheet dimensions and tap four corners to correct perspective and rerun detection.

Detection errors and zero detections are displayed explicitly. Review the numbered outlines before reporting. This update changes the workflow and display; the active model is now the Master V2 trial.

## Automatic trained-model workflow

The bundled models/best.pt is Greg's trained Colab pilot. It is selected automatically at confidence 0.20. No model download or manual selection is required.

1. Open a photo or capture a camera frame.
2. Choose the product. Enter the distance between two ruler ticks and tap them. The app then asks for two sample-area corners; keep the ruler outside. Alternatively enter the actual sheet dimensions and tap its four corners.
3. Analysis starts automatically after the area is ready. The sheet option corrects perspective and analyses the whole sheet.
4. Check the outlines and measurements, correct errors, and save the report.

Calibration resets for every new photo. A ruler gives approximate global scale on tilted photos. Known-sheet calibration is preferable. Automatic analysis can be unticked. This pilot is for spread-out pieces, not piles; millimetre accuracy still needs independent measurement checks.

# TyreShred Lab — Windows pilot

This is a separate tyre-piece sample app, not a replacement for the conveyor TyreTrack program. It accepts uploaded photos and a live USB/webcam preview with a capture button.

## What is ready

- Count visible pieces in a selected area; numbered, zoomable outlines.
- Select 35, 50 or 150 mm product. The **50 mm range is 45–55 mm**, confirmed by Greg. The 30–40 and 145–155 mm defaults for the other products are provisional and editable.
- Calibrate with two readable ruler tick marks, or correct perspective using four corners of a sheet whose actual width/height are known. The known 1 m × 1 m setting is available; do not assume an unknown rectangular sheet is 1 m square.
- Colour length measurements green/in range, amber/below, red/above; show count, smallest/largest/average and size-check totals. Uncalibrated pieces are grey and have no invented mm values.
- Exclude boundary-cut pieces by default. Delete a false outline, or draw a missing/corrected one.
- Save annotated JPEG, selected-area PNG, CSV, JSON and a self-contained customer report HTML (open and Print → Save as PDF).

## Start on Windows

Install 64-bit Python 3.11 or 3.12 from python.org, then double-click `Start_Windows.bat`. It creates a local environment, installs dependencies and launches the app. Internet is needed for this first setup.

After training, run `Enable_Trained_AI.bat` once, open the app and click **Load trained model**, choosing `best.pt` or `best.onnx` from the Colab results ZIP. The AI libraries are substantially larger than the basic preview installation.

If a portable EXE is supplied, extract the entire folder and run `TyreShredLab.exe`; keep all accompanying files together. `Build_Windows_EXE.bat` can also build it on a Windows PC.

## Operator steps

1. **Open photo**, or **Live camera → Capture frame**. Each new image/capture clears the old calibration.
2. Choose the product and check the lower/upper limits.
3. **Ruler:** enter the actual mm between two visible tick marks, click *Tap ruler twice*, then tap those marks. Use the longest clear reference span available. This is approximate when perspective varies across the image.
4. **Known sheet instead:** enter the actual sheet width and height; tap top-left, top-right, bottom-right, bottom-left. Keep all four corners visible, use the flat sheet plane, and only enter 1000 × 1000 mm if it really is that size.
5. Click *Tap 2 area corners* and tap the area to count, leaving rulers and grade cards outside. Then **Analyse pieces**.
6. Zoom with the mouse wheel. Check all outlines; delete false ones and draw replacements/missing pieces. Select a table row to delete it. Draw on the full photo; finish the outline with its button.
7. Check *I have checked the outlines and calibration* only after reviewing. Export the report. Unchecked reports are marked DRAFT.

Lay pieces flat, separated, on a clean contrasting sheet. Avoid glare, shadows and blur. Hidden surfaces and thickness cannot be recovered from a single photo. A raised/curled piece is not exactly on the calibrated sheet plane.

## What “size” means

The graded value is the **longest side of the smallest rotated bounding rectangle around the visible piece**. Width is the other side. The app also reports visible projected area. This is a 2D image measurement; it is not a sieve test, mass measurement or certified acceptance test. Fine exposed wires and ambiguous/overlapping pieces require outline review. Overall batch pass/fail is deliberately not automatic: no allowed out-of-range percentage has been supplied.

The supplied pilot photographs have no verified numerical size ground truth and include repeated layouts. No accuracy claim or mm certificate is possible from these photos alone. Validate the trained model with new real layouts and several manually measured pieces before issuing production quality reports.

## Dataset/Colab

Use `TyreShred_Pilot_Dataset.zip` with `TyreShred_Training_Colab.ipynb`. One class = `tyre_piece`; the product grade comes from operator selection and calibrated dimensions. Validation and test photos are independent of training cutouts; synthetic images are training-only. See the dataset assessment for exact provenance and limitations.

AI components use Ultralytics, PyTorch and ONNX Runtime under their respective vendor licences. PyQt5 and other dependencies retain their own licences. The core app does not relicense the supplied photographs or third-party models.
