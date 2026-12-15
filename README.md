# Deepfake Detector (experimental)

A web app that takes an image or a short video, finds the faces in it, and estimates whether each face looks **AI-generated**. Built for the Tinkering Lab IIT Roorkee Winter Code Projects 2026.

**Live app:** [ADD YOUR STREAMLIT LINK HERE]
**Demo video (2 min):** [ADD LINK HERE]

> **Important:** this is a student project. It was trained on StyleGAN and Stable Diffusion faces only. It can miss other AI generators and has **not** been tested on face-swap or lip-sync videos. Treat its output as a hint, never as proof. The app wording reflects this: it says "Likely FAKE" or "No strong signs of manipulation", not "Real".

[ADD A SCREENSHOT OF THE APP HERE]

---

## What it does

- **Image tab:** upload a photo. Every face found gets its own fake score.
- **Video tab:** upload a short clip. The app samples 16 evenly spaced frames, scores the face in each, and averages the scores into one verdict.

## How it works

1. **Face detection:** MediaPipe BlazeFace (short-range) finds faces and the app crops each one with a 20% margin.
2. **Classification:** an EfficientNet-B0 (pretrained on ImageNet) fine-tuned for two classes, real and fake.
3. **Aggregation:** for video, the fake scores of the sampled frames are averaged. A score above 0.5 is reported as "Likely FAKE".
4. **Interface:** Streamlit, deployed on Streamlit Community Cloud (Python 3.11, CPU only).

## How the model was built (the full story)

### Step 1: Pretrained detectors failed on my own data

I first tried three open-source deepfake classifiers from HuggingFace on 16 face crops from a real webcam video of myself, then on a balanced set of 50 real and 50 fake faces from the 140k Real and Fake Faces dataset.

| Model | Webcam video fake score | Real faces flagged as fake | Fakes caught |
|---|---|---|---|
| dima806/deepfake_vs_real_image_detection | 97.6% | 18 / 50 | 27 / 50 |
| prithivMLmods/Deep-Fake-Detector-v2-Model | 46.3% | 32 / 50 | 30 / 50 |
| Wvolf/ViT_Deepfake_Detection | 99.8% | 20 / 50 | 30 / 50 |

All three were close to guessing (48-60% overall) and wrongly flagged my real video. Possible reasons are domain shift (webcam grain, compression, lighting) and the models having been trained on different data. I did not isolate the exact cause.

### Step 2: Fine-tuned my own model on StyleGAN faces

I fine-tuned EfficientNet-B0 on 10,000 images from the 140k Real and Fake Faces dataset (3 epochs, blur and JPEG-compression augmentation).

- On its own test images: 98 / 100 correct (2 real faces flagged, 50 / 50 fakes caught).
- On my real webcam video: **0.39% fake, 0 of 16 frames flagged.**

### Step 3: Found a blind spot, then fixed it

When I tested the app on an AI-generated photo of a man made with a newer generator, it said **REAL with a 0.1% fake score**. The model had only ever seen StyleGAN fakes. I measured the gap on 500 Stable Diffusion faces that were held out of training:

| Model | Stable Diffusion fakes caught | StyleGAN fakes caught | Real faces wrongly flagged |
|---|---|---|---|
| v1 (StyleGAN only) | **8 / 500** | 498 / 500 | 15 / 500 |
| v2 (StyleGAN + Stable Diffusion) | **500 / 500** | 481 / 500 | 6 / 500 |

v2 was trained on 16,000 images (8,000 real, 8,000 fake: 4,000 StyleGAN and 4,000 Stable Diffusion), 3 epochs, AdamW, learning rate 1e-4, batch size 64, with resize to 256, horizontal flip, random blur and random JPEG compression. The Stable Diffusion images came from the GRAVEX-200K dataset (`200k-real-vs-ai-visuals-by-mbilal`). I selected them by the `_SD_` marker in their filenames and excluded the dataset's augmented copies. This is an assumption about how the dataset labels its files, and I did not verify each image's origin.

After this change, the same man's image scored 100% fake.

## Final results (v2)

Test set: 1,250 images that were not used for training: 500 Stable Diffusion fakes, 250 StyleGAN fakes, 500 real faces.

| | Predicted real | Predicted fake |
|---|---|---|
| **Actually real** | 496 | 4 |
| **Actually fake** | 4 | 746 |

| Metric | Value |
|---|---|
| Accuracy | 99.36% |
| Precision | 99.47% |
| Recall | 99.47% |
| False positive rate | 0.80% |
| AUC | 1.000 (rounded to three decimals, not perfect) |

| Group | Correct |
|---|---|
| Stable Diffusion | 500 / 500 |
| StyleGAN | 246 / 250 |
| Real | 496 / 500 |

![Confusion matrix](confusion_matrix.png)

### The 8 misclassified images

![Failures](failures.png)

- **4 StyleGAN fakes were missed** (fake scores 0.18 to 0.41).
- **4 real faces were flagged as fake** (scores 0.64 to 0.87). They include heavy makeup and costume, a face against a black background, and a studio-lit child. With only four examples I can't say these are real patterns.

### Outside test (images from other sources)

[FILL IN AFTER YOUR OUTSIDE TEST: number of AI faces from other generators, number of real phone photos, and the correct counts for each.]

| Group | Correct / Total |
|---|---|
| AI faces from other generators | [ ] |
| Real phone photos | [ ] |

### Video test

[FILL IN: how many real and fake videos you tested and the results. If you had no face-swap videos, write that clearly.]

## Limitations (please read)

- **Same-source test set.** The 1,250 test images are different files from the training images but come from the same datasets, so 99.36% is a best case and not real-world accuracy. A newer AI image (a man with a 32% fake score) was missed by v2, which shows the gap.
- **Only two kinds of fakes were trained on:** StyleGAN and Stable Diffusion. Other generators may be missed.
- **No face-swap or lip-sync testing.** Datasets such as FaceForensics++ and Celeb-DF weren't used, so performance on real deepfake videos is unknown.
- **Video is simplistic.** It scores one face per frame, 16 frames per video, and averages them. Clips with several people are not handled properly. The image tab does score every face separately.
- **Overlapping datasets.** Some filenames in GRAVEX-200K match those in the 140k dataset, so the two probably share images. I used only the Stable Diffusion files and held out 500 for testing, but I did not check every image for overlap.
- **Images with text, graphics or heavy editing** (like comparison collages) give unreliable scores.
- **Not for real decisions.** Don't use it to accuse anyone or to decide whether something is genuine.

## Run it yourself

```bash
git clone https://github.com/dakshgarg2120D/deepfake-detector.git
cd deepfake-detector
pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.11. MediaPipe did not load on Python 3.14 in my deployment test. On Linux you may also need the system packages in `packages.txt`.

Files in this repo:

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `model_v2.pth` | Fine-tuned EfficientNet-B0 weights |
| `face.tflite` | MediaPipe face detector model |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System libraries for deployment |

## What I learned

- A pretrained model's confident score ("1.00") can be confidently wrong on data that looks different from its training set.
- A high test score only matters if the test data differs from the training data. Testing on a new generator exposed a blind spot that the first test missed.
- Fixing a blind spot (adding Stable Diffusion data) improved it dramatically but cost a few StyleGAN detections, and honest reporting needs both numbers.
- Deployment has its own problems: Python versions, system libraries, and Hugging Face Spaces needing a paid plan for Gradio apps meant I moved the app to Streamlit.

## Datasets and credits

- [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (xhlulu)
- GRAVEX-200K / [200k Real vs AI Visuals](https://www.kaggle.com/datasets/muhammadbilal6305/200k-real-vs-ai-visuals-by-mbilal) (muhammadbilal6305)
- EfficientNet-B0 via torchvision, MediaPipe BlazeFace, Streamlit
- Trained on Kaggle (free GPU)

Please check each dataset's license before reusing anything from this project.

## Author

[YOUR NAME], [YEAR AND BRANCH], IIT Roorkee
Built during the Tinkering Lab Winter Code Projects 2026.
