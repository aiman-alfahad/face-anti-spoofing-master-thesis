# Face anti-spoofing | Master’s thesis, 2020

[Explore the results](https://aiman-alfahad.github.io/face-anti-spoofing-master-thesis/) · [Measurements](results/confusion.csv)

**Identification de personnes par visage, robuste au spoofing** — Aiman Mohammed Ali AL-Fahad and Sidahmed Fayçel Amara, Université des Sciences et de la Technologie d’Oran Mohamed Boudiaf, Telecommunications Networks, 2019–2020. Supervisor M. Keche.

## Live camera

**[Open the camera demo](https://aiman-alfahad.github.io/face-anti-spoofing-master-thesis/camera/)** · [Model credits](camera/WEIGHTS.md)

Select تشغيل الكاميرا and grant camera access. Present one face or a photo. Until three blinks are counted the output is PHOTO ATTACK. Blink slowly three times to enable real versus mask classification. Use إعادة الاختبار between subjects. Video stays in the browser. The browser uses MediaPipe eye landmarks with the same EAR rule, VGGFace weights and cosine nearest-neighbor decision. The two landmark detectors can give different EAR readings. A live face can be labeled PHOTO before completing the blink sequence.

For the original dlib pipeline, download the repository ZIP, extract it, install Python 3.11 x64 with the Windows Python launcher and double-click **Start-Camera.cmd**. The launcher installs pinned packages into a dedicated environment. Press R to reset or Q to quit. The new entry point loads reference data once, resets on face loss and uses the bundled VGGFace convolution weights.

## Interactive lab

[Run the simulation in your browser](https://aiman-alfahad.github.io/face-anti-spoofing-master-thesis/lab/) · [Analysis script](lab/analyze.py)

Choose a real or mask sample, simulate three blinks, then vary the EAR threshold, closure time, number of neighbors and feature noise. The browser computes cosine distances against the other 2,363 rows. The eye trace is simulated. The classifier uses actual reference vectors converted to normalized float32 for the browser.

The leave-one-out check on the supplied arrays correctly classified 1,555 real and 809 mask rows. Among these, 62 have another vector within 0.000001 cosine distance. This is an internal check with possible repeated frames, separate from the thesis test split. Run `python lab/analyze.py` from the root to regenerate the distribution and browser data.

## Introduction and abstract

A face recognition system can match a photograph or a three-dimensional mask to a registered identity. The thesis asks how a webcam can distinguish these presentations from a live face. It combines blink detection for still photographs with deep facial features and nearest-neighbor classification for 3D masks. Video replay was left for future work.

Source sections — Résumé (p. x), Introduction générale (p. xiii), Chapitre 04 — Expérimentations, Résultats et Discussions (pp. 78–96).

## How the webcam pipeline works

![Figure 60, two-stage detection](figures/flow.png)

1. dlib locates 68 facial landmarks. The eye aspect ratio (EAR) divides the sum of two vertical eye distances by twice the horizontal distance. A closure below 0.3 for at least three frames followed by reopening counts as a blink.
2. The scripts display **PHOTO** until the session counter reaches three blinks. The counter is shared across detections. This rule can flag a live subject who has yet to blink.
3. The face crop is resized to 224 × 224. VGGFace with a VGG16 backbone and average pooling produces 512 features. The closest reference by cosine distance supplies the label **Real** (0) or **Mask** (1).

[Figure 61 — Eye landmarks](figures/blink.jpg) · [Figure 62 — Photo example](figures/photo.jpg)

## Chapter 4 · 3DMAD evaluation

The thesis describes 4,826 cropped images (3,211 real and 1,615 masks), with 3,378 for training and 1,448 for testing. Table 1 on page 88 gives the following counts.

| Actual class | Predicted real | Predicted mask |
|---|---:|---:|
| Real | 974 | 0 |
| Mask | 0 | 474 |

**Accuracy 100% · Precision 100% · Recall 100% · HTER 0%** (Tables 2–3, pp. 95–96). Both class error rates are zero. Section 7 also mentions 4,826 test images. The matrix and the split on p. 81 support a test denominator of 1,448. These are the thesis results for mask classification on this split. The webcam examples illustrate the photo rule.

![Figure 59, t-SNE of 3DMAD feature vectors](figures/tsne.png)

## Code and data

| Script | Version |
|---|---|
| [anti-spoofing_2020.py](anti-spoofing_2020.py) | Original 2020 implementation |
| [anti-spoofing.py](anti-spoofing.py) | Later library and API update of the same project, with revised formatting and camera handling |

The supplied runtime arrays contain **2,364 × 512** float64 features and 2,364 integer labels (1,555 real, 809 masks). This differs from the thesis training count. The scripts run webcam inference using these files. The original test split is required to reproduce the published evaluation.

## Run on Windows

Use a Python environment with compatible TensorFlow, Keras and keras-vggface versions. The original environment versions were unavailable. Install the listed dependencies and run from the repository root with a webcam. VGGFace may download pretrained weights on first use. Press **q** to quit.

```sh
python -m pip install -r requirements.txt
python anti-spoofing.py --shape-predictor shape_predictor_68_face_landmarks.dat
```

For the 2020 version substitute `anti-spoofing_2020.py` in the command.

## ملخص المشروع

يتناول مشروع الماجستير في جامعة وهران للعلوم والتكنولوجيا محمد بوضياف عام 2019–2020 كشف محاولات انتحال الهوية أمام كاميرا التعرف على الوجه. يعتمد كشف الصور الثابتة على رمش العين. بعد ثلاث رمشات يستخرج النموذج VGG16 خصائص الوجه ويقارنها بأقرب متجه مرجعي لتمييز الوجه الحقيقي من القناع ثلاثي الأبعاد.

في الفصل الرابع، صُنّفت 1,448 صورة اختبار من 3DMAD تصنيفًا صحيحًا وفق جدول الالتباس. بلغت الدقة والاسترجاع 100% وبلغ متوسط معدلي الخطأ HTER صفرًا. تخص هذه النتائج تجربة الأقنعة في المذكرة. تحتوي ملفات التشغيل المرفقة على 2,364 متجهًا.

الملف `anti-spoofing_2020.py` هو الكود الأصلي لعام 2020، وملف `anti-spoofing.py` هو النسخة المحدّثة لبعض المكتبات وطريقة التعامل مع الكاميرا. شغّل الأمر أعلاه من مجلد المشروع واضغط **q** للخروج.
