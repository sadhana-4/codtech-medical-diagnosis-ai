# Task 4: Medical Diagnosis AI

Reference copy of the original CodTech project prepared with AI assistance. Third-party sources and their terms remain credited below.

 - **Name:** SADHANA B M 
 - **Intern ID:** CIS817
 - **Internship duration:** `4 weeks`
 - **Project name:** Medical Diagnosis AI

**CodTech Data Science Internship**

This project teaches binary classification and error analysis using the Wisconsin Diagnostic Breast Cancer dataset. A local browser app displays aggregate holdout metrics and lets you inspect **only predefined historical test examples**. It is not a diagnostic device, does not accept patient data, and must not be used for health decisions.

## Run on Windows

1. Extract this folder and open Command Prompt in it. Install Python 3.11 or 3.12 if needed.
2. Run:

   ```bat
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\python app.py
   ```

3. Open http://127.0.0.1:8074/ in Chrome or Edge. Press **Ctrl+C** in Command Prompt when finished. If the port is taken, run `.venv\Scripts\python app.py --port 8075` and open http://127.0.0.1:8075/.
4. If your PC recognizes `python` but not `py`, use `python` in step 2's first command. On macOS/Linux, use `python3 -m venv .venv` and replace `.venv\Scripts\python` with `.venv/bin/python`.

The browser app runs locally and needs no data download at runtime. Installing the dependencies initially requires internet access.

## How it works

1. Load the 569 rows and 30 numeric features from scikit-learn's bundled copy of the UCI dataset. Those features describe cell nuclei in digitized fine-needle aspirate images, not symptoms or information a person can self-report.
2. Make a reproducible 75/25 stratified split with seed 42. Stratification keeps the class mix similar in both partitions.
3. Fit a scaler and logistic regression in one pipeline on the training rows only. The scaler never learns from test rows. The majority-class baseline is also fit on training rows only.
4. Treat malignant as the positive class. Estimate benchmark scores on the holdout and convert to labels at threshold 0.50. The UI does not accept custom measurements.

## Measured results

Local run with scikit-learn 1.8.0, using 426 training and 143 held-out records:

| Metric | Result |
|---|---:|
| Accuracy | 96.5% |
| Majority-class baseline accuracy | 62.9% |
| Malignant recall | 92.5% |
| Specificity | 98.9% |
| ROC-AUC | 0.996 |

At threshold 0.50, the model returned 89 true negatives, 1 false positive, 4 false negatives and 49 true positives. This is one historical dataset and one split, not clinical performance or individual risk. The score was not validated for calibration, use in other populations, or use in any real-world clinical setting.

## Demo and viva

- **30-second demo:** “I trained logistic regression on a historical breast cancer classification benchmark, without exposing the holdout to the scaler or classifier. The model reached 96.5% accuracy on this split but missed four malignant-labeled records. I'll open one of those false negatives to show why accuracy alone is not enough.”
- **What is recall?** The fraction of positive records the model caught: here 49 out of 53 malignant-labeled test records.
- **What is ROC-AUC?** How well the model ranks positive examples above negatives across score thresholds. It is not accuracy and does not establish that scores are calibrated.
- **Why a baseline?** The majority-class model gets many records right without learning the feature relationships. We need a reference point to say whether the trained model adds value.
- **Why not use it for real diagnosis?** The data is limited and historical. No external validation, subgroup validation, calibration assessment, clinical evaluation or regulatory review was performed.

## Verify

```bat
.venv\Scripts\python app.py --summary
.venv\Scripts\python -m unittest -v
```

The tests start the actual HTTP server and check the landing page, record selection, false-negative walkthrough, invalid-input response, and split separation.

## Source

[Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI: 10.24432/C5DW2B. Data loaded via [scikit-learn's `load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).


## Output evidence

See [outputs/](outputs/) for captures and visual results. Run the project yourself and make sure you can explain the output before submitting.

![Output from running the demo](outputs/false-negative-example.png)

[View the held-out confusion matrix chart](outputs/confusion-matrix.svg).
