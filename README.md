# MINIPROJECT
# Explainable-by-Design Voice Deepfake Detection

A reliability-aware voice deepfake detection system that analyzes WAV and FLAC recordings using Wiener–Hopf linear prediction, interpretable acoustic features, machine learning and calibrated reliability checks.

The system classifies an uploaded recording as:

- **Likely Bonafide** — the recording is likely genuine human speech.
- **Likely Spoof** — the recording is likely synthetic or manipulated speech.
- **Uncertain** — the classifier produced a result, but the recording did not satisfy all calibrated reliability conditions.

The application provides not only a prediction, but also the signal measurements, feature contributions, local segment scores and reliability evidence behind the decision.

---

## About

Voice deepfakes created using text-to-speech and voice-conversion systems can imitate human voices with increasing realism. Many existing detection systems provide only a binary prediction without explaining why a recording was accepted or rejected. They may also produce confident predictions for recordings that are substantially different from their training data.

This project implements an explainable and reliability-aware voice deepfake screening system based on **Wiener–Hopf linear prediction**.

Each recording is decoded, converted to mono and analyzed at 16 kHz. The signal is divided into short overlapping frames, and active speech frames are selected using an RMS-based activity rule. A regularized order-12 Wiener–Hopf linear predictor is then fitted to each active frame.

The predictor produces linear prediction coefficients and a residual signal. These measurements are summarized into 39 interpretable recording-level features, including:

- Linear prediction coefficient statistics
- Prediction gain
- Residual energy
- Residual absolute magnitude
- Residual standard deviation
- Residual skewness
- Residual kurtosis
- Residual zero-crossing rate
- Active-frame ratio

A logistic-regression classifier generates the raw spoof probability. A separate reliability layer then checks whether the recording is supported by the calibrated training domain and whether its prediction remains stable under controlled perturbations.

The final result is therefore a reliability-aware three-way decision instead of an unconditional binary label.

> **Important:** This project is a research and educational screening prototype. Its results are model evidence and must not be treated as identity verification, legal proof or conclusive forensic evidence.

---

## Features

- Accepts **WAV** and **FLAC** audio recordings.
- Converts input recordings to mono and analyzes them at **16 kHz**.
- Uses short-time framing, Hamming windows and active-frame selection.
- Implements Wiener–Hopf linear prediction directly from the autocorrelation system.
- Uses a regularized **order-12 linear predictor**.
- Extracts **39 interpretable recording-level features**.
- Produces three final decisions:
  - Likely Bonafide
  - Likely Spoof
  - Uncertain
- Displays raw bonafide and spoof probabilities.
- Uses a saved F1-maximizing classifier threshold.
- Performs global training-domain reliability assessment.
- Performs predicted-class domain assessment.
- Checks agreement with the nearest class-specific reference.
- Tests prediction stability under:
  - 30-dB Gaussian noise
  - 20-dB Gaussian noise
  - 90% amplitude scaling
  - 10-ms time shift
- Displays exact additive logistic-regression feature contributions.
- Separates bonafide-supporting and spoof-supporting evidence.
- Displays recording waveform and audio information.
- Displays prediction gain across active speech frames.
- Displays LPC coefficient means and standard deviations.
- Produces overlapping local-segment spoof scores.
- Allows segment scores and complete analysis results to be downloaded.
- Provides plain-language analysis summaries.
- Includes automated unit and integration tests.
- Supports reproducible model evaluation using a fixed random seed.
- Includes model-comparison reports and publication-quality figures.

---

## Technologies Used

- **Programming language:** Python
- **Web application:** Streamlit
- **Machine learning:** scikit-learn
- **Numerical processing:** NumPy
- **Data processing:** Pandas
- **Audio processing:** SoundFile, SciPy and project-specific preprocessing
- **Visualization:** Matplotlib
- **Model persistence:** Joblib
- **Testing:** Pytest
- **Version control:** Git and GitHub
- **Development environment:** Visual Studio Code

---

## Dataset

The project uses the **ASVspoof 2019 Logical Access dataset**.

The dataset contains:

- Bonafide human speech
- Text-to-speech attacks
- Voice-conversion attacks
- Multiple known and unseen spoofing systems

The mixed-domain model-comparison experiment used:

| Partition | Number of recordings |
|---|---:|
| Training | 1,800 |
| Validation | 900 |
| Total | 2,700 |

The partitions were class-balanced and included clean and deterministically noise-augmented recordings.

All four comparison models used:

- The same training rows
- The same validation rows
- The same 39 ordered features
- Random seed 42
- The same F1-maximizing threshold-selection procedure

No test data was used for model training, threshold selection or reliability calibration.

### Dataset availability

The ASVspoof audio dataset is not included in this repository because of its size and licensing requirements.

Users must obtain the dataset from its official source and comply with the applicable licence:

- [ASVspoof official website](https://www.asvspoof.org/)
- [ASVspoof 2019 dataset record](https://datashare.ed.ac.uk/handle/10283/3336)

Do not commit the downloaded 7-GB dataset to GitHub.

---

## Requirements

### Operating system

A 64-bit operating system is recommended:

- Windows 10 or Windows 11
- Ubuntu or another modern Linux distribution
- macOS with compatible Python dependencies

### Development tools

- Python 3.11 or later
- Visual Studio Code
- Git
- GitHub account

### Python packages

The project requires packages such as:

- streamlit
- numpy
- pandas
- scipy
- soundfile
- scikit-learn
- matplotlib
- joblib
- pytest

Install the exact project dependencies using:

```bash
python -m pip install -r requirements.txt
```

---

## System Architecture

```mermaid
flowchart TD
    A[WAV or FLAC recording] --> B[Decode audio]
    B --> C[Convert to mono and 16 kHz]
    C --> D[Frame signal and apply Hamming window]
    D --> E[RMS-based active-frame selection]
    E --> F[Order-12 Wiener-Hopf linear prediction]
    F --> G[LPC coefficients and prediction residual]
    G --> H[Extract 39 recording-level features]
    H --> I[Logistic-regression classifier]
    I --> J[Raw bonafide and spoof probabilities]
    H --> K[Global and class-domain checks]
    C --> L[Controlled perturbation stability tests]
    J --> M[Reliability-aware decision layer]
    K --> M
    L --> M
    M --> N{Final result}
    N --> O[Likely Bonafide]
    N --> P[Likely Spoof]
    N --> Q[Uncertain]
    I --> R[Exact feature contributions]
    C --> S[Local segment scores]
```

### Processing stages

1. Upload a WAV or FLAC recording.
2. Decode and normalize the audio.
3. Convert multichannel audio to mono.
4. Resample the signal to 16 kHz when required.
5. Divide the signal into overlapping short-time frames.
6. Select active speech frames using RMS measurements.
7. Apply an order-12 Wiener–Hopf linear predictor.
8. Calculate prediction residuals and prediction gain.
9. Aggregate 39 interpretable features.
10. Generate raw classifier probabilities.
11. Apply global-domain, class-domain and stability checks.
12. Return Likely Bonafide, Likely Spoof or Uncertain.
13. Display the evidence supporting the result.

---

## Project Structure

```text
Voice_Deepfake_Detection_Reconstructed/
│
├── app.py
├── Start_Project.cmd
├── requirements.txt
├── README.md
├── LICENSE
│
├── src/
│   ├── preprocessing.py
│   ├── wiener_hopf.py
│   ├── feature_extraction.py
│   ├── modeling.py
│   ├── inference.py
│   └── reliability.py
│
├── scripts/
│   ├── extract_dataset_features.py
│   ├── train_baselines.py
│   ├── evaluate_model.py
│   ├── calibrate_reliability.py
│   ├── evaluate_reliability.py
│   └── compare_mixed_domain_models.py
│
├── tests/
│   └── test_*.py
│
├── models/
│   ├── best_model.joblib
│   └── reliability_model_v3.joblib
│
├── data/
│   └── features/
│
├── reports/
│   ├── mixed_domain_model_comparison.csv
│   ├── mixed_domain_model_predictions.csv
│   └── figures/
│
├── samples/
│   ├── 01_Bonafide.flac
│   ├── 02_Spoof.flac
│   └── test_tone.wav
│
└── docs/
    ├── completion_report.md
    └── images/
```

The exact filenames may differ slightly depending on the final project version.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY-NAME.git
cd YOUR-REPOSITORY-NAME
```

Replace `YOUR-USERNAME` and `YOUR-REPOSITORY-NAME` with your actual GitHub details.

### 2. Create a virtual environment

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### Windows Command Prompt

```cmd
python -m venv .venv
.venv\Scripts\activate
```

#### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the tests

```bash
python -m pytest -q
```

### 6. Start the application

```bash
python -m streamlit run app.py
```

Open the following address in a browser:

```text
http://localhost:8501
```

Windows users may also start the application by double-clicking:

```text
Start_Project.cmd
```

---

## How to Use

1. Start the Streamlit application.
2. Open `http://localhost:8501`.
3. Upload a WAV or FLAC audio recording.
4. Wait for preprocessing, feature extraction and reliability analysis.
5. Review the final result:
   - Likely Bonafide
   - Likely Spoof
   - Uncertain
6. Examine the reliability-assessment table.
7. Review signal measurements and LPC statistics.
8. Examine the exact classifier contributions.
9. Review the local segment scores.
10. Download the analysis as CSV or plain text if required.

---

## Output

Create the directory `docs/images/` and place the selected screenshots in it using the filenames shown below.

### Output 1 — Likely Bonafide

The recording is classified as bonafide, and all calibrated reliability checks pass.

<img width="1920" height="1200" alt="Screenshot (40)" src="https://github.com/user-attachments/assets/882c94f4-8dc9-4e58-bb38-0d9e08f01938" />


Example result:

- Raw bonafide probability: **99.95%**
- Raw spoof probability: **0.05%**
- Global-domain check: Passed
- Perturbation-stability check: Passed
- Predicted-class domain check: Passed
- Class-reference agreement: Passed
- Final decision: **Likely Bonafide**

---

### Output 2 — Likely Spoof

The recording is classified as spoof, and all calibrated reliability checks pass.

<img width="1920" height="1200" alt="Screenshot (48)" src="https://github.com/user-attachments/assets/64ad7396-f592-4e11-8101-4aa399aec33d" />


Example result:

- Raw bonafide probability: **3.29%**
- Raw spoof probability: **96.71%**
- Global-domain check: Passed
- Perturbation-stability check: Passed
- Predicted-class domain check: Passed
- Class-reference agreement: Passed
- Final decision: **Likely Spoof**

---

### Output 3 — Uncertain

The classifier produces a high raw spoof probability, but the reliability layer rejects the recording because it is outside the calibrated feature domain.

<img width="1920" height="1200" alt="Screenshot (32)" src="https://github.com/user-attachments/assets/3513b3ae-111e-48d7-9dc4-5f76d6477f2b" />


Example result:

- Raw bonafide probability: **3.74%**
- Raw spoof probability: **96.26%**
- Global-domain distance: **29.922**
- Global-domain limit: **9.490**
- Predicted-class distance: **28.653**
- Predicted-class limit: **9.423**
- Perturbation-stability check: Passed
- Global-domain check: Failed
- Predicted-class domain check: Failed
- Final decision: **Uncertain**

This example demonstrates why raw classifier confidence must not be interpreted as certainty. The system abstains when the recording is unsupported by the calibrated feature distribution.

---

## Model Comparison

Four classifiers were trained and evaluated on exactly the same mixed-domain partitions.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC–AUC | EER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.446927 | **0.911111** | **0.918552** | 0.902222 | **0.910314** | **0.963398** | **0.093333** |
| Random Forest | 0.443333 | 0.896667 | 0.888889 | 0.906667 | 0.897690 | 0.961704 | 0.105556 |
| Support Vector Machine | 0.481369 | 0.901111 | 0.909297 | 0.891111 | 0.900112 | 0.960020 | 0.102222 |
| Gradient Boosting | 0.392204 | 0.895556 | 0.885281 | **0.908889** | 0.896930 | 0.958607 | 0.105556 |

### Confusion matrices

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 414 | 36 | 44 | 406 |
| Random Forest | 399 | 51 | 42 | 408 |
| Support Vector Machine | 410 | 40 | 49 | 401 |
| Gradient Boosting | 397 | 53 | 41 | 409 |

Logistic Regression was retained as the principal model because it achieved:

- Highest validation accuracy: **91.11%**
- Highest validation precision: **91.86%**
- Highest validation F1: **91.03%**
- Highest ROC–AUC: **0.9634**
- Lowest EER: **0.0933**
- Exact additive feature-level explanations

The model-comparison results can be found in:

```text
reports/mixed_domain_model_comparison.csv
```

---

## Result Graphs

### Mixed-domain model metrics

<img width="1043" height="507" alt="image" src="https://github.com/user-attachments/assets/8a443dc6-25c1-4022-a92a-28baa848f8ee" />

### Saved classifier thresholds

<img width="1045" height="462" alt="image" src="https://github.com/user-attachments/assets/c82adb53-6b69-4e9a-be74-265abaad2f7f" />

### Confusion matrices

<img width="1046" height="886" alt="image" src="https://github.com/user-attachments/assets/cb8498ec-d567-4f74-8281-92eb5943a21d" />

These figures are generated from the saved comparison CSV rather than manually entered values.

---

## Testing and Verification

The reconstructed project completed the full automated test suite successfully:

```text
206 tests passed
```

Additional model-comparison verification included:

- 33 focused comparison tests passed.
- All models used identical training and validation rows.
- All models used the same ordered feature list.
- Test data was excluded from training and threshold selection.
- Confusion-matrix counts matched the validation row count.
- Fixed-seed repeated runs reproduced thresholds, metrics and probabilities.
- Model-comparison figures were generated successfully.
- Existing production model files remained byte-for-byte unchanged.

The project uses random seed:

```text
42
```

---

## Results and Impact

The project demonstrates that interpretable Wiener–Hopf linear-prediction features can support effective voice deepfake screening without requiring an opaque end-to-end neural network.

The mixed-domain validation comparison showed that Logistic Regression achieved the best overall balance among the four evaluated classifiers. Its performance indicates that the 39-dimensional feature space contains meaningful, approximately linearly separable evidence for bonafide and spoof speech under the evaluated conditions.

The principal research contribution is not limited to classification accuracy. The system exposes several complementary forms of evidence:

- Recording-level spoof probability
- Saved operating threshold
- Exact feature contributions
- Prediction-gain measurements
- LPC coefficient statistics
- Local segment scores
- Global-domain support
- Predicted-class domain support
- Perturbation stability
- Class-reference agreement

The Uncertain outcome is an important safety feature. A recording can receive a high raw spoof probability and still be rejected when its feature pattern lies outside the calibrated training distribution. This reduces the risk of presenting unsupported classifier predictions as reliable conclusions.

Potential application areas include:

- Academic voice-deepfake research
- Media-authentication screening
- Audio-forensics education
- Explainable machine-learning demonstrations
- Preliminary screening of suspicious recordings
- Reliability-aware classification research

The application must not be used as the sole basis for legal, disciplinary, financial or identity-verification decisions.

---

## Limitations

- The project uses balanced research subsets rather than every recording in ASVspoof 2019.
- Performance on ASVspoof does not guarantee performance on every real-world recording.
- New synthesis systems may differ significantly from the training distribution.
- Compression, telephony channels, messaging applications and background noise can affect predictions.
- Raw classifier probabilities are not calibrated certainty estimates.
- Passing all reliability checks does not prove that a prediction is correct.
- The Uncertain outcome detects only some unsupported inputs.
- The system analyzes acoustic evidence and does not verify speaker identity.
- External-domain datasets are required for broader validation.
- Personal or confidential recordings should not be committed to the public repository.

---

## Future Work

Future improvements may include:

- Evaluation on additional public deepfake datasets
- Testing against newer text-to-speech and voice-conversion systems
- Channel and codec augmentation
- Improved probability calibration
- Speaker-independent cross-corpus evaluation
- Expanded out-of-distribution detection
- Conformal or risk-controlled prediction
- Comparison with CNN and self-supervised audio models
- Real-time or streaming inference
- Improved accessibility and mobile-responsive interfaces
- More comprehensive forensic reporting

---

## Reproducibility

To reproduce the four-model comparison:

```bash
python -m scripts.compare_mixed_domain_models --overwrite
```

Expected output files:

```text
reports/mixed_domain_model_comparison.csv
reports/mixed_domain_model_predictions.csv
reports/figures/mixed_domain_model_metrics.png
reports/figures/mixed_domain_model_thresholds.png
reports/figures/mixed_domain_confusion_matrices.png
```

Run the complete automated test suite using:

```bash
python -m pytest -q
```

---

## Public Repository Checklist

Before making this repository public, confirm that it does not contain:

- The complete 7-GB ASVspoof dataset
- Private or personally identifiable recordings
- Passwords, API keys or access tokens
- Virtual-environment folders such as `.venv`
- Temporary test directories
- Python cache folders
- Personal paths or account information
- Files whose licences prohibit redistribution

Recommended `.gitignore` entries:

```gitignore
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.streamlit/secrets.toml
.env
*.log

# Large or licensed datasets
data/raw/
datasets/
ASVspoof2019/
ASVspoof_2019_LA/

# Private audio
private_audio/
uploads/

# Temporary files
tmp/
temp/
*.tmp

# IDE files
.vscode/
.idea/

# Operating-system files
.DS_Store
Thumbs.db
```

Feature CSV files, trained models and sample audio should be published only when their licences and privacy status permit redistribution.

---

## Ethics and Responsible Use

This project is intended for education and research.

A **Likely Spoof** result may incorrectly flag genuine speech. A **Likely Bonafide** result may incorrectly accept synthetic speech. An **Uncertain** result indicates insufficient calibrated support; it does not establish whether the recording is genuine or fake.

Any high-stakes assessment should involve:

- Independent technical analysis
- Provenance and metadata review
- Human expert examination
- Additional forensic tools
- Appropriate legal and ethical safeguards

---

## Articles and References

1. X. Wang, J. Yamagishi, M. Todisco, et al., “ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech,” *Computer Speech & Language*, vol. 64, 101114, 2020.

2. M. Todisco, X. Wang, V. Vestman, et al., “ASVspoof 2019: Future horizons in spoofed and fake audio detection,” in *Proceedings of Interspeech*, pp. 1008–1012, 2019.

3. J. Makhoul, “Linear prediction: A tutorial review,” *Proceedings of the IEEE*, vol. 63, no. 4, pp. 561–580, 1975.

4. N. Wiener, *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*. MIT Press, 1949.

5. N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar and K. Böttinger, “Does audio deepfake detection generalize?” arXiv:2203.16263, 2022.

6. A. Janicki, “Spoofing countermeasure based on analysis of linear prediction error,” in *Proceedings of Interspeech*, pp. 1027–1031, 2015.

7. F. Pedregosa, G. Varoquaux, A. Gramfort, et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

8. Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in *Advances in Neural Information Processing Systems*, vol. 30, 2017.

---

## Research Article

The accompanying Springer-style manuscript contains the detailed methodology, mathematical formulation, experimental design, model comparisons, reliability analysis, result graphs, application demonstrations, limitations and references.

## Author

**Name:** KEERTHIKA A 
**Department:** B.TECH(INFORMATION TECHNOLOGY) 
**Institution:** SAVEETHA ENGINEERING COLLEGE 
**Location:** CHENNAI,TAMILNADU 
**Email:** keerthikaanbalaganak@gmail.com

---

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Note: Third-party datasets, pretrained models, and other
external resources may be subject to their own licenses
and usage restrictions.
---

## Acknowledgements

- ASVspoof organizers and dataset contributors
- University of Edinburgh DataShare
- Scikit-learn development community
- Streamlit development community
- Open-source Python scientific-computing community
- Project guide, department and institution

---

## Disclaimer

This repository provides a research prototype. It does not guarantee that a recording is genuine or synthetic. The authors and contributors are not responsible for decisions made solely from its outputs.
