# ☀️ Perovskite EL-IV Predictor

## Physics-Informed Machine Learning for Perovskite Solar Cell Characterization

**Predicting IV Parameters from Electroluminescence Spectra**

---

## 🎯 Overview

This web application predicts photovoltaic IV curve parameters (Voc, Jsc, FF, η) from Electroluminescence (EL) spectroscopy measurements using physics-informed machine learning models.

### Key Features
- **Upload EL Spectrum**: Process .txt files with wavelength and intensity data
- **Automatic Parameter Extraction**: Onset, Endset, Peak wavelength, FWHM, Spectral Area
- **Physics-Informed Features**: 15 features from 3 physics kernels (Geometry, Aging, Injection)
- **Multiple Models**: Physics-6 (interpretable), Ridge (WhiteBox), Random Forest (BlackBox)
- **Interactive Visualization**: Real-time spectrum plotting and comparison charts

---

## 📋 Installation

### Requirements
- Python 3.8 or higher
- Windows / Linux / macOS

### Quick Setup (Windows)

1. **Download all files** to a folder
2. **Double-click** `run_app.bat`
3. **Browser opens** automatically at `http://localhost:8501`

### Manual Setup

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run PerovskitePredictor.py
```

---

## 📁 File Structure

```
PerovskitePredictor/
│
├── PerovskitePredictor.py    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── run_app.bat              # Windows launcher
├── README.md                # This file
│
├── PerovskiteDataset.csv    # Training dataset (484 samples)
└── sample_spectra/          # Example EL spectrum files
    └── D4-5_10mA_Day_6.txt
```

---

## 📖 Usage Guide

### 1. Upload EL Spectrum File

**File Format Requirements:**
- Plain text file (.txt)
- Two columns: Wavelength (nm) | EL Intensity (μW/cm²/nm)
- Tab or space separated
- No header row required

**Example:**
```
600.21  1.84E-02
600.45  1.62E-02
780.00  1.25E-01
...
```

### 2. Enter Measurement Parameters

| Parameter | Description | Typical Range |
|-----------|-------------|---------------|
| **Day** | Days since fabrication | 1 - 15 |
| **Injection Current** | Applied current (mA) | 1 - 150 mA |
| **Injection Voltage** | Applied voltage (V) | 1.2 - 6.2 V |

### 3. Select Models

| Model | Type | R² Range | Use Case |
|-------|------|----------|----------|
| **Physics-6** | WhiteBox | 0.41 | Maximum interpretability |
| **Ridge** | WhiteBox | 0.52 | Balanced performance |
| **Random Forest** | BlackBox | 0.68 | Highest accuracy |

### 4. View Results

- **EL Parameters**: Peak λ, FWHM, Onset/Endset, SA
- **IV Predictions**: Voc, Jsc, FF, Efficiency
- **Visualizations**: Spectrum plot, model comparison

---

## 🔬 Physics Background

### Feature Engineering (15 Features, 3 Kernels)

#### Kernel 1: Geometry (3 features)
| Feature | Formula | Physics Basis |
|---------|---------|---------------|
| SA_Norm | SA / SA_max | Normalized emission |
| ln_SA | ln(SA) | Log-scale relationship |
| SA_sq | (SA/SA_max)² | Quadratic efficiency |

#### Kernel 2: Aging (5 features)
| Feature | Formula | Physics Basis |
|---------|---------|---------------|
| **exp_decay** | **exp(-t/τ), τ=5 days** | **⭐ Dominant predictor** |
| Day_lin | Day / Day_max | Linear time |
| Day_sq | (Day/Day_max)² | Accelerated aging |
| SA_norm_exp | SA_norm × exp_decay | Emission × degradation |
| Day_over_SA | Day / SA | Time-emission ratio |

#### Kernel 3: Injection (7 features)
| Feature | Formula | Physics Basis |
|---------|---------|---------------|
| V_inj | V / V_max | Normalized voltage |
| I_inj | I / I_max | Normalized current |
| exp_V_over_Vt | exp(V/V_ref) | Diode equation |
| inv_V | 1/V | Resistance term |
| I_sq | (I/I_max)² | Joule heating |
| SA_over_V | SA/V | Emission per volt |
| P_inj | V×I normalized | Injection power |

### Key Scientific Finding
> **τ = 5 days** exponential decay dominates prediction across all IV parameters,
> validating the physics-based degradation model for perovskite solar cells.

---

## 📊 Model Performance

### Tolerance Accuracy (% predictions within tolerance)

| Model | Voc ±5% | Jsc ±10% | FF ±15% | Eff ±20% |
|-------|---------|----------|---------|----------|
| Physics-6 | 53.5% | 42.4% | 76.4% | 53.5% |
| Ridge | 58.3% | 44.4% | 75.0% | 52.8% |
| **Random Forest** | **70.1%** | **59.0%** | **86.1%** | **71.5%** |

---

## 🖥️ Screenshots

### Main Interface
```
┌─────────────────────────────────────────────────────────────────┐
│  ☀️ Perovskite EL-IV Predictor                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  📤 INPUT SECTION              │  📊 RESULTS                    │
│  ─────────────────            │  ─────────                     │
│  [Browse] Upload Spectrum     │  Peak: 780.2 nm                │
│                               │  FWHM: 47.1 nm                 │
│  Day: [__6__]                 │  SA: 42.17                     │
│  Current: [_10_] mA           │                                │
│  Voltage: [1.9_] V            │  📉 [Spectrum Plot]            │
│                               │                                │
│  Models:                      │  🎯 Predictions:               │
│  ☑ Physics-6                  │  Voc = 0.98 V                  │
│  ☑ Ridge                      │  Jsc = 12.3 mA/cm²             │
│  ☑ Random Forest              │  FF = 0.58                     │
│                               │  Eff = 7.1%                    │
│  [🔮 PREDICT]                 │                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📚 References

### Signal Processing (from onendset16.py)
1. **Baseline Correction**: Linear removal
2. **Savitzky-Golay Filter**: Smoothing (window=51, order=3)
3. **Peak Detection**: 750-810 nm range (MAPbI₃ bandgap)
4. **Gaussian Fitting**: scipy.optimize.curve_fit
5. **Simpson Integration**: Spectral Area calculation

### Normalization Parameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| Day_max | 15 | Maximum days |
| I_max | 150 mA | Maximum current |
| V_max | 6.2 V | Maximum voltage |
| SA_max | 1081.01 | Maximum spectral area |
| τ (tau) | 5 days | Degradation time constant |
| V_ref | 1.04 V | Reference voltage |
| ε | 0.01 | Numerical stability |

---

## 👤 Author

**Jeykishan Kumar K**
- PhD Candidate, Indian Institute of Science (IISc)
- Engineering Officer Grade-II, CPRI Bengaluru (ERED)

---

## 📄 License

This software is provided for research purposes. Please cite appropriately if used in publications.

---

## 🐛 Troubleshooting

### Common Issues

1. **"Streamlit not found"**
   ```bash
   pip install streamlit
   ```

2. **"Port 8501 already in use"**
   ```bash
   streamlit run PerovskitePredictor.py --server.port 8502
   ```

3. **"File format error"**
   - Ensure .txt file has 2 columns (wavelength, intensity)
   - Check for header rows or empty lines
   - Use tab or space separation

4. **"Random Forest not available"**
   - Place `PerovskiteDataset.csv` in the same folder as the app

---

*Last Updated: 2024 | Version 1.0*
