"""
================================================================================
☀️ PEROVSKITE EL-IV PREDICTOR - Professional Edition v2.0
================================================================================
Physics-Informed Machine Learning for Perovskite Solar Cell Characterization
Predicting IV Parameters from Electroluminescence Spectra

Author: Jeykishan Kumar K
Affiliation: CPRI Bengaluru (ERED) & Indian Institute of Science (IISc)

Features:
✓ Tangential-based onset/endset wavelength measurement
✓ Comprehensive EL spectrum analysis
✓ Physics-informed ML predictions (15 features, 3 kernels)
✓ FULL TRANSPARENCY: Shows all coefficients, formulas, calculations
✓ Downloadable publication-quality figures

Run: python -m streamlit run PerovskitePredictor_v2.py
================================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.integrate import simpson
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
import io
import base64
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Perovskite EL-IV Predictor",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    h1 { color: #1a5276; border-bottom: 3px solid #f39c12; padding-bottom: 10px; }
    h2 { color: #2c3e50; border-left: 4px solid #3498db; padding-left: 10px; }
    h3 { color: #34495e; }
    .stExpander { background-color: #ffffff; border-radius: 10px; }
    .equation-box {
        background-color: #f0f8ff;
        border: 2px solid #3498db;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        font-family: 'Courier New', monospace;
    }
    .coef-positive { color: #27ae60; font-weight: bold; }
    .coef-negative { color: #e74c3c; font-weight: bold; }
    .coef-zero { color: #95a5a6; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# NORMALIZATION CONSTANTS (From Training Data)
# ============================================================================
CONSTANTS = {
    'Day_max': 15,
    'I_max': 150,        # mA
    'V_max': 6.2,        # V
    'SA_max': 1081.01,   # Maximum Spectral Area in training data
    'epsilon': 0.01,     # Small value to avoid division by zero
    'tau': 5,            # Degradation time constant (days) - KEY FINDING
    'V_ref': 1.04        # Reference voltage (V)
}

# ============================================================================
# PHYSICAL BOUNDS FOR IV PARAMETERS (Realistic ranges for perovskite solar cells)
# ============================================================================
PHYSICAL_BOUNDS = {
    'Voc': {'min': 0.5, 'max': 1.3, 'unit': 'V', 'typical': '0.85-1.10 V'},
    'Jsc': {'min': 1.0, 'max': 30.0, 'unit': 'mA/cm²', 'typical': '15-25 mA/cm²'},
    'FF': {'min': 0.25, 'max': 0.85, 'unit': '', 'typical': '0.55-0.80'},
    'Eff': {'min': 0.5, 'max': 25.0, 'unit': '%', 'typical': '10-22%'}
}


def apply_physical_bounds(value, target):
    """
    Apply physical constraints to ensure predictions are realistic.
    
    Linear regression can produce values outside physical bounds when
    extrapolating. This function clips predictions to realistic ranges.
    
    Args:
        value: Raw prediction from model
        target: 'Voc', 'Jsc', 'FF', or 'Eff'
    
    Returns:
        Tuple of (constrained_value, warning_flag, warning_message)
    """
    bounds = PHYSICAL_BOUNDS[target]
    original_value = value
    warning = False
    message = ""
    
    if value < bounds['min']:
        value = bounds['min']
        warning = True
        message = f"Raw prediction ({original_value:.4f}) below physical minimum. Clipped to {bounds['min']} {bounds['unit']}"
    elif value > bounds['max']:
        value = bounds['max']
        warning = True
        message = f"Raw prediction ({original_value:.4f}) above physical maximum. Clipped to {bounds['max']} {bounds['unit']}"
    
    return value, warning, message


# ============================================================================
# WHITE-BOX MODEL COEFFICIENTS (From Supplementary Table S2)
# ============================================================================
# These are the exact coefficients from your trained models
# Each model predicts: y = Intercept + Σ(coefficient × feature)

MODELS = {
    'Physics6': {
        'description': '6-feature interpretable model using core physics features',
        'n_features': 6,
        'features_used': ['ln_SA', 'exp_decay', 'SA_norm_exp', 'V_inj', 'P_inj', 'I_inj'],
        'Voc': {
            'Intercept': 0.9838208955,
            'ln_SA': 0.0225976974,
            'exp_decay': -0.0077594056,
            'SA_norm_exp': -0.0061946425,
            'V_inj': -0.0227392105,
            'P_inj': 0.0237312356,
            'I_inj': -0.0135817056
        },
        'Jsc': {
            'Intercept': 14.3711940299,
            'ln_SA': 0.0835614401,
            'exp_decay': 3.6156297388,
            'SA_norm_exp': -0.8019716482,
            'V_inj': 0.1902217397,
            'P_inj': 0.3245293645,
            'I_inj': -1.7834415790
        },
        'FF': {
            'Intercept': 0.5967477612,
            'ln_SA': 0.0164079488,
            'exp_decay': 0.1056026845,
            'SA_norm_exp': -0.0019472984,
            'V_inj': 0.0037458640,
            'P_inj': -0.0085421596,
            'I_inj': -0.0159442885
        },
        'Eff': {
            'Intercept': 9.1116119403,
            'ln_SA': 0.3509991576,
            'exp_decay': 3.3938447682,
            'SA_norm_exp': -0.3875612154,
            'V_inj': -0.1892467817,
            'P_inj': 0.1415849941,
            'I_inj': -1.0653643229
        }
    },
    'Ridge': {
        'description': '15-feature Ridge regression with L2 regularization',
        'n_features': 15,
        'features_used': ['SA_Norm', 'ln_SA', 'SA_sq', 'Day_lin', 'Day_sq', 'exp_decay', 
                         'SA_norm_exp', 'V_inj', 'exp_V_over_Vt', 'Day_over_SA', 'inv_V', 
                         'I_sq', 'SA_over_V', 'P_inj', 'I_inj'],
        'Voc': {
            'Intercept': 0.9838208955,
            'SA_Norm': 0.0090115876, 'ln_SA': 0.0121429837, 'SA_sq': -0.0111630138,
            'Day_lin': -0.0026228459, 'Day_sq': -0.0099967529, 'exp_decay': -0.0149391312,
            'SA_norm_exp': -0.0084344899, 'V_inj': -0.0041029010, 'exp_V_over_Vt': -0.0043704684,
            'Day_over_SA': 0.0007491114, 'inv_V': 0.0074210405, 'I_sq': -0.0018454937,
            'SA_over_V': 0.0107773483, 'P_inj': 0.0045620470, 'I_inj': 0.0005707307
        },
        'Jsc': {
            'Intercept': 14.3711940299,
            'SA_Norm': -0.3419274595, 'ln_SA': 0.4586660255, 'SA_sq': 0.0483742687,
            'Day_lin': -0.7912083881, 'Day_sq': 0.4666288710, 'exp_decay': 2.7464105548,
            'SA_norm_exp': 0.4290625758, 'V_inj': -0.1304727545, 'exp_V_over_Vt': 0.2448776181,
            'Day_over_SA': 0.1825738499, 'inv_V': 0.0381543474, 'I_sq': -0.4813342504,
            'SA_over_V': -1.1375985543, 'P_inj': -0.1997440673, 'I_inj': -0.6849165533
        },
        'FF': {
            'Intercept': 0.5967477612,
            'SA_Norm': 0.0110737750, 'ln_SA': 0.0133418553, 'SA_sq': -0.0055178539,
            'Day_lin': -0.0250322469, 'Day_sq': 0.0364789512, 'exp_decay': 0.1073981227,
            'SA_norm_exp': -0.0085185071, 'V_inj': -0.0002336178, 'exp_V_over_Vt': 0.0017471582,
            'Day_over_SA': 0.0008533818, 'inv_V': 0.0027881628, 'I_sq': -0.0145610187,
            'SA_over_V': 0.0050826860, 'P_inj': 0.0011962098, 'I_inj': -0.0059796622
        },
        'Eff': {
            'Intercept': 9.1116119403,
            'SA_Norm': 0.0126457895, 'ln_SA': 0.5744201822, 'SA_sq': 0.0697499209,
            'Day_lin': -0.7020516198, 'Day_sq': 0.7930767039, 'exp_decay': 3.1082548008,
            'SA_norm_exp': 0.1599462171, 'V_inj': -0.3161784246, 'exp_V_over_Vt': 0.1084702105,
            'Day_over_SA': 0.1543618519, 'inv_V': 0.0853846305, 'I_sq': -0.3681572320,
            'SA_over_V': -0.7154552500, 'P_inj': -0.0400798730, 'I_inj': -0.4547011703
        }
    },
    'Polynomial': {
        'description': 'Polynomial regression (OLS with polynomial features)',
        'n_features': 15,
        'features_used': ['SA_Norm', 'ln_SA', 'SA_sq', 'Day_lin', 'Day_sq', 'exp_decay', 
                         'SA_norm_exp', 'V_inj', 'exp_V_over_Vt', 'Day_over_SA', 'inv_V', 
                         'I_sq', 'SA_over_V', 'P_inj', 'I_inj'],
        'Voc': {
            'Intercept': 0.9838208955,
            'SA_Norm': 0.0529171162, 'ln_SA': 0.0071669497, 'SA_sq': -0.0169700141,
            'Day_lin': -0.4736947992, 'Day_sq': 0.2415959061, 'exp_decay': -0.2523996439,
            'SA_norm_exp': -0.0340520417, 'V_inj': -0.0320227175, 'exp_V_over_Vt': -0.0000871905,
            'Day_over_SA': 0.0020884538, 'inv_V': -0.0066131013, 'I_sq': -0.0172018972,
            'SA_over_V': -0.0018335933, 'P_inj': 0.0475402421, 'I_inj': -0.0222912639
        },
        'Jsc': {
            'Intercept': 14.3711940299,
            'SA_Norm': 5.3639500764, 'ln_SA': 1.1159385261, 'SA_sq': 0.7644584436,
            'Day_lin': 25.0593540304, 'Day_sq': -12.6591675281, 'exp_decay': 16.8723318805,
            'SA_norm_exp': -0.1970237181, 'V_inj': -1.1123491178, 'exp_V_over_Vt': 0.2199327240,
            'Day_over_SA': 0.3340030880, 'inv_V': 0.2931147043, 'I_sq': -0.6289576720,
            'SA_over_V': -7.2927189044, 'P_inj': 0.8605561959, 'I_inj': -1.1277977740
        },
        'FF': {
            'Intercept': 0.5967477612,
            'SA_Norm': 0.0803749247, 'ln_SA': 0.0111976340, 'SA_sq': -0.0018374825,
            'Day_lin': 0.2699469134, 'Day_sq': -0.0981593635, 'exp_decay': 0.2896856832,
            'SA_norm_exp': -0.0631558131, 'V_inj': 0.0069971737, 'exp_V_over_Vt': -0.0011799731,
            'Day_over_SA': 0.0018746241, 'inv_V': 0.0177464326, 'I_sq': -0.0242653059,
            'SA_over_V': -0.0126145569, 'P_inj': 0.0051396941, 'I_inj': 0.0066850678
        },
        'Eff': {
            'Intercept': 9.1116119403,
            'SA_Norm': 3.5418729432, 'ln_SA': 0.7995730163, 'SA_sq': 0.4236969425,
            'Day_lin': 18.1436947321, 'Day_sq': -8.7412087486, 'exp_decay': 13.5118178921,
            'SA_norm_exp': -1.1466117077, 'V_inj': -1.1571289721, 'exp_V_over_Vt': 0.1945488116,
            'Day_over_SA': 0.2099202274, 'inv_V': 0.1011872750, 'I_sq': -0.6511698118,
            'SA_over_V': -3.4142271658, 'P_inj': 0.8427643893, 'I_inj': -0.5917923578
        }
    }
}

# Feature formulas for display
FEATURE_FORMULAS = {
    'SA_Norm': 'SA / SA_max',
    'ln_SA': 'ln(SA)',
    'SA_sq': '(SA / SA_max)²',
    'Day_lin': 'Day / Day_max',
    'Day_sq': '(Day / Day_max)²',
    'exp_decay': 'exp(-Day / τ)',
    'SA_norm_exp': '(SA / SA_max) × exp(-Day / τ)',
    'Day_over_SA': 'Day / SA',
    'V_inj': 'V / V_max',
    'I_inj': 'I / I_max',
    'exp_V_over_Vt': 'exp(V / V_ref)',
    'inv_V': '1 / V',
    'I_sq': '(I / I_max)²',
    'SA_over_V': 'SA / V',
    'P_inj': '(V × I) / (V_max × I_max)'
}

# ============================================================================
# EL SPECTRUM PROCESSING FUNCTIONS
# ============================================================================

def gaussian(x, amplitude, mean, std):
    """Gaussian function for curve fitting"""
    return amplitude * np.exp(-(x - mean) ** 2 / (2 * std ** 2))


def baseline_correction(wavelength, intensity):
    """Remove baseline from spectrum using linear correction"""
    n_baseline = min(20, len(intensity) // 10)
    start_baseline = np.mean(intensity[:n_baseline])
    end_baseline = np.mean(intensity[-n_baseline:])
    
    slope = (end_baseline - start_baseline) / (wavelength[-1] - wavelength[0])
    baseline = start_baseline + slope * (wavelength - wavelength[0])
    
    corrected = intensity - baseline
    corrected = np.maximum(corrected, 0)
    
    return corrected, baseline


def find_tangential_onset_endset(wavelength, intensity, peak_range=(740, 820)):
    """
    Find onset and endset wavelengths using TANGENTIAL method.
    
    Method:
    1. Find the main emission peak in the specified range
    2. Find inflection points on rising and falling edges
    3. Calculate tangent lines at these points
    4. Find intersection of tangents with baseline
    """
    # Smooth the data
    smoothed = gaussian_filter1d(intensity, sigma=3)
    
    # Find peak in the specified range (MAPbI3: 750-810 nm)
    mask_peak = (wavelength >= peak_range[0]) & (wavelength <= peak_range[1])
    
    if np.any(mask_peak) and np.max(smoothed[mask_peak]) > 0.1 * np.max(smoothed):
        peak_idx_in_mask = np.argmax(smoothed[mask_peak])
        peak_idx = np.where(mask_peak)[0][peak_idx_in_mask]
    else:
        peak_idx = np.argmax(smoothed)
    
    peak_wavelength = wavelength[peak_idx]
    peak_intensity = smoothed[peak_idx]
    
    # Calculate first derivative
    dI = np.gradient(smoothed, wavelength)
    
    # Define search regions
    rise_start = max(0, peak_idx - 200)
    fall_end = min(len(wavelength), peak_idx + 200)
    
    # Rising edge
    rising_region = slice(rise_start, peak_idx)
    rising_wavelength = wavelength[rising_region]
    rising_intensity = smoothed[rising_region]
    rising_dI = dI[rising_region]
    
    if len(rising_dI) > 5:
        max_slope_idx = np.argmax(rising_dI)
        rise_x0 = rising_wavelength[max_slope_idx]
        rise_y0 = rising_intensity[max_slope_idx]
        rise_slope = rising_dI[max_slope_idx]
        
        if abs(rise_slope) > 1e-10:
            onset_wavelength = rise_x0 - rise_y0 / rise_slope
        else:
            onset_wavelength = rising_wavelength[0]
    else:
        onset_wavelength = wavelength[0]
        rise_x0, rise_y0, rise_slope = wavelength[0], 0, 0
    
    # Falling edge
    falling_region = slice(peak_idx, fall_end)
    falling_wavelength = wavelength[falling_region]
    falling_intensity = smoothed[falling_region]
    falling_dI = dI[falling_region]
    
    if len(falling_dI) > 5:
        min_slope_idx = np.argmin(falling_dI)
        fall_x0 = falling_wavelength[min_slope_idx]
        fall_y0 = falling_intensity[min_slope_idx]
        fall_slope = falling_dI[min_slope_idx]
        
        if abs(fall_slope) > 1e-10:
            endset_wavelength = fall_x0 - fall_y0 / fall_slope
        else:
            endset_wavelength = falling_wavelength[-1]
    else:
        endset_wavelength = wavelength[-1]
        fall_x0, fall_y0, fall_slope = wavelength[-1], 0, 0
    
    # Ensure physical bounds
    onset_wavelength = max(wavelength[0], min(onset_wavelength, peak_wavelength - 5))
    endset_wavelength = min(wavelength[-1], max(endset_wavelength, peak_wavelength + 5))
    
    if onset_wavelength >= peak_wavelength:
        onset_wavelength = peak_wavelength - 30
    if endset_wavelength <= peak_wavelength:
        endset_wavelength = peak_wavelength + 30
    
    return {
        'onset_wavelength': onset_wavelength,
        'endset_wavelength': endset_wavelength,
        'peak_wavelength': peak_wavelength,
        'peak_intensity': peak_intensity,
        'rise_tangent': {'x0': rise_x0, 'y0': rise_y0, 'slope': rise_slope},
        'fall_tangent': {'x0': fall_x0, 'y0': fall_y0, 'slope': fall_slope},
        'smoothed': smoothed,
        'derivative': dI
    }


def process_el_spectrum_full(wavelength, intensity):
    """Complete EL spectrum processing with tangential onset/endset."""
    
    # Baseline correction
    corrected, baseline = baseline_correction(wavelength, intensity)
    
    # Savitzky-Golay smoothing
    window_length = min(51, len(corrected) - 1)
    if window_length % 2 == 0:
        window_length -= 1
    window_length = max(5, window_length)
    poly_order = min(3, window_length - 2)
    
    smoothed = savgol_filter(corrected, window_length, poly_order)
    smoothed = np.maximum(smoothed, 0)
    
    # Find peak
    mask = (wavelength >= 750) & (wavelength <= 810)
    if np.any(mask):
        peak_idx = np.argmax(smoothed[mask]) + np.where(mask)[0][0]
    else:
        peak_idx = np.argmax(smoothed)
    
    peak_wavelength_raw = wavelength[peak_idx]
    peak_intensity_raw = smoothed[peak_idx]
    
    # Gaussian fitting
    try:
        popt, pcov = curve_fit(
            gaussian, wavelength, smoothed,
            p0=[peak_intensity_raw, peak_wavelength_raw, 25],
            bounds=([0, 720, 5], [np.inf, 850, 80]),
            maxfev=10000
        )
        gaussian_fit = gaussian(wavelength, *popt)
        fitted_amplitude, fitted_mean, fitted_std = popt
        fit_success = True
    except:
        fitted_amplitude = peak_intensity_raw
        fitted_mean = peak_wavelength_raw
        fitted_std = 25
        gaussian_fit = gaussian(wavelength, fitted_amplitude, fitted_mean, fitted_std)
        fit_success = False
    
    # FWHM and bandgap
    fwhm = 2.355 * fitted_std
    bandgap_eV = 1240 / fitted_mean
    
    # Tangential onset/endset
    tangent_data = find_tangential_onset_endset(wavelength, smoothed)
    
    # Spectral Area
    total_area = simpson(y=smoothed, x=wavelength)
    
    return {
        'wavelength': wavelength,
        'raw_intensity': intensity,
        'corrected_intensity': corrected,
        'baseline': baseline,
        'smoothed_intensity': smoothed,
        'gaussian_fit': gaussian_fit,
        'peak_wavelength': fitted_mean,
        'peak_intensity': fitted_amplitude,
        'peak_std': fitted_std,
        'fwhm': fwhm,
        'bandgap_eV': bandgap_eV,
        'onset_wavelength': tangent_data['onset_wavelength'],
        'endset_wavelength': tangent_data['endset_wavelength'],
        'rise_tangent': tangent_data['rise_tangent'],
        'fall_tangent': tangent_data['fall_tangent'],
        'total_area': total_area,
        'spectral_area': total_area,
        'fit_success': fit_success,
        'derivative': tangent_data['derivative']
    }


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def compute_all_features(SA, Day, V, I):
    """
    Compute all 15 physics-informed features from raw inputs.
    
    Returns dict with feature names, values, and formulas used.
    """
    # Prevent division by zero
    SA_safe = max(SA, CONSTANTS['epsilon'])
    V_safe = max(V, CONSTANTS['epsilon'])
    Day_safe = max(Day, CONSTANTS['epsilon'])
    
    # Normalized values
    SA_norm = SA / CONSTANTS['SA_max']
    Day_norm = Day / CONSTANTS['Day_max']
    V_norm = V / CONSTANTS['V_max']
    I_norm = I / CONSTANTS['I_max']
    
    # Compute all features with full traceability
    features = {
        # KERNEL 1: GEOMETRY (3 features)
        'SA_Norm': {
            'value': SA_norm,
            'formula': f"{SA:.4f} / {CONSTANTS['SA_max']:.2f}",
            'kernel': 'Geometry'
        },
        'ln_SA': {
            'value': np.log(SA_safe),
            'formula': f"ln({SA_safe:.4f})",
            'kernel': 'Geometry'
        },
        'SA_sq': {
            'value': SA_norm ** 2,
            'formula': f"({SA_norm:.6f})²",
            'kernel': 'Geometry'
        },
        
        # KERNEL 2: AGING (5 features)
        'Day_lin': {
            'value': Day_norm,
            'formula': f"{Day} / {CONSTANTS['Day_max']}",
            'kernel': 'Aging'
        },
        'Day_sq': {
            'value': Day_norm ** 2,
            'formula': f"({Day_norm:.4f})²",
            'kernel': 'Aging'
        },
        'exp_decay': {
            'value': np.exp(-Day / CONSTANTS['tau']),
            'formula': f"exp(-{Day} / {CONSTANTS['tau']})",
            'kernel': 'Aging'
        },
        'SA_norm_exp': {
            'value': SA_norm * np.exp(-Day / CONSTANTS['tau']),
            'formula': f"{SA_norm:.6f} × exp(-{Day}/{CONSTANTS['tau']})",
            'kernel': 'Aging'
        },
        'Day_over_SA': {
            'value': Day / SA_safe,
            'formula': f"{Day} / {SA_safe:.4f}",
            'kernel': 'Aging'
        },
        
        # KERNEL 3: INJECTION (7 features)
        'V_inj': {
            'value': V_norm,
            'formula': f"{V} / {CONSTANTS['V_max']}",
            'kernel': 'Injection'
        },
        'I_inj': {
            'value': I_norm,
            'formula': f"{I} / {CONSTANTS['I_max']}",
            'kernel': 'Injection'
        },
        'exp_V_over_Vt': {
            'value': np.exp(V / CONSTANTS['V_ref']),
            'formula': f"exp({V} / {CONSTANTS['V_ref']})",
            'kernel': 'Injection'
        },
        'inv_V': {
            'value': 1 / V_safe,
            'formula': f"1 / {V_safe}",
            'kernel': 'Injection'
        },
        'I_sq': {
            'value': I_norm ** 2,
            'formula': f"({I_norm:.6f})²",
            'kernel': 'Injection'
        },
        'SA_over_V': {
            'value': SA / V_safe,
            'formula': f"{SA:.4f} / {V_safe}",
            'kernel': 'Injection'
        },
        'P_inj': {
            'value': (V * I) / (CONSTANTS['V_max'] * CONSTANTS['I_max']),
            'formula': f"({V} × {I}) / ({CONSTANTS['V_max']} × {CONSTANTS['I_max']})",
            'kernel': 'Injection'
        }
    }
    
    return features


def get_feature_values(features_dict):
    """Extract just the numerical values from features dict."""
    return {k: v['value'] for k, v in features_dict.items()}


# ============================================================================
# PREDICTION WITH FULL TRANSPARENCY
# ============================================================================

def predict_with_breakdown(features_dict, model_name, target):
    """
    Make prediction and return full breakdown of calculation.
    
    Returns:
        prediction: Final predicted value (with physical bounds applied)
        raw_prediction: Unclipped model output
        breakdown: List of (feature, coefficient, value, contribution)
        warning: Warning message if bounds were applied
    """
    model = MODELS[model_name]
    coefficients = model[target]
    features = get_feature_values(features_dict)
    
    breakdown = []
    
    # Start with intercept
    intercept = coefficients['Intercept']
    raw_prediction = intercept
    breakdown.append({
        'feature': 'Intercept',
        'coefficient': intercept,
        'value': 1.0,
        'contribution': intercept,
        'formula': 'β₀'
    })
    
    # Add each feature contribution
    for feat_name in model['features_used']:
        if feat_name in coefficients and feat_name in features:
            coef = coefficients[feat_name]
            value = features[feat_name]
            contribution = coef * value
            raw_prediction += contribution
            
            breakdown.append({
                'feature': feat_name,
                'coefficient': coef,
                'value': value,
                'contribution': contribution,
                'formula': FEATURE_FORMULAS.get(feat_name, feat_name)
            })
    
    # Apply physical bounds
    prediction, has_warning, warning_msg = apply_physical_bounds(raw_prediction, target)
    
    return prediction, raw_prediction, breakdown, has_warning, warning_msg


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_spectrum_figure(el_params, show_tangents=True):
    """Create comprehensive EL spectrum visualization"""
    
    fig = plt.figure(figsize=(14, 10), facecolor='white')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=0.3, wspace=0.25)
    
    wavelength = el_params['wavelength']
    
    # Panel A: Main Spectrum
    ax1 = fig.add_subplot(gs[0, :])
    
    ax1.plot(wavelength, el_params['raw_intensity'], 'gray', alpha=0.4, 
             linewidth=1, label='Raw Spectrum')
    ax1.plot(wavelength, el_params['smoothed_intensity'], 'b-', 
             linewidth=2, label='Processed Spectrum')
    ax1.plot(wavelength, el_params['gaussian_fit'], 'r--', 
             linewidth=2.5, label='Gaussian Fit')
    ax1.fill_between(wavelength, 0, el_params['smoothed_intensity'], 
                     alpha=0.2, color='orange', label=f"SA = {el_params['spectral_area']:.2f}")
    
    if show_tangents:
        rise = el_params['rise_tangent']
        fall = el_params['fall_tangent']
        
        x_rise = np.linspace(el_params['onset_wavelength'] - 20, rise['x0'] + 30, 100)
        y_rise = rise['slope'] * (x_rise - rise['x0']) + rise['y0']
        y_rise = np.maximum(y_rise, 0)
        ax1.plot(x_rise, y_rise, 'g-', linewidth=2, label='Rising Tangent')
        
        x_fall = np.linspace(fall['x0'] - 30, el_params['endset_wavelength'] + 20, 100)
        y_fall = fall['slope'] * (x_fall - fall['x0']) + fall['y0']
        y_fall = np.maximum(y_fall, 0)
        ax1.plot(x_fall, y_fall, 'm-', linewidth=2, label='Falling Tangent')
        
        ax1.plot(rise['x0'], rise['y0'], 'go', markersize=10, markeredgecolor='k', 
                 markeredgewidth=2, zorder=5)
        ax1.plot(fall['x0'], fall['y0'], 'mo', markersize=10, markeredgecolor='k', 
                 markeredgewidth=2, zorder=5)
    
    ax1.axvline(el_params['onset_wavelength'], color='green', linestyle=':', linewidth=2)
    ax1.axvline(el_params['endset_wavelength'], color='purple', linestyle=':', linewidth=2)
    ax1.axvline(el_params['peak_wavelength'], color='red', linestyle=':', linewidth=2)
    ax1.plot(el_params['peak_wavelength'], el_params['peak_intensity'], 
             'r*', markersize=15, markeredgecolor='k', zorder=5)
    
    ymax = el_params['peak_intensity'] * 1.15
    ax1.annotate(f"Onset\n{el_params['onset_wavelength']:.1f} nm", 
                 xy=(el_params['onset_wavelength'], ymax*0.3),
                 fontsize=10, fontweight='bold', color='green', ha='center')
    ax1.annotate(f"Peak\n{el_params['peak_wavelength']:.1f} nm", 
                 xy=(el_params['peak_wavelength'], el_params['peak_intensity']*1.05),
                 fontsize=10, fontweight='bold', color='red', ha='center')
    ax1.annotate(f"Endset\n{el_params['endset_wavelength']:.1f} nm", 
                 xy=(el_params['endset_wavelength'], ymax*0.3),
                 fontsize=10, fontweight='bold', color='purple', ha='center')
    
    ax1.set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('EL Intensity (μW/cm²/nm)', fontsize=12, fontweight='bold')
    ax1.set_title('Electroluminescence Spectrum with Tangential Onset/Endset Analysis', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([wavelength.min(), wavelength.max()])
    ax1.set_ylim([0, ymax])
    
    # Panel B: Peak Region with FWHM
    ax2 = fig.add_subplot(gs[1, 0])
    
    peak_center = el_params['peak_wavelength']
    zoom_range = 80
    mask_zoom = (wavelength >= peak_center - zoom_range) & (wavelength <= peak_center + zoom_range)
    
    ax2.plot(wavelength[mask_zoom], el_params['smoothed_intensity'][mask_zoom], 'b-', linewidth=2)
    ax2.plot(wavelength[mask_zoom], el_params['gaussian_fit'][mask_zoom], 'r--', linewidth=2.5)
    
    half_max = el_params['peak_intensity'] / 2
    ax2.axhline(half_max, color='orange', linestyle='--', linewidth=2)
    
    fwhm_left = peak_center - el_params['fwhm']/2
    fwhm_right = peak_center + el_params['fwhm']/2
    ax2.axvline(fwhm_left, color='orange', linestyle=':', alpha=0.7)
    ax2.axvline(fwhm_right, color='orange', linestyle=':', alpha=0.7)
    
    ax2.annotate('', xy=(fwhm_left, half_max*1.05), xytext=(fwhm_right, half_max*1.05),
                 arrowprops=dict(arrowstyle='<->', color='orange', lw=2))
    ax2.text(peak_center, half_max*1.15, f'FWHM = {el_params["fwhm"]:.1f} nm', 
             ha='center', fontsize=10, fontweight='bold', color='darkorange')
    
    ax2.set_xlabel('Wavelength (nm)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('EL Intensity', fontsize=11, fontweight='bold')
    ax2.set_title('Peak Region - FWHM Analysis', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Panel C: Derivative
    ax3 = fig.add_subplot(gs[1, 1])
    
    derivative = el_params['derivative']
    ax3.plot(wavelength, derivative, 'b-', linewidth=1.5)
    ax3.axhline(0, color='k', linestyle='-', linewidth=0.5)
    
    rise = el_params['rise_tangent']
    fall = el_params['fall_tangent']
    
    ax3.axvline(rise['x0'], color='green', linestyle='--', alpha=0.7)
    ax3.axvline(fall['x0'], color='purple', linestyle='--', alpha=0.7)
    
    ax3.fill_between(wavelength, 0, derivative, where=(derivative > 0), 
                     alpha=0.3, color='green')
    ax3.fill_between(wavelength, 0, derivative, where=(derivative < 0), 
                     alpha=0.3, color='red')
    
    ax3.set_xlabel('Wavelength (nm)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('dI/dλ', fontsize=11, fontweight='bold')
    ax3.set_title('Derivative Analysis', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def create_equation_breakdown_figure(breakdown_data, model_name, target, prediction):
    """Create visual breakdown of equation calculation with FULL equation display."""
    
    n_rows = len(breakdown_data)
    fig_height = max(10, 3 + n_rows * 0.35)
    
    fig, ax = plt.subplots(figsize=(14, fig_height), facecolor='white')
    ax.axis('off')
    
    # Title
    ax.text(0.5, 0.98, f'{model_name} Model: {target} Prediction', 
            transform=ax.transAxes, fontsize=18, fontweight='bold',
            ha='center', va='top', color='#1a5276')
    
    # Build and display FULL equation
    eq_parts = [f"{breakdown_data[0]['coefficient']:.4f}"]
    for row in breakdown_data[1:]:
        coef = row['coefficient']
        feat = row['feature']
        if coef >= 0:
            eq_parts.append(f"+ {coef:.4f}×{feat}")
        else:
            eq_parts.append(f"- {abs(coef):.4f}×{feat}")
    
    # Full equation (may wrap to multiple lines)
    full_eq = f"{target} = " + " ".join(eq_parts)
    
    # Display equation in a box
    eq_box = plt.Rectangle((0.02, 0.88), 0.96, 0.08, transform=ax.transAxes,
                           facecolor='#e8f4fd', edgecolor='#3498db', linewidth=2)
    ax.add_patch(eq_box)
    
    # Split equation if too long
    if len(full_eq) > 120:
        # Split into multiple lines
        words = full_eq.split()
        lines = []
        current_line = []
        current_len = 0
        
        for word in words:
            if current_len + len(word) > 80:
                lines.append(" ".join(current_line))
                current_line = [word]
                current_len = len(word)
            else:
                current_line.append(word)
                current_len += len(word) + 1
        
        if current_line:
            lines.append(" ".join(current_line))
        
        y_eq = 0.93
        for i, line in enumerate(lines[:3]):  # Max 3 lines
            ax.text(0.5, y_eq - i*0.025, line, transform=ax.transAxes, 
                   fontsize=9, ha='center', va='center', family='monospace',
                   color='#2c3e50')
    else:
        ax.text(0.5, 0.92, full_eq, transform=ax.transAxes, 
               fontsize=10, ha='center', va='center', family='monospace',
               color='#2c3e50')
    
    # Column headers
    y_start = 0.82
    headers = ['Feature', 'Formula', 'Coefficient (β)', 'Value (x)', 'β × x', 'Running Sum']
    x_positions = [0.03, 0.18, 0.38, 0.54, 0.70, 0.87]
    
    for header, x_pos in zip(headers, x_positions):
        ax.text(x_pos, y_start, header, transform=ax.transAxes, fontsize=10, 
                fontweight='bold', color='#2c3e50', ha='left' if x_pos < 0.3 else 'center')
    
    # Header line
    ax.plot([0.02, 0.98], [y_start - 0.015, y_start - 0.015], color='#2c3e50', 
            linewidth=1.5, transform=ax.transAxes)
    
    # Data rows
    y_pos = y_start - 0.04
    row_height = 0.028
    running_total = 0
    
    for i, row in enumerate(breakdown_data):
        running_total += row['contribution']
        
        # Alternating background
        if i % 2 == 0:
            rect = plt.Rectangle((0.02, y_pos - row_height/2), 0.96, row_height,
                                 transform=ax.transAxes, facecolor='#f8f9fa',
                                 edgecolor='none', zorder=0)
            ax.add_patch(rect)
        
        # Feature name
        ax.text(x_positions[0], y_pos, row['feature'], transform=ax.transAxes, 
               fontsize=9, color='#34495e', fontweight='bold' if row['feature'] == 'Intercept' else 'normal')
        
        # Formula
        formula = row.get('formula', '-')
        ax.text(x_positions[1], y_pos, formula[:15], transform=ax.transAxes, 
               fontsize=8, color='#7f8c8d', family='monospace')
        
        # Coefficient
        coef = row['coefficient']
        coef_color = '#27ae60' if coef >= 0 else '#e74c3c'
        ax.text(x_positions[2], y_pos, f"{coef:+.6f}", transform=ax.transAxes, 
               fontsize=9, ha='center', color=coef_color, fontweight='bold', family='monospace')
        
        # Value
        ax.text(x_positions[3], y_pos, f"{row['value']:.6f}", transform=ax.transAxes, 
               fontsize=9, ha='center', color='#2c3e50', family='monospace')
        
        # Contribution
        contrib = row['contribution']
        contrib_color = '#27ae60' if contrib >= 0 else '#e74c3c'
        ax.text(x_positions[4], y_pos, f"{contrib:+.6f}", transform=ax.transAxes, 
               fontsize=9, ha='center', color=contrib_color, fontweight='bold', family='monospace')
        
        # Running total
        ax.text(x_positions[5], y_pos, f"{running_total:.4f}", transform=ax.transAxes, 
               fontsize=9, ha='center', color='#2c3e50', family='monospace')
        
        y_pos -= row_height
    
    # Final result box
    y_pos -= row_height
    result_box = plt.Rectangle((0.25, y_pos - 0.02), 0.50, 0.04, transform=ax.transAxes,
                               facecolor='#d5f5e3', edgecolor='#27ae60', linewidth=2)
    ax.add_patch(result_box)
    
    ax.text(0.5, y_pos, f'FINAL {target} = {prediction:.4f}', 
            transform=ax.transAxes, fontsize=14, fontweight='bold',
            ha='center', color='#1e8449')
    
    # Footer
    ax.text(0.5, 0.02, f'Physics-Informed ML | τ = 5 days | {model_name} Model', 
            transform=ax.transAxes, fontsize=9, ha='center', color='#7f8c8d',
            style='italic')
    
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    # Header
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 20px;'>
        <h1 style='color: white; margin: 0; border: none;'>☀️ Perovskite EL-IV Predictor v2.0</h1>
        <p style='color: #f0f0f0; font-size: 18px; margin-top: 10px;'>Physics-Informed ML with Full Equation Transparency</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📖 About")
        st.markdown("""
        This app predicts IV parameters from EL spectra using 
        **physics-informed machine learning**.
        
        ### ✨ New in v2.0
        - Full equation transparency
        - Step-by-step calculations
        - Coefficient breakdown
        - Tangential onset/endset
        
        ### 🔬 Key Finding
        > **τ = 5 days** exponential decay dominates prediction
        """)
        
        st.markdown("---")
        st.markdown("### 📊 Normalization Constants")
        
        const_df = pd.DataFrame({
            'Constant': list(CONSTANTS.keys()),
            'Value': [f"{v}" for v in CONSTANTS.values()]
        })
        st.dataframe(const_df, hide_index=True, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 📏 Physical Bounds")
        st.markdown("""
        Predictions are constrained to realistic ranges:
        - **Voc**: 0.5 - 1.3 V
        - **Jsc**: 1 - 30 mA/cm²
        - **FF**: 0.25 - 0.85
        - **Eff**: 0.5 - 25%
        
        *Linear models can extrapolate outside training bounds. 
        Physical constraints ensure realistic predictions.*
        """)
    
    # Main content
    st.markdown("## 📤 Input Data")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload EL Spectrum (.txt file)",
            type=['txt'],
            help="Two columns: Wavelength (nm) and Intensity (μW/cm²/nm)"
        )
    
    with col2:
        st.markdown("### Parameters")
        day_input = st.number_input("📅 Day", min_value=1, max_value=30, value=1)
        current_input = st.number_input("⚡ Current (mA)", min_value=0.1, max_value=200.0, value=10.0)
        voltage_input = st.number_input("🔌 Voltage (V)", min_value=0.5, max_value=10.0, value=2.0)
    
    # Model selection
    st.markdown("### 🤖 Select Models")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    
    with col_m1:
        use_physics6 = st.checkbox("Physics-6", value=True)
    with col_m2:
        use_ridge = st.checkbox("Ridge", value=True)
    with col_m3:
        use_polynomial = st.checkbox("Polynomial", value=True)
    with col_m4:
        show_equations = st.checkbox("Show Equations", value=True)
    
    # Process button
    st.markdown("---")
    predict_btn = st.button("🔮 Analyze & Predict", type="primary", use_container_width=True)
    
    if uploaded_file is not None and predict_btn:
        with st.spinner("Processing..."):
            try:
                # Read file
                content = uploaded_file.read().decode('utf-8')
                lines = content.strip().split('\n')
                
                wavelength, intensity = [], []
                for line in lines:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            wavelength.append(float(parts[0]))
                            intensity.append(float(parts[1]))
                        except:
                            continue
                
                wavelength = np.array(wavelength)
                intensity = np.array(intensity)
                
                if len(wavelength) < 50:
                    st.error("Not enough data points")
                    return
                
                # Process spectrum
                el_params = process_el_spectrum_full(wavelength, intensity)
                
                st.success(f"✅ Processed {len(wavelength)} data points")
                
                # Results tabs
                tab1, tab2, tab3, tab4 = st.tabs([
                    "📈 Spectrum", "📋 Parameters", "🎯 Predictions", "📐 Equations"
                ])
                
                # Tab 1: Spectrum
                with tab1:
                    fig_spec = create_spectrum_figure(el_params)
                    st.pyplot(fig_spec)
                    
                    buf = io.BytesIO()
                    fig_spec.savefig(buf, format='png', dpi=300, bbox_inches='tight')
                    buf.seek(0)
                    st.download_button("📥 Download Spectrum", buf, "spectrum.png", "image/png")
                
                # Tab 2: Parameters
                with tab2:
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Peak λ", f"{el_params['peak_wavelength']:.2f} nm")
                        st.metric("FWHM", f"{el_params['fwhm']:.2f} nm")
                    with col2:
                        st.metric("Peak I", f"{el_params['peak_intensity']:.4f}")
                        st.metric("Bandgap", f"{el_params['bandgap_eV']:.3f} eV")
                    with col3:
                        st.metric("Onset (Tangential)", f"{el_params['onset_wavelength']:.2f} nm")
                        st.metric("SA", f"{el_params['spectral_area']:.2f}")
                    with col4:
                        st.metric("Endset (Tangential)", f"{el_params['endset_wavelength']:.2f} nm")
                        width = el_params['endset_wavelength'] - el_params['onset_wavelength']
                        st.metric("Width", f"{width:.1f} nm")
                
                # Tab 3: Predictions
                with tab3:
                    # Compute features
                    SA = el_params['spectral_area']
                    features_dict = compute_all_features(SA, day_input, voltage_input, current_input)
                    
                    # Show features
                    with st.expander("🔧 Computed Physics Features (15 features, 3 kernels)"):
                        feat_df = pd.DataFrame([
                            {
                                'Feature': k,
                                'Value': f"{v['value']:.8f}",
                                'Formula': v['formula'],
                                'Kernel': v['kernel']
                            }
                            for k, v in features_dict.items()
                        ])
                        st.dataframe(feat_df, hide_index=True, use_container_width=True)
                    
                    # Make predictions
                    selected_models = []
                    if use_physics6:
                        selected_models.append('Physics6')
                    if use_ridge:
                        selected_models.append('Ridge')
                    if use_polynomial:
                        selected_models.append('Polynomial')
                    
                    if not selected_models:
                        st.warning("Select at least one model")
                        return
                    
                    # Store all predictions and breakdowns
                    all_predictions = {}
                    all_raw_predictions = {}
                    all_breakdowns = {}
                    all_warnings = {}
                    
                    for model_name in selected_models:
                        all_predictions[model_name] = {}
                        all_raw_predictions[model_name] = {}
                        all_breakdowns[model_name] = {}
                        all_warnings[model_name] = {}
                        
                        for target in ['Voc', 'Jsc', 'FF', 'Eff']:
                            pred, raw_pred, breakdown, has_warning, warning_msg = predict_with_breakdown(
                                features_dict, model_name, target)
                            all_predictions[model_name][target] = pred
                            all_raw_predictions[model_name][target] = raw_pred
                            all_breakdowns[model_name][target] = breakdown
                            all_warnings[model_name][target] = {
                                'has_warning': has_warning,
                                'message': warning_msg,
                                'raw_value': raw_pred
                            }
                    
                    # Display predictions table
                    st.markdown("### Predicted IV Parameters")
                    
                    # Check for any warnings
                    any_warnings = False
                    for model_name in selected_models:
                        for target in ['Voc', 'Jsc', 'FF', 'Eff']:
                            if all_warnings[model_name][target]['has_warning']:
                                any_warnings = True
                                break
                    
                    if any_warnings:
                        st.warning("""
                        ⚠️ **Physical Bounds Applied**: Some raw predictions were outside realistic ranges 
                        and have been clipped to physical bounds. This can happen when input values 
                        differ significantly from training data. See details in the Equations tab.
                        """)
                        
                        # Show physical bounds reference
                        with st.expander("📏 Physical Bounds Reference"):
                            bounds_df = pd.DataFrame([
                                {'Parameter': k, 'Min': v['min'], 'Max': v['max'], 
                                 'Unit': v['unit'], 'Typical Range': v['typical']}
                                for k, v in PHYSICAL_BOUNDS.items()
                            ])
                            st.dataframe(bounds_df, hide_index=True, use_container_width=True)
                    
                    results_df = pd.DataFrame(all_predictions).T
                    results_df.columns = ['Voc (V)', 'Jsc (mA/cm²)', 'FF', 'Eff (%)']
                    
                    st.dataframe(
                        results_df.style.format({
                            'Voc (V)': '{:.4f}',
                            'Jsc (mA/cm²)': '{:.2f}',
                            'FF': '{:.4f}',
                            'Eff (%)': '{:.2f}'
                        }).background_gradient(cmap='YlGn', axis=0),
                        use_container_width=True
                    )
                    
                    # If there are warnings, show raw vs constrained comparison
                    if any_warnings:
                        st.markdown("### Raw vs Constrained Predictions")
                        
                        comparison_data = []
                        for model_name in selected_models:
                            for target in ['Voc', 'Jsc', 'FF', 'Eff']:
                                warning_info = all_warnings[model_name][target]
                                comparison_data.append({
                                    'Model': model_name,
                                    'Parameter': target,
                                    'Raw Prediction': warning_info['raw_value'],
                                    'Constrained': all_predictions[model_name][target],
                                    'Bounds Applied': '⚠️ Yes' if warning_info['has_warning'] else '✅ No'
                                })
                        
                        comparison_df = pd.DataFrame(comparison_data)
                        st.dataframe(
                            comparison_df.style.format({
                                'Raw Prediction': '{:.4f}',
                                'Constrained': '{:.4f}'
                            }),
                            hide_index=True,
                            use_container_width=True
                        )
                    
                    # Bar chart
                    fig_pred, axes = plt.subplots(2, 2, figsize=(12, 8))
                    targets = ['Voc', 'Jsc', 'FF', 'Eff']
                    colors = ['#3498db', '#e74c3c', '#9b59b6', '#27ae60']
                    
                    for idx, (target, color) in enumerate(zip(targets, colors)):
                        ax = axes[idx // 2, idx % 2]
                        values = [all_predictions[m][target] for m in selected_models]
                        bars = ax.bar(selected_models, values, color=color, edgecolor='black')
                        
                        for bar, val in zip(bars, values):
                            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                                   f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
                        
                        ax.set_ylabel(target, fontweight='bold')
                        ax.set_title(f'{target} Predictions', fontweight='bold')
                        ax.grid(True, alpha=0.3, axis='y')
                    
                    plt.tight_layout()
                    st.pyplot(fig_pred)
                
                # Tab 4: Equations (Full Transparency)
                with tab4:
                    st.markdown("### 📐 Complete Model Equations")
                    st.markdown("""
                    All predictions use the linear equation form:
                    
                    **y = β₀ + β₁×x₁ + β₂×x₂ + ... + βₙ×xₙ**
                    
                    where **βᵢ** are trained coefficients and **xᵢ** are physics-informed features.
                    """)
                    
                    # Display complete equations for each model
                    for model_name in selected_models:
                        st.markdown(f"---")
                        st.markdown(f"## 📊 {model_name} Model")
                        st.markdown(f"*{MODELS[model_name]['description']}* | **{MODELS[model_name]['n_features']} features**")
                        
                        # Show all 4 complete equations in a nice box
                        st.markdown("### Complete Equations")
                        
                        equations_html = "<div style='background-color: #f8f9fa; border: 2px solid #2c3e50; border-radius: 10px; padding: 20px; margin: 10px 0;'>"
                        equations_html += "<table style='width: 100%; font-family: monospace; font-size: 11px;'>"
                        
                        for target in ['Voc', 'Jsc', 'FF', 'Eff']:
                            coefs = MODELS[model_name][target]
                            
                            # Build equation
                            eq_str = f"<b>{target}</b> = {coefs['Intercept']:.4f}"
                            
                            for feat in MODELS[model_name]['features_used']:
                                if feat in coefs:
                                    c = coefs[feat]
                                    if c >= 0:
                                        eq_str += f" <span style='color:#27ae60'>+{c:.4f}</span>×{feat}"
                                    else:
                                        eq_str += f" <span style='color:#e74c3c'>{c:.4f}</span>×{feat}"
                            
                            equations_html += f"<tr><td style='padding: 8px; border-bottom: 1px solid #ddd;'>{eq_str}</td></tr>"
                        
                        equations_html += "</table></div>"
                        st.markdown(equations_html, unsafe_allow_html=True)
                        
                        # Detailed breakdown for each target
                        st.markdown("### Step-by-Step Calculations")
                        
                        for target in ['Voc', 'Jsc', 'FF', 'Eff']:
                            pred_value = all_predictions[model_name][target]
                            raw_value = all_raw_predictions[model_name][target]
                            breakdown = all_breakdowns[model_name][target]
                            warning_info = all_warnings[model_name][target]
                            
                            # Show warning indicator in expander title
                            warning_icon = "⚠️" if warning_info['has_warning'] else "✅"
                            
                            with st.expander(f"{warning_icon} {target} = {pred_value:.4f} (Click to see calculation)"):
                                
                                breakdown = all_breakdowns[model_name][target]
                                
                                # Create breakdown table
                                breakdown_df = pd.DataFrame(breakdown)
                                breakdown_df['contribution_str'] = breakdown_df['contribution'].apply(
                                    lambda x: f"+{x:.6f}" if x >= 0 else f"{x:.6f}"
                                )
                                
                                # Calculate running total
                                breakdown_df['running_total'] = breakdown_df['contribution'].cumsum()
                                
                                # Display
                                st.markdown(f"**Complete Equation:**")
                                
                                # Build FULL equation string
                                eq_parts = []
                                intercept_val = breakdown[0]['coefficient']
                                eq_parts.append(f"{intercept_val:.4f}")
                                
                                for row in breakdown[1:]:
                                    coef = row['coefficient']
                                    feat = row['feature']
                                    if coef >= 0:
                                        eq_parts.append(f"+ {coef:.4f}×{feat}")
                                    else:
                                        eq_parts.append(f"- {abs(coef):.4f}×{feat}")
                                
                                # Display full equation in a nice box
                                full_equation = f"{target} = " + " ".join(eq_parts)
                                
                                st.markdown(f"""
                                <div style='background-color: #f0f8ff; border: 2px solid #3498db; 
                                     border-radius: 10px; padding: 15px; margin: 10px 0; 
                                     font-family: "Courier New", monospace; font-size: 12px;
                                     overflow-x: auto; white-space: nowrap;'>
                                <b>{target}</b> = {intercept_val:.6f}
                                """, unsafe_allow_html=True)
                                
                                # Build equation line by line for readability
                                eq_lines = []
                                for row in breakdown[1:]:
                                    coef = row['coefficient']
                                    feat = row['feature']
                                    formula = row['formula']
                                    if coef >= 0:
                                        eq_lines.append(f"    <span style='color: #27ae60;'>+ {coef:+.6f}</span> × <b>{feat}</b>")
                                    else:
                                        eq_lines.append(f"    <span style='color: #e74c3c;'>{coef:+.6f}</span> × <b>{feat}</b>")
                                
                                st.markdown("<br>".join(eq_lines) + "</div>", unsafe_allow_html=True)
                                
                                # Also show compact single-line version
                                st.markdown("**Compact Form:**")
                                compact_eq = f"{target} = {intercept_val:.4f}"
                                for row in breakdown[1:]:
                                    coef = row['coefficient']
                                    feat = row['feature']
                                    compact_eq += f" {coef:+.4f}×{feat}"
                                
                                st.code(compact_eq, language=None)
                                
                                # Show table
                                display_df = breakdown_df[['feature', 'coefficient', 'value', 'contribution', 'running_total']].copy()
                                display_df.columns = ['Feature', 'Coefficient (β)', 'Value (x)', 'Contribution (β×x)', 'Running Total']
                                
                                st.dataframe(
                                    display_df.style.format({
                                        'Coefficient (β)': '{:+.6f}',
                                        'Value (x)': '{:.6f}',
                                        'Contribution (β×x)': '{:+.6f}',
                                        'Running Total': '{:.4f}'
                                    }).applymap(
                                        lambda x: 'color: green' if isinstance(x, str) and x.startswith('+') else 
                                                  ('color: red' if isinstance(x, str) and x.startswith('-') else ''),
                                        subset=['Contribution (β×x)']
                                    ),
                                    use_container_width=True,
                                    hide_index=True
                                )
                                
                                # Show raw and constrained values
                                if warning_info['has_warning']:
                                    st.warning(f"""
                                    **⚠️ Physical Bounds Applied**
                                    - Raw model output: **{raw_value:.4f}**
                                    - {warning_info['message']}
                                    - Constrained value: **{pred_value:.4f}**
                                    """)
                                    st.info(f"**Final {target} = {pred_value:.4f}** (after applying physical bounds)")
                                else:
                                    st.success(f"**Final {target} = {pred_value:.4f}** (within physical bounds ✅)")
                                
                                # Create downloadable figure
                                if show_equations:
                                    fig_eq = create_equation_breakdown_figure(
                                        breakdown, model_name, target, 
                                        all_predictions[model_name][target]
                                    )
                                    
                                    buf = io.BytesIO()
                                    fig_eq.savefig(buf, format='png', dpi=300, bbox_inches='tight')
                                    buf.seek(0)
                                    st.download_button(
                                        f"📥 Download {target} Equation",
                                        buf,
                                        f"{model_name}_{target}_equation.png",
                                        "image/png"
                                    )
                                    plt.close(fig_eq)
                
                plt.close('all')
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p><strong>☀️ Perovskite EL-IV Predictor v2.0</strong> | Full Equation Transparency</p>
        <p>© 2024 Jeykishan Kumar K | CPRI Bengaluru & IISc</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
