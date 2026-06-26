"""
================================================================================
PEROVSKITE EL-IV PREDICTOR WEB APP
================================================================================
Physics-Informed Machine Learning for Perovskite Solar Cell Characterization
Predicting IV Parameters from Electroluminescence Spectra

Author: Jeykishan Kumar K
Affiliation: CPRI Bengaluru (ERED) & IISc

Features:
- Upload EL spectrum (.txt file)
- Automatic EL parameter extraction (Onset, Endset, Peak, FWHM, SA)
- Physics-informed feature engineering (15 features, 3 kernels)
- Multiple model predictions (Physics-6, WhiteBox, BlackBox)
- Interactive visualization

Run with: streamlit run PerovskitePredictor.py
================================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import simpson
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter, find_peaks
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import warnings
import io
import os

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
# CONSTANTS AND NORMALIZATION PARAMETERS
# ============================================================================
# From training data
PARAMS = {
    'Day_max': 15,
    'I_max': 150,
    'V_max': 6.2,
    'SA_max': 1081.01,
    'epsilon': 0.01,
    'tau': 5,
    'V_ref': 1.04
}

# ============================================================================
# WHITE-BOX MODEL COEFFICIENTS (From SuppTable_S2_Equations.csv)
# ============================================================================
COEFFICIENTS = {
    'Physics6': {
        'Voc': {
            'ln_SA': 0.0225976974,
            'exp_decay': -0.0077594056,
            'SA_norm_exp': -0.0061946425,
            'V_inj': -0.0227392105,
            'P_inj': 0.0237312356,
            'I_inj': -0.0135817056,
            'Intercept': 0.9838208955
        },
        'Jsc': {
            'ln_SA': 0.0835614401,
            'exp_decay': 3.6156297388,
            'SA_norm_exp': -0.8019716482,
            'V_inj': 0.1902217397,
            'P_inj': 0.3245293645,
            'I_inj': -1.7834415790,
            'Intercept': 14.3711940299
        },
        'FF': {
            'ln_SA': 0.0164079488,
            'exp_decay': 0.1056026845,
            'SA_norm_exp': -0.0019472984,
            'V_inj': 0.0037458640,
            'P_inj': -0.0085421596,
            'I_inj': -0.0159442885,
            'Intercept': 0.5967477612
        },
        'Eff': {
            'ln_SA': 0.3509991576,
            'exp_decay': 3.3938447682,
            'SA_norm_exp': -0.3875612154,
            'V_inj': -0.1892467817,
            'P_inj': 0.1415849941,
            'I_inj': -1.0653643229,
            'Intercept': 9.1116119403
        }
    },
    'Ridge': {
        'Voc': {
            'SA_Norm': 0.0090115876, 'ln_SA': 0.0121429837, 'SA_sq': -0.0111630138,
            'Day_lin': -0.0026228459, 'Day_sq': -0.0099967529, 'exp_decay': -0.0149391312,
            'SA_norm_exp': -0.0084344899, 'V_inj': -0.0041029010, 'exp_V_over_Vt': -0.0043704684,
            'Day_over_SA': 0.0007491114, 'inv_V': 0.0074210405, 'I_sq': -0.0018454937,
            'SA_over_V': 0.0107773483, 'P_inj': 0.0045620470, 'I_inj': 0.0005707307,
            'Intercept': 0.9838208955
        },
        'Jsc': {
            'SA_Norm': -0.3419274595, 'ln_SA': 0.4586660255, 'SA_sq': 0.0483742687,
            'Day_lin': -0.7912083881, 'Day_sq': 0.4666288710, 'exp_decay': 2.7464105548,
            'SA_norm_exp': 0.4290625758, 'V_inj': -0.1304727545, 'exp_V_over_Vt': 0.2448776181,
            'Day_over_SA': 0.1825738499, 'inv_V': 0.0381543474, 'I_sq': -0.4813342504,
            'SA_over_V': -1.1375985543, 'P_inj': -0.1997440673, 'I_inj': -0.6849165533,
            'Intercept': 14.3711940299
        },
        'FF': {
            'SA_Norm': 0.0110737750, 'ln_SA': 0.0133418553, 'SA_sq': -0.0055178539,
            'Day_lin': -0.0250322469, 'Day_sq': 0.0364789512, 'exp_decay': 0.1073981227,
            'SA_norm_exp': -0.0085185071, 'V_inj': -0.0002336178, 'exp_V_over_Vt': 0.0017471582,
            'Day_over_SA': 0.0008533818, 'inv_V': 0.0027881628, 'I_sq': -0.0145610187,
            'SA_over_V': 0.0050826860, 'P_inj': 0.0011962098, 'I_inj': -0.0059796622,
            'Intercept': 0.5967477612
        },
        'Eff': {
            'SA_Norm': 0.0126457895, 'ln_SA': 0.5744201822, 'SA_sq': 0.0697499209,
            'Day_lin': -0.7020516198, 'Day_sq': 0.7930767039, 'exp_decay': 3.1082548008,
            'SA_norm_exp': 0.1599462171, 'V_inj': -0.3161784246, 'exp_V_over_Vt': 0.1084702105,
            'Day_over_SA': 0.1543618519, 'inv_V': 0.0853846305, 'I_sq': -0.3681572320,
            'SA_over_V': -0.7154552500, 'P_inj': -0.0400798730, 'I_inj': -0.4547011703,
            'Intercept': 9.1116119403
        }
    },
    'Lasso': {
        'Voc': {
            'SA_Norm': 0.0, 'ln_SA': 0.0115404864, 'SA_sq': -0.0157681849,
            'Day_lin': 0.0, 'Day_sq': -0.0150161522, 'exp_decay': -0.0186952944,
            'SA_norm_exp': -0.0017820486, 'V_inj': 0.0, 'exp_V_over_Vt': -0.0045214979,
            'Day_over_SA': 0.0, 'inv_V': 0.0072597032, 'I_sq': 0.0,
            'SA_over_V': 0.0184007455, 'P_inj': 0.0000454119, 'I_inj': 0.0,
            'Intercept': 0.9838208955
        },
        'Jsc': {
            'SA_Norm': 2.3089138466, 'ln_SA': 0.9265197965, 'SA_sq': 0.6081558257,
            'Day_lin': 1.7611736686, 'Day_sq': 0.0, 'exp_decay': 5.1328543017,
            'SA_norm_exp': 0.3412168731, 'V_inj': -0.2859032745, 'exp_V_over_Vt': 0.1289727314,
            'Day_over_SA': 0.3651051774, 'inv_V': 0.3404508866, 'I_sq': -0.3773969388,
            'SA_over_V': -4.5961104944, 'P_inj': 0.0, 'I_inj': -0.9266724554,
            'Intercept': 14.3711940299
        },
        'FF': {
            'SA_Norm': 0.0, 'ln_SA': 0.0123844275, 'SA_sq': 0.0,
            'Day_lin': 0.0, 'Day_sq': 0.0185000178, 'exp_decay': 0.1174203081,
            'SA_norm_exp': 0.0, 'V_inj': 0.0, 'exp_V_over_Vt': 0.0,
            'Day_over_SA': 0.0, 'inv_V': 0.0, 'I_sq': -0.0142667815,
            'SA_over_V': 0.0, 'P_inj': 0.0, 'I_inj': -0.0032922195,
            'Intercept': 0.5967477612
        },
        'Eff': {
            'SA_Norm': 0.0, 'ln_SA': 0.4348033531, 'SA_sq': 0.0,
            'Day_lin': 0.0, 'Day_sq': 0.8458749811, 'exp_decay': 4.0021898702,
            'SA_norm_exp': 0.0, 'V_inj': -0.1351436840, 'exp_V_over_Vt': 0.0,
            'Day_over_SA': 0.1087121996, 'inv_V': 0.1714975797, 'I_sq': -0.3603128470,
            'SA_over_V': -0.3990462847, 'P_inj': 0.0, 'I_inj': -0.4603156151,
            'Intercept': 9.1116119403
        }
    }
}

# ============================================================================
# EL SPECTRUM PROCESSING FUNCTIONS (from onendset16.py)
# ============================================================================

def baseline_correction(wavelength, intensity):
    """Remove baseline from spectrum using linear correction"""
    start_baseline = np.mean(intensity[:20])
    end_baseline = np.mean(intensity[-20:])
    slope = (end_baseline - start_baseline) / (wavelength[-1] - wavelength[0])
    baseline = start_baseline + slope * (wavelength - wavelength[0])
    corrected_intensity = intensity - baseline
    corrected_intensity = np.maximum(corrected_intensity, 0)
    return corrected_intensity


def gaussian(x, amplitude, mean, std):
    """Gaussian function for curve fitting"""
    return amplitude * np.exp(-(x - mean) ** 2 / (2 * std ** 2))


def find_main_peak(wavelength, intensity):
    """Find the main peak between 750-810nm (MAPbI3 bandgap emission)"""
    mask = (wavelength >= 750) & (wavelength <= 810)
    if not np.any(mask):
        peak_idx = np.argmax(intensity)
    else:
        peak_idx = np.argmax(intensity[mask]) + np.where(mask)[0][0]
    return peak_idx


def process_el_spectrum(wavelength, intensity):
    """
    Process EL spectrum and extract all parameters
    
    Returns:
        dict: Dictionary containing all EL parameters
    """
    # Step 1: Baseline correction
    corrected_intensity = baseline_correction(wavelength, intensity)
    
    # Step 2: Savitzky-Golay smoothing
    window_length = min(51, len(corrected_intensity))
    if window_length % 2 == 0:
        window_length -= 1
    window_length = max(5, window_length)
    smoothed = savgol_filter(corrected_intensity, window_length, min(3, window_length-2))
    smoothed = np.maximum(smoothed, 0)
    
    # Step 3: Find peak in 750-810 nm range
    peak_idx = find_main_peak(wavelength, smoothed)
    peak_wavelength = wavelength[peak_idx]
    peak_intensity = smoothed[peak_idx]
    
    # Step 4: Gaussian curve fitting
    try:
        lower_bound = max(wavelength.min(), 750)
        upper_bound = min(wavelength.max(), 810)
        
        popt, _ = curve_fit(
            gaussian, wavelength, smoothed,
            p0=[peak_intensity, peak_wavelength, 20],
            bounds=([0, lower_bound, 5], [np.inf, upper_bound, 50]),
            maxfev=5000
        )
        gaussian_fit = gaussian(wavelength, *popt)
        fitted_amplitude, fitted_mean, fitted_std = popt
        fwhm = 2.355 * fitted_std  # FWHM = 2.355 * sigma for Gaussian
        
    except Exception as e:
        # Fallback if fitting fails
        fitted_amplitude = peak_intensity
        fitted_mean = peak_wavelength
        fitted_std = 20
        fwhm = 47.1  # Default FWHM
        gaussian_fit = gaussian(wavelength, fitted_amplitude, fitted_mean, fitted_std)
    
    # Step 5: Calculate onset and endset (at 50% of max)
    half_max = peak_intensity / 2
    above_half = smoothed > half_max
    
    if np.any(above_half):
        indices_above = np.where(above_half)[0]
        onset_idx = indices_above[0]
        endset_idx = indices_above[-1]
        onset_wavelength = wavelength[onset_idx]
        endset_wavelength = wavelength[endset_idx]
    else:
        onset_wavelength = wavelength[0]
        endset_wavelength = wavelength[-1]
        onset_idx = 0
        endset_idx = len(wavelength) - 1
    
    # Step 6: Simpson integration for Spectral Area (SA)
    total_area = simpson(y=smoothed, x=wavelength)
    
    # Area between onset and endset
    mask = (wavelength >= onset_wavelength) & (wavelength <= endset_wavelength)
    if np.sum(mask) > 1:
        onset_endset_area = simpson(y=smoothed[mask], x=wavelength[mask])
    else:
        onset_endset_area = total_area
    
    return {
        'wavelength': wavelength,
        'raw_intensity': intensity,
        'corrected_intensity': corrected_intensity,
        'smoothed_intensity': smoothed,
        'gaussian_fit': gaussian_fit,
        'peak_wavelength': fitted_mean,
        'peak_intensity': fitted_amplitude,
        'fwhm': fwhm,
        'onset_wavelength': onset_wavelength,
        'endset_wavelength': endset_wavelength,
        'total_area': total_area,
        'onset_endset_area': onset_endset_area,
        'spectral_area': total_area  # SA used for ML
    }


# ============================================================================
# FEATURE ENGINEERING (15 Physics Features, 3 Kernels)
# ============================================================================

def compute_features(SA, Day, V, I):
    """
    Compute all 15 physics-informed features from 4 raw inputs
    
    Kernel 1: Geometry (3 features)
    Kernel 2: Aging (5 features)  
    Kernel 3: Injection (7 features)
    
    Args:
        SA: Spectral Area
        Day: Day of measurement (1-15)
        V: Injection voltage (V)
        I: Injection current (mA)
    
    Returns:
        dict: All 15 features + raw inputs
    """
    # Avoid division by zero
    SA_safe = max(SA, PARAMS['epsilon'])
    V_safe = max(V, PARAMS['epsilon'])
    Day_safe = max(Day, PARAMS['epsilon'])
    
    # Normalized values
    SA_norm = SA / PARAMS['SA_max']
    Day_norm = Day / PARAMS['Day_max']
    V_norm = V / PARAMS['V_max']
    I_norm = I / PARAMS['I_max']
    
    # KERNEL 1: GEOMETRY (3 features)
    ln_SA = np.log(SA_safe)
    SA_Norm = SA_norm
    SA_sq = SA_norm ** 2
    
    # KERNEL 2: AGING (5 features)
    exp_decay = np.exp(-Day / PARAMS['tau'])
    Day_lin = Day_norm
    Day_sq = Day_norm ** 2
    SA_norm_exp = SA_norm * exp_decay
    Day_over_SA = Day / SA_safe
    
    # KERNEL 3: INJECTION (7 features)
    V_inj = V_norm
    I_inj = I_norm
    exp_V_over_Vt = np.exp(V / PARAMS['V_ref'])
    inv_V = 1 / V_safe
    I_sq = I_norm ** 2
    SA_over_V = SA / V_safe
    P_inj = (V * I) / (PARAMS['V_max'] * PARAMS['I_max'])
    
    return {
        # Geometry Kernel
        'SA_Norm': SA_Norm,
        'ln_SA': ln_SA,
        'SA_sq': SA_sq,
        # Aging Kernel
        'Day_lin': Day_lin,
        'Day_sq': Day_sq,
        'exp_decay': exp_decay,
        'SA_norm_exp': SA_norm_exp,
        'Day_over_SA': Day_over_SA,
        # Injection Kernel
        'V_inj': V_inj,
        'I_inj': I_inj,
        'exp_V_over_Vt': exp_V_over_Vt,
        'inv_V': inv_V,
        'I_sq': I_sq,
        'SA_over_V': SA_over_V,
        'P_inj': P_inj
    }


# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_physics6(features, target):
    """Predict using Physics-6 model (6 features only)"""
    coefs = COEFFICIENTS['Physics6'][target]
    
    prediction = coefs['Intercept']
    prediction += coefs['ln_SA'] * features['ln_SA']
    prediction += coefs['exp_decay'] * features['exp_decay']
    prediction += coefs['SA_norm_exp'] * features['SA_norm_exp']
    prediction += coefs['V_inj'] * features['V_inj']
    prediction += coefs['P_inj'] * features['P_inj']
    prediction += coefs['I_inj'] * features['I_inj']
    
    return prediction


def predict_whitebox(features, target, model='Ridge'):
    """Predict using full 15-feature WhiteBox model"""
    coefs = COEFFICIENTS[model][target]
    
    prediction = coefs['Intercept']
    for feat_name, coef in coefs.items():
        if feat_name != 'Intercept' and feat_name in features:
            prediction += coef * features[feat_name]
    
    return prediction


@st.cache_resource
def train_random_forest():
    """Train Random Forest model on the dataset"""
    # Load dataset
    try:
        # Try multiple possible paths
        possible_paths = [
            '/mnt/project/PerovskiteDataset.csv',
            'PerovskiteDataset.csv',
            '../PerovskiteDataset.csv'
        ]
        
        df = None
        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                break
        
        if df is None:
            return None, None, None, None
        
        # Compute features for all samples
        features_list = []
        for _, row in df.iterrows():
            feat = compute_features(row['Spectral_Area'], row['Day'], row['V_i'], row['I_i'])
            features_list.append(feat)
        
        X = pd.DataFrame(features_list)
        
        # Train models for each target
        models = {}
        for target in ['Voc', 'Jsc', 'FF', 'Eff']:
            y = df[target]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            models[target] = rf
        
        return models, X.columns.tolist(), df, X
    
    except Exception as e:
        st.warning(f"Could not load dataset for Random Forest: {e}")
        return None, None, None, None


# ============================================================================
# STREAMLIT APP UI
# ============================================================================

def main():
    # Header
    st.title("☀️ Perovskite EL-IV Predictor")
    st.markdown("""
    **Physics-Informed Machine Learning for Perovskite Solar Cell Characterization**  
    *Predicting IV Parameters from Electroluminescence Spectra*
    """)
    
    st.markdown("---")
    
    # Sidebar - Information
    with st.sidebar:
        st.header("📖 About")
        st.markdown("""
        This web app predicts photovoltaic IV parameters from 
        Electroluminescence (EL) spectroscopy measurements.
        
        **Inputs:**
        - EL Spectrum file (.txt)
        - Day of measurement
        - Injection current (mA)
        - Injection voltage (V)
        
        **Outputs:**
        - V_oc (Open-circuit voltage)
        - J_sc (Short-circuit current density)
        - FF (Fill Factor)
        - η (Efficiency)
        
        **Models:**
        - Physics-6 (Interpretable)
        - Ridge (WhiteBox)
        - Random Forest (BlackBox)
        """)
        
        st.markdown("---")
        st.markdown("""
        **Author:** Jeykishan Kumar K  
        **Affiliation:** CPRI & IISc
        """)
    
    # Main content - Two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Input Section")
        
        # File upload
        st.subheader("1. Upload EL Spectrum")
        uploaded_file = st.file_uploader(
            "Upload .txt file (Column 1: Wavelength nm, Column 2: EL Intensity μW/cm²/nm)",
            type=['txt'],
            help="Tab or space separated text file with wavelength and intensity columns"
        )
        
        # Manual inputs
        st.subheader("2. Measurement Parameters")
        
        col_a, col_b = st.columns(2)
        with col_a:
            day_input = st.number_input(
                "Day of Measurement",
                min_value=1, max_value=30, value=1, step=1,
                help="Days since device fabrication"
            )
            
            current_input = st.number_input(
                "Injection Current (mA)",
                min_value=0.1, max_value=200.0, value=10.0, step=1.0,
                help="Applied current for EL measurement"
            )
        
        with col_b:
            voltage_input = st.number_input(
                "Injection Voltage (V)",
                min_value=0.5, max_value=10.0, value=2.0, step=0.1,
                help="Applied voltage for EL measurement"
            )
        
        # Model selection
        st.subheader("3. Select Models")
        model_options = st.multiselect(
            "Choose prediction models:",
            ['Physics-6', 'Ridge', 'Lasso', 'Random Forest'],
            default=['Physics-6', 'Ridge', 'Random Forest'],
            help="Select one or more models for comparison"
        )
        
        # Predict button
        predict_clicked = st.button("🔮 Predict IV Parameters", type="primary", use_container_width=True)
    
    # Process and display results
    with col2:
        st.header("📊 Results")
        
        if uploaded_file is not None:
            # Read and process spectrum
            try:
                content = uploaded_file.read().decode('utf-8')
                lines = content.strip().split('\n')
                
                wavelength = []
                intensity = []
                
                for line in lines:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            wavelength.append(float(parts[0]))
                            intensity.append(float(parts[1]))
                        except ValueError:
                            continue
                
                wavelength = np.array(wavelength)
                intensity = np.array(intensity)
                
                if len(wavelength) > 10:
                    # Process spectrum
                    el_params = process_el_spectrum(wavelength, intensity)
                    
                    # Display EL Parameters
                    st.subheader("📈 Extracted EL Parameters")
                    
                    param_col1, param_col2 = st.columns(2)
                    
                    with param_col1:
                        st.metric("Peak Wavelength", f"{el_params['peak_wavelength']:.2f} nm")
                        st.metric("Onset Wavelength", f"{el_params['onset_wavelength']:.2f} nm")
                        st.metric("FWHM", f"{el_params['fwhm']:.2f} nm")
                    
                    with param_col2:
                        st.metric("Peak Intensity", f"{el_params['peak_intensity']:.4f}")
                        st.metric("Endset Wavelength", f"{el_params['endset_wavelength']:.2f} nm")
                        st.metric("Spectral Area (SA)", f"{el_params['spectral_area']:.2f}")
                    
                    # Plot spectrum
                    st.subheader("📉 EL Spectrum Visualization")
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.plot(wavelength, intensity, 'gray', alpha=0.5, label='Raw', linewidth=1)
                    ax.plot(wavelength, el_params['smoothed_intensity'], 'b-', label='Smoothed', linewidth=1.5)
                    ax.plot(wavelength, el_params['gaussian_fit'], 'r--', label='Gaussian Fit', linewidth=2)
                    ax.fill_between(wavelength, 0, el_params['smoothed_intensity'], alpha=0.3, color='orange', label='SA')
                    ax.axvline(el_params['peak_wavelength'], color='green', linestyle=':', label=f'Peak: {el_params["peak_wavelength"]:.1f} nm')
                    ax.axvline(el_params['onset_wavelength'], color='purple', linestyle=':', alpha=0.7)
                    ax.axvline(el_params['endset_wavelength'], color='purple', linestyle=':', alpha=0.7)
                    ax.set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')
                    ax.set_ylabel('EL Intensity (μW/cm²/nm)', fontsize=12, fontweight='bold')
                    ax.set_title('Electroluminescence Spectrum Analysis', fontsize=14, fontweight='bold')
                    ax.legend(loc='upper right')
                    ax.grid(True, alpha=0.3)
                    ax.set_xlim([700, 900])
                    st.pyplot(fig)
                    plt.close()
                    
                    # Make predictions if button clicked
                    if predict_clicked:
                        st.subheader("🎯 Predicted IV Parameters")
                        
                        # Get SA from processed spectrum
                        SA = el_params['spectral_area']
                        
                        # Compute features
                        features = compute_features(SA, day_input, voltage_input, current_input)
                        
                        # Display features (expandable)
                        with st.expander("View Computed Features (15 Physics-Informed Features)"):
                            feat_df = pd.DataFrame([features]).T
                            feat_df.columns = ['Value']
                            st.dataframe(feat_df.style.format("{:.6f}"))
                        
                        # Make predictions
                        results = {}
                        
                        for model_name in model_options:
                            results[model_name] = {}
                            
                            for target in ['Voc', 'Jsc', 'FF', 'Eff']:
                                if model_name == 'Physics-6':
                                    pred = predict_physics6(features, target)
                                elif model_name == 'Ridge':
                                    pred = predict_whitebox(features, target, 'Ridge')
                                elif model_name == 'Lasso':
                                    pred = predict_whitebox(features, target, 'Lasso')
                                elif model_name == 'Random Forest':
                                    rf_models, feat_cols, _, _ = train_random_forest()
                                    if rf_models is not None:
                                        X_pred = pd.DataFrame([features])[feat_cols]
                                        pred = rf_models[target].predict(X_pred)[0]
                                    else:
                                        pred = predict_whitebox(features, target, 'Ridge')
                                else:
                                    pred = 0
                                
                                results[model_name][target] = pred
                        
                        # Display results as table
                        results_df = pd.DataFrame(results).T
                        results_df.columns = ['Voc (V)', 'Jsc (mA/cm²)', 'FF', 'Eff (%)']
                        
                        st.dataframe(
                            results_df.style.format({
                                'Voc (V)': '{:.3f}',
                                'Jsc (mA/cm²)': '{:.2f}',
                                'FF': '{:.4f}',
                                'Eff (%)': '{:.2f}'
                            }).background_gradient(cmap='YlGn', axis=0),
                            use_container_width=True
                        )
                        
                        # Visual comparison
                        st.subheader("📊 Model Comparison")
                        
                        fig2, axes = plt.subplots(2, 2, figsize=(10, 8))
                        targets = ['Voc', 'Jsc', 'FF', 'Eff']
                        units = ['V', 'mA/cm²', '', '%']
                        colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
                        
                        for idx, (target, unit, color) in enumerate(zip(targets, units, colors)):
                            ax = axes[idx // 2, idx % 2]
                            models = list(results.keys())
                            values = [results[m][target] for m in models]
                            
                            bars = ax.bar(models, values, color=color, edgecolor='black', linewidth=1.5)
                            ax.set_ylabel(f'{target} ({unit})' if unit else target, fontweight='bold')
                            ax.set_title(f'{target} Prediction', fontweight='bold')
                            ax.grid(True, alpha=0.3, axis='y')
                            
                            # Add value labels
                            for bar, val in zip(bars, values):
                                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*bar.get_height(),
                                       f'{val:.3f}' if target in ['Voc', 'FF'] else f'{val:.2f}',
                                       ha='center', va='bottom', fontweight='bold', fontsize=9)
                        
                        plt.tight_layout()
                        st.pyplot(fig2)
                        plt.close()
                        
                        # Best model recommendation
                        st.success("""
                        **💡 Recommendation:** Random Forest typically provides the highest accuracy (R² ≈ 0.68-0.82),
                        while Physics-6 offers the best interpretability with explicit equations.
                        """)
                
                else:
                    st.error("Not enough data points in the spectrum file. Please check the file format.")
                    
            except Exception as e:
                st.error(f"Error processing file: {e}")
                st.info("Please ensure the file has two columns: Wavelength (nm) and Intensity (μW/cm²/nm)")
        
        else:
            st.info("👆 Please upload an EL spectrum file to begin.")
            
            # Show example format
            with st.expander("📋 Expected File Format"):
                st.code("""
# Example EL spectrum file format:
# Column 1: Wavelength (nm)
# Column 2: EL Intensity (μW/cm²/nm)
# Tab or space separated

600.21  1.84E-02
600.45  1.62E-02
600.69  5.98E-03
...
780.00  1.25E-01  (peak region)
...
900.00  5.00E-02
                """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
    <p>Physics-Informed ML for Perovskite Solar Cells | Key Finding: τ = 5 days exponential decay dominates prediction</p>
    <p>© 2024 Jeykishan Kumar K | CPRI Bengaluru & IISc</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
