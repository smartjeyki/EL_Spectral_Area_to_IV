import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter, find_peaks
import pandas as pd
import os
import matplotlib.pyplot as plt


def baseline_correction(wavelength, intensity):
    """Remove baseline from spectrum"""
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
    """Find the main peak between 750-810nm"""
    mask = (wavelength >= 750) & (wavelength <= 810)
    if not np.any(mask):
        # If no data in the specified range, find the global maximum
        peak_idx = np.argmax(intensity)
    else:
        peak_idx = np.argmax(intensity[mask]) + np.where(mask)[0][0]
    return peak_idx


def normalize_to_gaussian(wavelength, intensity):
    """Convert spectrum to complete Gaussian distribution"""
    corrected_intensity = baseline_correction(wavelength, intensity)

    # Check if we have enough points for Savitzky-Golay filter
    window_length = min(51, len(corrected_intensity))
    if window_length % 2 == 0:  # Make sure it's odd
        window_length -= 1
    window_length = max(5, window_length)  # Minimum window size

    smoothed = savgol_filter(corrected_intensity, window_length, min(3, window_length-2))
    peak_idx = find_main_peak(wavelength, smoothed)

    amplitude = smoothed[peak_idx]
    mean = wavelength[peak_idx]
    std = 20

    try:
        # Adjust bounds based on actual wavelength range
        lower_bound = max(wavelength.min(), 750)
        upper_bound = min(wavelength.max(), 810)

        popt, _ = curve_fit(gaussian, wavelength, smoothed,
                            p0=[amplitude, mean, std],
                            bounds=([0, lower_bound, 5], [np.inf, upper_bound, 50]))

        gaussian_fit = gaussian(wavelength, *popt)
        gaussian_fit = gaussian_fit * (amplitude / np.max(gaussian_fit))

        return gaussian_fit, popt, corrected_intensity, smoothed
    except Exception as e:
        print(f"Fitting failed: {e}")
        # Return a simple Gaussian centered at the peak
        gaussian_fit = gaussian(wavelength, amplitude, mean, std)
        return gaussian_fit, [amplitude, mean, std], corrected_intensity, smoothed


def calculate_areas(wavelength, gaussian_intensity):
    """Calculate both total area and area above 50% max"""
    # Total area under the curve
    total_area = simpson(y=gaussian_intensity, x=wavelength)

    # Area above 50% max
    peak_idx = np.argmax(gaussian_intensity)
    half_max = np.max(gaussian_intensity) / 2

    # Find indices where intensity crosses half_max
    above_half = gaussian_intensity > half_max
    if not np.any(above_half):
        # If nothing is above half max, return zeros
        return total_area, 0, peak_idx, peak_idx, half_max

    # Find first and last points above half_max
    indices_above = np.where(above_half)[0]
    onset_idx = indices_above[0]
    endset_idx = indices_above[-1]

    # Ensure we have enough points for interpolation
    if endset_idx - onset_idx < 2:
        onset_idx = max(0, onset_idx - 1)
        endset_idx = min(len(wavelength) - 1, endset_idx + 1)

    x = wavelength[onset_idx:endset_idx+1]
    y = gaussian_intensity[onset_idx:endset_idx+1]

    if len(x) > 1:
        f = interp1d(x, y, fill_value="extrapolate")
        x_even = np.linspace(x.min(), x.max(), 100)
        y_even = f(x_even)
        area_above_half = simpson(y=np.maximum(y_even - half_max, 0), x=x_even)
    else:
        area_above_half = 0

    return total_area, area_above_half, onset_idx, endset_idx, half_max


def process_spectrum(filename, wavelength, intensity, output_dirs):
    """Process single spectrum and create plots"""
    # Get all versions of the spectrum
    gaussian_intensity, params, corrected_intensity, smoothed = normalize_to_gaussian(wavelength, intensity)

    # Calculate areas
    total_area, area_above_half, onset_idx, endset_idx, half_max = calculate_areas(wavelength, gaussian_intensity)

    # Create plots
    peak_idx = find_main_peak(wavelength, gaussian_intensity)

    # Plot original vs corrected vs gaussian
    plt.figure(figsize=(12, 6))
    plt.plot(wavelength, intensity, 'k-', label='Original', alpha=0.3)
    plt.plot(wavelength, corrected_intensity, 'b-', label='Baseline Corrected', alpha=0.5)
    plt.plot(wavelength, gaussian_intensity, 'r-', label='Gaussian Fit')
    plt.title(f'{filename}\nPeak: {params[1]:.1f}nm, Width: {params[2]:.1f}nm',
              fontsize=16, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=14, fontweight='bold')
    plt.ylabel('EL Intensity (μW/cm²/nm)', fontsize=14, fontweight='bold')
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=12, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dirs['gaussian_dir'], filename.replace('.txt', '_comparison.jpg')))
    plt.close()

    # Save original plot
    plt.figure(figsize=(10, 6))
    plt.plot(wavelength, intensity, 'b-')
    plt.title(f'{filename} (Original)', fontsize=16, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=14, fontweight='bold')
    plt.ylabel('EL Intensity (μW/cm²/nm)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dirs['original_dir'], filename.replace('.txt', '.jpg')))
    plt.close()

    # Save normalized (gaussian) plot
    plt.figure(figsize=(10, 6))
    plt.plot(wavelength, gaussian_intensity, 'r-')
    plt.title(f'{filename} (Gaussian Normalized)', fontsize=16, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=14, fontweight='bold')
    plt.ylabel('EL Intensity (μW/cm²/nm)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dirs['normalized_dir'], filename.replace('.txt', '.jpg')))
    plt.close()

    # Create area50 plot (specific plot for area above 50%)
    plt.figure(figsize=(10, 6))
    plt.plot(wavelength, gaussian_intensity, 'r-', label='Gaussian Fit', linewidth=2)

    # Create mask for filling
    mask = (wavelength >= wavelength[onset_idx]) & (wavelength <= wavelength[endset_idx])
    plt.fill_between(wavelength[mask], half_max, gaussian_intensity[mask],
                     where=(gaussian_intensity[mask] > half_max),
                     alpha=0.5, label='Area above 50% max', color='purple')

    plt.axhline(half_max, color='green', linestyle='--', label='50% max', linewidth=2)
    plt.title(f'{filename}\nArea above 50% max', fontsize=16, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=14, fontweight='bold')
    plt.ylabel('EL Intensity (μW/cm²/nm)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=12, prop={'weight': 'bold'})
    plt.grid(True, alpha=0.3)

    # Add metrics text box for area50 plot
    props = dict(boxstyle='square', facecolor='white', alpha=0.8)
    text = (f'Onset: {wavelength[onset_idx]:.2f} nm\n'
            f'Endset: {wavelength[endset_idx]:.2f} nm\n'
            f'Peak: {params[1]:.2f} nm\n'
            f'Width: {params[2]:.2f} nm\n'
            f'Area above 50%: {area_above_half:.2f}')
    plt.text(0.05, 0.95, text, transform=plt.gca().transAxes,
             fontsize=12, fontweight='bold', bbox=props, verticalalignment='top')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dirs['plot_dir'], filename.replace('.txt', '_area50.jpg')))
    plt.close()

    # Create total area plot
    plt.figure(figsize=(10, 6))
    plt.plot(wavelength, gaussian_intensity, 'r-', label='Gaussian Fit', linewidth=2)
    plt.fill_between(wavelength, 0, gaussian_intensity,
                     alpha=0.3, label='Total Area', color='blue')
    plt.fill_between(wavelength[mask], half_max, gaussian_intensity[mask],
                     where=(gaussian_intensity[mask] > half_max),
                     alpha=0.5, label='Area above 50% max', color='purple')
    plt.axhline(half_max, color='green', linestyle='--', label='50% max', linewidth=2)
    plt.title(f'{filename}\nTotal Area Analysis', fontsize=16, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=14, fontweight='bold')
    plt.ylabel('EL Intensity (μW/cm²/nm)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=12, prop={'weight': 'bold'})
    plt.grid(True, alpha=0.3)

    # Add metrics text box with both areas
    area_ratio = (area_above_half / total_area * 100) if total_area > 0 else 0
    text = (f'Onset: {wavelength[onset_idx]:.2f} nm\n'
            f'Endset: {wavelength[endset_idx]:.2f} nm\n'
            f'Peak: {params[1]:.2f} nm\n'
            f'Width: {params[2]:.2f} nm\n'
            f'Total Area: {total_area:.2f}\n'
            f'Area above 50%: {area_above_half:.2f}\n'
            f'Area Ratio: {area_ratio:.1f}%')
    plt.text(0.05, 0.95, text, transform=plt.gca().transAxes,
             fontsize=12, fontweight='bold', bbox=props, verticalalignment='top')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dirs['total_area_dir'], filename.replace('.txt', '_total_area.jpg')))
    plt.close()

    return {
        'File': filename,
        'Onset (nm)': wavelength[onset_idx],
        'Endset (nm)': wavelength[endset_idx],
        'Peak (nm)': params[1],
        'Width (nm)': params[2],
        'Total Area': total_area,
        'Area above 50%': area_above_half,
        'Area Ratio (%)': area_ratio
    }


def main():
    """Main execution function"""
    # Configuration
    directory = r'F:\OneDrive - Indian Institute of Science\jkpython\Spectra\Spectra_Dis'

    # Create output directories
    output_dirs = {
        'plot_dir': os.path.join(directory, 'area50'),
        'original_dir': os.path.join(directory, 'original'),
        'normalized_dir': os.path.join(directory, 'normalized'),
        'gaussian_dir': os.path.join(directory, 'gaussian_comparison'),
        'total_area_dir': os.path.join(directory, 'total_area')
    }

    # Create directories
    for dir_path in output_dirs.values():
        os.makedirs(dir_path, exist_ok=True)

    results = []

    # Get list of txt files
    txt_files = [f for f in os.listdir(directory) if f.endswith(".txt")]

    if not txt_files:
        print(f"No .txt files found in {directory}")
        return

    print(f"Found {len(txt_files)} spectrum files to process")

    # Process each spectrum
    for filename in txt_files:
        try:
            filepath = os.path.join(directory, filename)
            print(f"\nProcessing: {filename}")

            # Load data
            data = np.loadtxt(filepath)

            # Check data shape
            if data.ndim != 2 or data.shape[1] < 2:
                print(f"  Error: Invalid data format in {filename}. Expected 2 columns.")
                continue

            wavelength = data[:, 0]
            intensity = data[:, 1]

            # Basic validation
            if len(wavelength) < 10:
                print(f"  Error: Too few data points in {filename}")
                continue

            result = process_spectrum(filename, wavelength, intensity, output_dirs)
            results.append(result)
            print(f"  Successfully processed: {filename}")

        except Exception as e:
            print(f"  Error processing {filename}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # Save results
    if results:
        df = pd.DataFrame(results)
        output_file = os.path.join(directory, 'results.xlsx')
        df.to_excel(output_file, index=False)
        print(f"\n{'='*50}")
        print(f"Processing complete! Processed {len(results)} files successfully.")
        print(f"\nOutput locations:")
        print(f"  Original spectra: {output_dirs['original_dir']}")
        print(f"  Gaussian normalized spectra: {output_dirs['normalized_dir']}")
        print(f"  Comparison plots: {output_dirs['gaussian_dir']}")
        print(f"  Area analysis (50%): {output_dirs['plot_dir']}")
        print(f"  Total area analysis: {output_dirs['total_area_dir']}")
        print(f"  Results summary: {output_file}")
    else:
        print("\nNo files were processed successfully.")


if __name__ == "__main__":
    main()
