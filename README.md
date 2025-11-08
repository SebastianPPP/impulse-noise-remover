## Authors

Project developed by:
- Contributor 1 - Sebastian Parzych
- Contributor 2 - Kamil Pipka

## Impulse Noise Removal for WAV Files

This project implements an impulse noise removal system for WAV audio files using an Extended Weighted Least Squares (EWLS) algorithm with Autoregressive (AR) modeling. The program can detect and remove impulsive noise disturbances while preserving the original signal characteristics.

## Features

- Detection and removal of impulse noise from WAV audio files
- Adaptive AR modeling using EWLS algorithm
- Linear interpolation for noise burst correction
- Support for 16-bit WAV files
- Interactive parameter configuration
- Comprehensive visualization of results
- Detailed processing statistics

## Requirements

- Python 3.x
- NumPy
- Matplotlib

## Example Files

The `test` directory contains example WAV files processed with different threshold (σ) values while keeping λ=0.995:

- `14.wav` - Original input file with impulse noise
- `14_sigma_3.wav` - Processed with σ=3.0
- `14_sigma_4.wav` - Processed with σ=4.0
- `14_sigma_5_5.wav` - Processed with σ=5.5 

These files demonstrate how the threshold parameter affects noise detection and removal. Lower σ values result in more aggressive noise detection, while higher values are more conservative and may preserve more of the original signal.

## Installation

1. Clone this repository or download the source files
2. Install the required dependencies:
```bash
pip install numpy matplotlib
```

## Usage

Run the script using Python:

```bash
python impulse_noise_remove.py
```

The program will prompt you for:

1. Input WAV file path
2. Output WAV file path
3. Algorithm parameters:
   - AR order (default: 4)
   - Lambda (λ) parameter (default: 0.995)
   - Threshold (σ) (default: 3.0)
   - Maximum burst length (default: 4)
4. Visualization parameters:
   - Start time for plotting [seconds]
   - Duration for plotting [seconds]

## Algorithm Parameters

- **AR Order (r)**: The order of the autoregressive model. Higher orders can capture more complex signal patterns but require more computation.
- **Lambda (λ)**: Forgetting factor for the EWLS algorithm (0 < λ ≤ 1). Values closer to 1 give more weight to historical data.
- **Threshold (σ)**: Detection threshold for impulse noise in standard deviations. Higher values make detection more conservative.
- **Max Burst**: Maximum length of consecutive samples that can be treated as a single noise burst for interpolation.

## Output

The program provides:

1. A processed WAV file with impulse noise removed
2. Processing statistics including:
   - Signal duration
   - Number of detected impulses
   - Percentage of affected samples
3. Visualization plots showing:
   - Original signal with detected impulses
   - Cleaned signal
   - Removed noise (difference)
   - Evolution of AR model parameters

## Limitations

- Currently supports only 16-bit WAV files
- Single channel (mono) output
- Memory usage scales with file size due to full signal processing