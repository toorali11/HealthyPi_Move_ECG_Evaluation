# -*- coding: utf-8 -*-
"""
Created on Fri AUG  27 12:48:54 2025

@author: Toor Ali
"""
# -*- coding: utf-8 -*-
"""
Created on Fri AUG 27 12:48:54 2025

@author: Toor Ali
"""

######################################################
# import modules

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import os

######################################################
# Prompt for ECG file
while True:
    file_path = input("Enter path to ECG CSV file: ").strip()

    # Remove surrounding quotes if any
    if (file_path.startswith("'") and file_path.endswith("'")) or \
       (file_path.startswith('"') and file_path.endswith('"')):
        file_path = file_path[1:-1]

    if os.path.isfile(file_path):
        try:
            ecg_data = pd.read_csv(file_path)
            print(f"Successfully loaded '{file_path}'")
            break
        except Exception as e:
            print(f"Error reading file: {e}. Try again.")
    else:
        print("File not found. Please enter a valid file path.")

######################################################
# Extract signal
y = ecg_data["ECG(mV)"].values
n_samples = len(y)

# IMPORTANT: set this correctly
total_time = 15.0   # seconds

######################################################
# Create time axis
t = np.linspace(0, total_time, n_samples, endpoint=False)

######################################################
# Sampling frequency
fs = n_samples / total_time
nyquist = 0.5 * fs

######################################################
# Bandpass filter optimized for R-peak detection
# Narrower band to emphasize QRS and reduce other ECG components
lowcut = 8.0
highcut = min(25.0, nyquist - 1.0)

low = lowcut / nyquist
high = highcut / nyquist

if 0 < low < high < 1:
    b, a = butter(3, [low, high], btype="band")
    y_filtered = filtfilt(b, a, y)
else:
    print("Invalid cutoff values for given sampling rate. Skipping filtering.")
    y_filtered = y.copy()

######################################################
# Optional enhancement for R-peak detection
# Squaring boosts sharp QRS peaks and suppresses smaller residual waves
y_detect = y_filtered ** 2

######################################################
# Show reference plot before loop
plt.figure(figsize=(12, 4))
plt.plot(t, y_filtered, linewidth=1, color="blue")
plt.title("Reference ECG Signal (Bandpass Filtered for R-peaks)")
plt.xlabel("Time (s)")
plt.ylabel("ECG (mV)")
plt.grid(True)
plt.show()

print("Reference plot shown. Use this to decide clipping ranges.\n")

#####################################################
# Interactive clipping loop
while True:
    try:
        xmin = float(input("Enter x-axis min (seconds): "))
        xmax = float(input("Enter x-axis max (seconds): "))
        ymin = float(input("Enter y-axis min (mV or squared units): "))
        ymax = float(input("Enter y-axis max (mV or squared units): "))
    except ValueError:
        print("Invalid input, please enter numbers.")
        continue

    # Ask user if they want to invert the signal
    # Usually NOT needed after squaring, but left here for flexibility
    invert_choice = input("Do you want to invert the ECG signal? (y/n): ").strip().lower()

    if invert_choice == "y":
        y_to_plot = -1 * y_detect
    else:
        y_to_plot = y_detect

    # Clip signal (y-axis)
    y_clipped = np.clip(y_to_plot, ymin, ymax)

    # Plot
    plt.figure(figsize=(12, 4))
    plt.plot(t, y_clipped, linewidth=1, color="darkred")
    plt.title("ECG Signal (QRS-enhanced + Clipped)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.grid(True)
    plt.show()

    cont = input("Satisfied? (y/n): ").strip().lower()
    if cont == "y":
        print("Proceeding with these settings.")
        break

######################################################
# Detect R-peaks
signal_for_detection = y_clipped

# Better default threshold based on signal statistics
default_height = np.mean(signal_for_detection) + 0.8 * np.std(signal_for_detection)

while True:
    height_input = input(f"Enter minimum R-peak height (default {default_height:.3f}): ")
    try:
        min_height = float(height_input)
    except ValueError:
        min_height = default_height

    # distance: 0.25 s refractory period (~240 bpm max)
    peaks, properties = find_peaks(
        signal_for_detection,
        height=min_height,
        distance=int(fs * 0.25),
        prominence=np.std(signal_for_detection) * 0.5
    )

    # Plot ECG with detected R-peaks
    plt.figure(figsize=(12, 4))
    plt.plot(t, signal_for_detection, color="darkred", label="Detection signal")
    plt.plot(t[peaks], signal_for_detection[peaks], "ro", label="R-peaks")
    plt.title(f"ECG with Detected R-peaks (height={min_height:.3f})")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.xlim(xmin, xmax)
    plt.grid(True)
    plt.legend()
    plt.show()

    satisfied = input("Are you satisfied with the detected peaks? (y/n): ").strip().lower()
    if satisfied == 'y':
        break

#####################################################
# Calculate RR intervals (in seconds)
rr_intervals = np.diff(t[peaks])

print("********************************************************")
print("RR intervals (s):", rr_intervals)
print("********************************************************")
print("Average RR interval (s):", np.mean(rr_intervals))
print("********************************************************")
print("Heart Rate (bpm):", 60 / np.mean(rr_intervals))
print("********************************************************")
