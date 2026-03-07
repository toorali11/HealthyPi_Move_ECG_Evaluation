# -*- coding: utf-8 -*-
"""
Created on Fri AUG 27 12:48:54 2025

@author: Toor Ali
"""

######################################################
# Import modules

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

######################################################
# Prompt for ECG file
while True:
    file_path = input("Enter path to ECG CSV file: ").strip()

    # Remove surrounding quotes if present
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
# Extract ECG signal
y = ecg_data["ECG(mV)"].values
n_samples = len(y)

# Set recording duration correctly
total_time = 15.0  # seconds

######################################################
# Create time axis and sampling frequency
t = np.linspace(0, total_time, n_samples, endpoint=False)
fs = n_samples / total_time
nyquist = 0.5 * fs

######################################################
# Bandpass filter optimized for R-peak detection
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
# QRS enhancement for peak detection
# Squaring makes all peaks positive and emphasizes R-peaks
y_detect = y_filtered ** 2

######################################################
# Show filtered reference plot
plt.figure(figsize=(12, 4))
plt.plot(t, y_filtered, linewidth=1, color="blue")
plt.title("Reference ECG Signal (Bandpass Filtered)")
plt.xlabel("Time (s)")
plt.ylabel("ECG (mV)")
plt.grid(True)
plt.show()

print("Reference plot shown. Use this to decide clipping ranges.\n")

######################################################
# Interactive clipping loop
while True:
    try:
        xmin = float(input("Enter x-axis min (seconds): "))
        xmax = float(input("Enter x-axis max (seconds): "))
        ymin = float(input("Enter y-axis min (amplitude): "))
        ymax = float(input("Enter y-axis max (amplitude): "))
    except ValueError:
        print("Invalid input, please enter numbers.")
        continue

    # Use squared signal directly; inversion is unnecessary after squaring
    y_clipped = np.clip(y_detect, ymin, ymax)

    # Plot clipped detection signal
    plt.figure(figsize=(12, 4))
    plt.plot(t, y_clipped, linewidth=1, color="darkred")
    plt.title("ECG Signal for R-Peak Detection (Squared + Clipped)")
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

# Default threshold based on signal statistics
default_height = np.mean(signal_for_detection) + 0.8 * np.std(signal_for_detection)

while True:
    height_input = input(f"Enter minimum R-peak height (default {default_height:.3f}): ")
    try:
        min_height = float(height_input)
    except ValueError:
        min_height = default_height

    peaks, properties = find_peaks(
        signal_for_detection,
        height=min_height,
        distance=int(fs * 0.25),                 # minimum 250 ms between peaks
        prominence=np.std(signal_for_detection) * 0.5
    )

    # Plot detected peaks
    plt.figure(figsize=(12, 4))
    plt.plot(t, signal_for_detection, color="darkred", label="Detection signal")
    plt.plot(t[peaks], signal_for_detection[peaks], "ro", label="R-peaks")
    plt.title(f"Detected R-peaks (height = {min_height:.3f})")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.xlim(xmin, xmax)
    plt.grid(True)
    plt.legend()
    plt.show()

    satisfied = input("Are you satisfied with the detected peaks? (y/n): ").strip().lower()
    if satisfied == "y":
        break

######################################################
# Calculate RR intervals and heart rate
rr_intervals = np.diff(t[peaks])

print("********************************************************")
print("RR intervals (s):", rr_intervals)
print("********************************************************")
print("Average RR interval (s):", np.mean(rr_intervals))
print("********************************************************")
print("Heart Rate (bpm):", 60 / np.mean(rr_intervals))
print("********************************************************")
