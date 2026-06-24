# Association of Accelerometer-Derived Nocturnal Motor Signatures with Clinical Severity and Biological α-Synuclein Status in Isolated REM Sleep Behavior Disorder and Early Parkinson’s Disease
**MDS Congress 2026**

This repository contains the analytical code and statistical modeling for our research presented at the International Congress of Parkinson's Disease and Movement Disorders (MDS) 2026.

## Overview
- TBD

## Upstream Processing
The data in this repository represents the final, aggregated analytical cohort. The raw wearable accelerometry data processing and feature extraction pipelines are maintained in **[accelerometry-irbd-biofindersleep](https://github.com/aliciajcampbell/accelerometry-irbd-biofindersleep)**

## Core Kinematic Features
The nocturnal motor signatures are derived from five core metrics, classified by their aggregation level (Global vs. Local):

### 1. Whole-night movement intensity distribution (`power_skew`)
*   **What it is:** This measures the "shape" of your movement intensity across the entire night. A higher skew means the distribution of your movement power has a long tail—essentially, you have bursts of activity that differ significantly from your baseline resting state.
*   **Global:** Derived from `power_skew` to represent the overall nightly activity profile.

### 2. Variance in spatial complexity (`sp_entropy_std`)
*   **What it is:** This measures how unpredictable or "complex" your movements are in 3D space. "Entropy" is a measure of disorder; by taking the standard deviation (std), you are measuring how much that complexity fluctuates or varies.
*   **Local:** Derived from `sp_entropy_std` by aggregating the spatial predictability across all individual movement bouts.

### 3. Median duration of individual movements (`med_dur_sec`)
*   **What it is:** This is the middle value (median) of the time (in seconds) that each discrete movement bout lasts.
*   **Local:** Derived from `med_dur_sec` by calculating the median length across all individual movement bouts.

### 4. Mean initial movement magnitude (`loc_first_min_mag_mean`)
*   **What it is:** When a person starts a movement, this metric looks at the "force" or "size" (magnitude) of the very first part of that movement.
*   **Local:** Derived from `loc_first_min_mag_mean` by averaging the starting "force" across all individual movement bouts.

### 5. Peak variability within individual movements (`peaks_per_sec_iqr`)
*   **What it is:** This looks at the number of "peaks" (high-intensity points) inside a movement bout and calculates the Interquartile Range (IQR). It’s a way of saying: "How inconsistent is the intensity inside a single movement?"
*   **Local:** Derived from `peaks_per_sec_iqr` by aggregating the intensity inconsistency found across all individual movement bouts.