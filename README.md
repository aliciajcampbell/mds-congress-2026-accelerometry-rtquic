# Accelerometer-derived nocturnal motor signatures and α-synuclein status in iRBD and early PD
 
Analysis code for:
 
> **Association of Accelerometer-Derived Nocturnal Motor Signatures with α-Synuclein Status in Isolated REM Sleep Behavior Disorder and Early Parkinson's Disease**<br>
> **A.J. Campbell**, M.H. Nilsson, M. Lindh-Rengifo, K.O. Hauer, T.E. Anijärv, S. Caldera, A. Ticca, P. Parchi, M. Sommerauer, R. Smith, S. Hall, S. Palmqvist, E. Stomrud, A. Nahimi, O. Hansson, N. Mattsson-Carlgren (Lund, Sweden)<br>
> *2026 International Congress of Parkinson's Disease and Movement Disorders, International Parkinson and Movement Disorder Society (MDS), Seoul, Korea, 4-8 OCT 2026*
 
- [**Published abstract** (LBA10)](IC26-LBAs-LBA10.pdf)
- [**Presentation slide**](mdscongress26_presentation_campbell.pdf)

## Overview
 
Tests whether wrist-worn sleep accelerometry relates to clinical status, RBD symptom burden (RBDSQ) and CSF α-synuclein (α-Syn) status in probable iRBD, early PD and healthy controls from the Swedish [BioFINDER Sleep Study](https://biofinder.se/sleep/).
 
`motor_signature_analysis_MDS.py` aggregates motor features across nights, runs the analyses (comparisons, correlations, LASSO + logistic regression with LOOCV) and produces the abstract and presentation figures. Statistical outputs are written to `results/`.
 
## Data
 
Data are not included because they contain participant-level clinical data from the BioFINDER study. Requests can be made through the [BioFINDER Study](https://biofinder.se).
 
Accelerometry data were processed with **ActiTect** ([REPO](https://github.com/bozeklab/actitect); [Bertram et al., 2026](https://doi.org/10.1038/s41746-026-02738-8)).
 
## Motor features
 
One representative feature was chosen from each of the five RBD-related feature groups identified in [Bertram et al., 2026](https://doi.org/10.1038/s41746-026-02738-8). All are night-level summaries across movement bouts, averaged over nights. Definitions and interpretations are summarised from [Bertram et al., 2026](https://doi.org/10.1038/s41746-026-02738-8).
 
| Variable | Label | Label (abstract version) | Feature group |
|---|---|---|---|
| `power_skew` | Power skew | Movement intensity distribution | Movement intensity and variability |
| `loc_first_min_mag_mean` | Mean autocorrelation lag | Rhythmic consistency of movement | Temporal patterns and rhythmicity |
| `peaks_per_sec_iqr` | Peaks per second (IQR) | Peak frequency variability | Peak and event structure |
| `med_dur_sec` | Median duration (s) | Median bout duration | Activity bout durations |
| `sp_entropy_std` | Spectral entropy (SD) | Spectral complexity variance | Spectral domain and complexity |
 
**Power skew** (`power_skew`)<br>
Skewness of activity bout power across the night. Higher values indicate a positive skew driven by occasional high-intensity bursts of movement.
 
**Mean autocorrelation lag** (`loc_first_min_mag_mean`)<br>
Average location (lag) of the first minimum in the autocorrelation of the acceleration magnitude, reflecting the rhythmic consistency of movement. Lower values indicate less homogeneous movement patterns and more irregular rhythmicity.
 
**Peaks per second (IQR)** (`peaks_per_sec_iqr`)<br>
Interquartile range of the number of peaks per second within activity bouts across the night. Higher values suggest more irregular and fragmented movement.
 
**Median duration (s)** (`med_dur_sec`)<br>
Median duration of movement bouts within a night, in seconds. Lower values indicate more burst-like movement patterns.
 
**Spectral entropy (SD)** (`sp_entropy_std`)<br>
Standard deviation of spectral entropy across the night, characterising the variability of the signal's frequency content and complexity. Higher values indicate a broader range of movement frequencies, from slower, controlled actions to faster, jerky movements.
 
## Notes
 
- The code reproduces all statistics in the published abstract and presentation. Feature labels have been updated for clarity (see table above).
- The abstract describes power skew as a global feature; it is a local feature like the other four.
- Two of the abstract's feature descriptions (Figure 1A) are simplified: *spectral complexity variance* is the SD of spectral entropy, not the variance of movement frequencies, and *peak frequency variability* is the dispersion of peak rate (peaks per second) across bouts, not within bouts. See above for more accurate definitions.
- All differences from the published abstract figures are documented with `# NOTE:` comments in `motor_signature_analysis_MDS.py`.