ANALYSIS CODE FOR -The Hidden Cost of Alloying: Disorder-Driven Transport Collapse in TMDs- FIGURE 5 (transport results)
Related publication:
""

To run download the datasets from:
""

Requirements:

numpy
matplotlib
scipy
matplotlib-scalebar (https://pypi.org/project/matplotlib-scalebar/)

--------------------------------------

Explanation of the datasets

Transient scattering microscopy (TSM, or stroboSCAT) is performed on different compositions of bulk mixed chalcogenide TMDCs, MoS2xSe2(1-x). In short, a diffraction limited excitation spot creates photoexcited carriers, which in this case are dominated by excitons, and a probe tracks the change in refractive index after a certain pump-probe delay. Contrast arises from comparing the images with pump ON and pump OFF, thus a large number of images are acquired to improve SNR. For each composition a number of flakes were studied, to average out the effect of flake thickness in the results. 8000 images are taken for each delay and for each flake many scans are performed to improve SNR, in total, between 500-800k images are acquired for each flake.


Analysis pipeline

For each flake, scans are merged by averaging images after matching the center of the contrast and the contrast sign of the scans, these merged scans are used to calculate the variance of the exciton population. The merged images are cropped to improve SNR (remove edge noise effects). Three versions to calculate the variances are tested, fourier-space momenta, real-space momenta and azimuthal real-space momenta. The first two use the full 2D image to calculate the variance by calculating the second momenta of the distribution, fourier-space takes and angle-averaged Hankel transform and fits ln( I(k,t) / I(k,t_0) ) vs k^2, the slope gives the variance growth. Azimuthal profiles are also calculated from the center of the distribution to improve SNR, and the variance is calculated from the real-space momenta for the profiles after mirroring. Some differences arise between the three methods, but we find that fourier-space is most robust to noise effects and gives the most consistent results between scans, so it is picked by default and used for the related publication. 

To extract diffusivities, we fit the extracted variances as MSD(t) = 2Dt. The fit is only performed until 1.5 ns, before trap effects become more prevalent. For the non-fourier calculations, MSD(t) = sigma^2 (t) - sigma^2 (t=0). A Paule-Mandel average is used to compute the averaged diffusivities between datasets, to take into account differences in noise between the measurements. 

Monte-carlo simulations are also performed by Marc Meléndez. For them we use the pure phases diffusion values and extract the potential landscape using bandgaps and lattice constants. 

Usage:
Download the datasets and unpack the data folder at the same level as utils.
The code automatically grabs the metadata (.json) files that are generated along with each measurement.
Run tmdcs_full.py (ready for interactive python) to get each panel from the related publication, figure 5.


--------------------------------------

Synthetic tests of the variance methods (tests/)

tests/synthetic_variances.py (# %% cells, interactive python) tests the three variance methods on synthetic data with a known variance. The scale (amplitude, pixel size, crop, noise level and its spatial correlation) is taken from the MoS2 dataset 261130. Two signals are simulated: pure diffusion of a heavy-tailed spot (excess kurtosis 3 -> 0.75 at 1.8 ns, D = 1 cm2/s) and a trap-limited case (Gaussian and diffusive until 1 ns, then slower spreading and a flattening profile). Every point is averaged over 20 noise realisations, and estimates that are invalid or further than 5 MADs from the median are removed. Model and sweeps: utils/utils_synthetic_variances.py. In these tests the Fourier method is get_fourier_cumulants (utils/strobe_eval_v3.py): a per-delay fit of ln I(k) up to k^4 (optional k^6).

Outputs (data/synthetic_test/, not tracked): the chapter figure fig_variance_methods (a: synthetic images, b: variance vs delay, c: relative error vs SNR, d: Fourier bias with k^4 vs k^6, e: trap-limited case, Fourier vs the Hankel fit of Sheehan & Tisdale), the same panels as separate files, extra_* figures and the CSVs of every run. Set the RERUN flags in cell 1 to repeat the sweeps (~15 min on 20 cores).

tests/compare_tisdale_toolkit.py compares our methods with the toolkit of Sheehan & Tisdale, "Analysis of Transient Microscopy Data in Reciprocal Space", arXiv:2610.23756 (https://github.com/tisdalelab/transient_microscopy_reciprocal_space_analysis_toolkit). Their toolkit takes 1D profiles, so it is applied to the azimuthal average of each 2D image. It must be importable (e.g. a .pth file pointing to its src/python folder); panel e also uses it.

Extra requirements for the tests: pandas, joblib.


--------------------------------------

