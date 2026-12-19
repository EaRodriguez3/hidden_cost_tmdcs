ANALYSIS CODE FOR -The Hidden Cost of Alloying: Disorder-Driven Transport Collapse in TMDs- FIGURE 5 (transport results)
Related publication:
""

To run download the datasets from:
https://doi.org/10.21950/3ZJWYJ

Requirements:

numpy
matplotlib
scipy
matplotlib-scalebar (https://pypi.org/project/matplotlib-scalebar/)

--------------------------------------

Explanation of the datasets

Transient scattering microscopy (TSM, or stroboSCAT) is performed on different compositions of bulk mixed chalcogenide TMDCs, MoS2xSe2(1-x). In short, a diffraction limited excitation spot creates photoexcited carriers, which in this case are dominated by excitons, and a probe tracks the change in refractive index after a certain pump-probe delay. Contrast arises from comparing the images with pump ON and pump OFF, thus a large number of images are acquired to improve SNR. For each composition a number of flakes were studied, to average out the effect of flake thickness in the results. 8000 images are taken for each delay and for each flake many scans are performed to improve SNR, in total, between 500-800k images are acquired for each flake.


Analysis pipeline

For each flake, scans are merged by averaging images after matching the center of the contrast and the contrast sign of the scans, these merged scans are used to calculate the variance of the exciton population. The merged images are cropped to improve SNR (remove edge noise effects). Three versions to calculate the variances are tested, fourier-space moments, real-space moments and azimuthal real-space moments. The first two use the full 2D image to calculate the variance by calculating the second moments of the distribution, fourier-space takes an angle-averaged Hankel transform and fits ln( I(k,t) / I(k,t_0) ) vs k^2, the slope gives the variance growth. Azimuthal profiles are also calculated from the center of the distribution to improve SNR, and the variance is calculated from the real-space moments for the profiles after mirroring. Some differences arise between the three methods, but we find that fourier-space is most robust to noise effects and gives the most consistent results between scans, so it is picked by default and used for the related publication. This method uses a similar framework as the one found in the arXiv publication by Sheehan & Tisdale, "Analysis of Transient Microscopy Data in Reciprocal Space", arXiv:2610.23756, applied for 2D images. 

To extract diffusivities, we fit the extracted variances as MSD(t) = 2Dt. The fit is only performed until 1.5 ns, before trap effects become more prevalent. For the non-fourier calculations, MSD(t) = sigma^2 (t) - sigma^2 (t=0). A Paule-Mandel average is used to compute the averaged diffusivities between datasets, to take into account differences in noise between the measurements. 

Monte-carlo simulations are also performed by Marc Meléndez. For them we use the pure phases diffusion values and extract the potential landscape using bandgaps and lattice constants. 

Usage:
Download the datasets and unpack the data folder at the same level as utils (data/)
The code automatically grabs the metadata (.json) files that are generated along with each measurement.
Run tmdcs_full.py (ready for interactive python) to get each panel from the related publication, figure 5.


--------------------------------------

Extra requirements for the tests: pandas, joblib, and the toolkit of Sheehan & Tisdale (not on pip): clone
https://github.com/tisdalelab/transient_microscopy_reciprocal_space_analysis_toolkit and make its src/python folder
importable (e.g. add its path to a .pth file in site-packages, or to PYTHONPATH).

Synthetic tests of the variance methods (tests/)

To get the results and plots simply run the python files in the test folder. In more detail, each file performs a different analysis:

1. tests/synthetic_variances.py 
Here, we test the three variance methods on synthetic data with a known variance. The scale (amplitude, pixel size, crop, noise level and its spatial correlation) is taken from the MoS2 dataset 261130. We simulate the population as a heavy-tailed spot (EK=3) at the beginning that evolves following pure diffusion, so EK decreases to 0.75 at 1.8 ns. For our simulations, we sweep different values of the delay (keeping SNR constant) and different SNRs, and values of D. For each case, we compute a differential image with random noise 20 times and extract the variance using each method. Importantly, to estimate the value of the MSD we drop values further than 5 MADs from the median for each method, negative values are also dropped. 

For these simulations we introduce a Fourier-based method different from the main publication (which is more similar to the one from Sheehan and Tisdale), here we expand the Fourier transform close to k=0 and take only k^2 and k^4 terms. There are two key results shown in figures.

1. Fourier performs more accurately for almost all SNR below 10, so it is much better in high noise scenarios.
2. However, Fourier also shows bias at extracting the values of the MSD, leading to lower variances and higher final value of D. Typical bias is between 10 and 13% lower for the extracted variances.

This bias is important and the main reason we don't use this method in the publication. However, we also tested a further expansion to the k^6 term, which for the most part removes the bias (leaving below 5% bias) at the expense of larger errors, so the method fails at low SNR (below 5).

2. tests/compare_tisdale_toolkit.py
This uses directly the toolkit of Sheehan and Tisdale, "Analysis of Transient Microscopy Data in Reciprocal Space", arXiv:2610.23756 (https://github.com/tisdalelab/transient_microscopy_reciprocal_space_analysis_toolkit). Their toolkit takes 1D profiles, so it is applied to the azimuthal average of each 2D image. We note this is also different from the publication method but equivalent and gives the same results. Here we compare the bias of their method (no bias) and ours (has bias). 

That being the case it seems that there is no reason to use our method when the currently available package by Tisdale's group shows no bias. However, we note that in their arXiv publication they note how their method can fail when we start taking into account effects that change the shape of the distribution beyond simply broadening of the signal, for example for multiple signal-inducing species or density-dependent dynamics (saturating traps, Auger recombination ...).

A more interesting comparison is shown in synthetic_variances.py, where we introduce the non-Gaussian diffusion, by using a population that tends to negative values of the kurtosis. To do this we introduce saturable traps using a similar model as our previous reports (https://doi.org/10.1021/acs.jpclett.5c03961). This case shows the limitation of the Tisdale toolkit, for multiple species the Hankel fit overestimates (+32% at 1.0 ns) the variance, as the shape of the population is no longer the initial population with a Gaussian broadening. In this case the k^4 method performs better at tracking the population spread with the simple assumption that the higher order terms are negligible, which does induce a bias on the variance which can be reduced by including the k^6 term. As it stands, for a method such as TScM which is sensitive to many species (heat, trapped carriers, free carriers, phonons ...) this extraction is more robust when analyzing complex dynamics. 

As a final word we would like to advise the community to move away from the shape-fixed analysis.

Outputs are written to data/synthetic_test/, not in the repository. 

--------------------------------------

