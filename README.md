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

<<<<<<< HEAD
The code automatically grabs the metadata (.json) files that are generated along with the measurement.

Usage:

To run, use the tmdcs_full.py file. 
=======
Usage:
Download the datasets and unpack the data folder at the same level as utils.
The code automatically grabs the metadata (.json) files that are generated along with each measurement.
Run tmdcs_full.py (ready for interactive python) to get each panel from the related publication, figure 5.
>>>>>>> 78a8081fd7d3bb0f43dceb9f8148a6aa8f19f9aa

Requirements:
numpy
matplotlib
scipy
matplotlib-scalebar (https://pypi.org/project/matplotlib-scalebar/)

