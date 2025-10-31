# Surface weather analysis with Gaussian processes

Code repository for the paper "Zanetta, F., D. Nerini, M. Buzzi, and H. Moss, 2025: Efficient modeling of sub-kilometer surface wind with Gaussian processes and neural networks. Artif. Intell. Earth Syst., https://doi.org/10.1175/AIES-D-24-0047.1, in press."

## Summary
We model surface wind gusts at sub-kilometer resolution using a hybrid of Gaussian processes and neural networks. The method integrates NWP outputs, topography, and in-situ measurements to produce accurate and calibrated probabilistic forecasts. By modeling multivariate covariance rather than only univariate distributions, it optimally assimilates station observations while also allowing to sample spatially realistic realizations. Scalable techniques such as random Fourier features and pathwise conditioning enable efficient computation and realistic fields generation for very large datasets. The technique can be extended to other surface variables.

## Example realizations
Sampling 51 of these realizations of the posterior distribution (conditioned on observed wind from stations), with 7.2 millions points each at 250 meters resolution, takes roughly 7 seconds on a single NVIDIA A-100 GPU. Thanks to RFF and pathwise conditioning, this can be theoretically scaled to any number of points, or even done in a loop over patches of the size that fits in memory.

<p align="center">
  <img src="./case_studies/mathis_20230221/realizations.png" alt="realizations" width="90%"/>
</p>

## Posterior mean example
<p align="center">
  <img src="./case_studies/mathis_20230221/anim_mean.gif" alt="mean" width="90%"/>
</p>