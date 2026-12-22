# Components: formulas and references

One section per file, in the order in which an image passes through them. The main symbols:

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---|
| $I$ | simulated image | $P$ | PSF |
| $a$ | simulation pixel size (length) | $g$ | gain, electrons per image unit |
| $\theta$ | telescope pixel scale (angle) | $k$ | noise correlation kernel |
| $D_A, D_L$ | angular diameter and luminosity distance | $B$ | sky patch |
| $\mathrm{ZP}$ | AB zero point of the image counts | $K$ | PSF matching kernel |
| $C$ | calibrated image, flux per simulation pixel | $M$ | noiseless mock, after PSF and crop |
| $N$ | mock with photon noise | $F$ | finished mock, with sky |

The whole chain, with $R_z$ the rebinning at redshift $z$:

$$M = \mathrm{crop}\left[P * R_z(C)\right], \qquad F = M + k * \frac{\mathrm{Poisson}(gM) - gM}{g} + B$$

## `calibration.py`: units

$$C = I a^2 \cdot 10^{-0.4\,\mathrm{DM}(z)} (1+z) \cdot 10^{0.4\,\mathrm{ZP}}, \qquad \mathrm{DM}(z) = 5 \log_{10}\frac{D_L(z)}{10\,\mathrm{pc}}$$

This is for an image in absolute maggies per area. The three factors are three functions
(`surface_brightness_to_flux`, `absolute_to_apparent`, `maggies_to_counts`), so you can start at the one that fits your data.
The result has magnitude $m = \mathrm{ZP} - 2.5\log_{10}\sum C$ (`counts_to_magnitude`).

**Which absolute flux?** The one in the redshifted band: the rest-frame light at $(1+z)\nu_o$, which is what lands in the
filter. Ordinary rest-frame absolute magnitudes still need a K-correction.

The factor $(1+z)$ belongs to flux per unit frequency (Hogg et al. 2002, Eq. 6):

$$f_\nu(\nu_o) = (1+z)\,\frac{L_\nu(\nu_e)}{4\pi D_L^2}, \qquad \nu_e = (1+z)\,\nu_o$$

Surface-brightness dimming needs no extra term. A simulation pixel covers the solid angle $a^2/D_A^2$, and with
$D_L = (1+z)^2 D_A$ the counts per solid angle fall as $(1+z)^{-3}$.

*References:* Oke & Gunn 1983 (AB magnitudes); Hogg 1999 (distances); Hogg et al. 2002.

## `geometry.py`: pixels

A telescope pixel covers the proper length $\ell(z) = \theta D_A(z)$, so $n$ simulation pixels become

$$n' = \max\left(1, \mathrm{round}(n a / \ell)\right)$$

telescope pixels. `rebin` computes them by exact area weighting. With $w_{ij}$ the fraction of output pixel $i$ covered by
input pixel $j$ along one axis:

$$R = W_y\, I\, W_x^T, \qquad \sum_j w_{ij} = 1$$

This keeps the mean (`"surface_brightness"`). Multiplied by $n_y n_x / n'_y n'_x$ it keeps the sum (`"flux"`). Interpolation
would skip pixels when an image shrinks by a large factor. Because $n'$ is a whole number, the pixel scale is off by at most
half a pixel over the width of the frame. `crop_or_pad` cuts or zero-pads and never resamples. The central
pixel `n // 2` always lands on the central pixel of the output, so bands whose PSF stamps differ in size stay aligned.

*References:* Hogg 1999; Fruchter & Hook 2002 (drizzle, the same idea).

## `psf.py`: blurring

$$(I * P)_{xy} = \sum_{uv} I_{x-u,\,y-v}\, P_{uv}, \qquad \sum_{uv} P_{uv} = 1$$

`convolve` treats every channel separately. `boundary` says what happens at the edge of the image: `"full"` lets the image
grow so that no light is lost (used for the PSF), `"reflect"` mirrors the image (used for PSF matching, where the sky goes on
beyond the frame), `"zero"` loses the light spread over the edge.

`psf_size` is the FWHM of the Gaussian with the same noise-equivalent area:

$$A = \theta^2\,\frac{(\sum P)^2}{\sum P^2}, \qquad \mathrm{FWHM} = 2\sqrt{2 \ln 2}\,\sqrt{A / 4\pi}$$

It uses the whole stamp, so it includes the wings and is not limited to whole pixels.

*Reference:* King 1983 (noise-equivalent area).

## `noise.py`: photon noise

$$N = M + k * n, \qquad n = \frac{\mathrm{Poisson}(\lambda) - \lambda}{g}, \qquad \lambda = g \max(M, 0), \qquad \mathrm{Var}(n) = \frac{M}{g}$$

This is the noise of the galaxy's own photons. Nothing is clipped, because removing negative noise would make faint pixels
too bright on average.

Resampling and stacking spread each photon over several pixels, so the noise of a mosaic is smooth. The kernel $k$
reproduces that. Its normalisation decides which variance is kept:

| `kernel_norm` | Condition | Variance per pixel | Variance of the flux $f$ in a large aperture |
|---|---|---|---|
| `"aperture"` (default) | $\sum k = 1$ | $(M/g)\sum k^2$ | $f/g$ |
| `"variance"` | $\sum k^2 = 1$ | $M/g$ | $(f/g)(\sum k)^2$ |

This holds where $M$ changes little over the size of the kernel. Resampling conserves flux, so `"aperture"` describes a mosaic. It is also the right choice if the gain was measured from
aperture fluxes.

*References:* Casertano et al. 2000, appendix; Fruchter & Hook 2002.

## `noise_estimation.py`: the noise kernel

White noise convolved with $k$ has the power spectrum $|\hat k|^2$. The kernel that reproduces the sky's spectrum is therefore

$$k = \mathcal{F}^{-1}\left[\sqrt{S}\right], \qquad S = \left\langle \left|\mathcal{F}[\mathrm{sky}]\right|^2 \right\rangle$$

(`power_spectrum_kernel`). `estimate_correlation_kernel` uses only the shortest lags. It gives a smaller kernel, but misses
correlation over more pixels. `aperture_variance_ratio` tests a kernel against the sky:

$$V(D) = \frac{\mathrm{Var}\left(\sum_{\mathrm{aperture}} n\right)}{N_{\mathrm{pix}}\,\mathrm{Var}(n)} \;\to\; \frac{(\sum k)^2}{\sum k^2} \quad \text{for large } D$$

It is 1 for independent pixels. The curves of the sky and of white noise convolved with the kernel should agree.

**Use a lot of sky:** several hundred pixels on a side, or many patches. With the `"aperture"` normalisation the noise level
depends on the sum of the kernel, which comes from the largest scales. For a 25-pixel kernel, one 128 x 128 patch can put the
noise variance wrong by a factor of 2. `power_spectrum_kernel` warns if there is too little.

*Reference:* Casertano et al. 2000, appendix (noise against aperture size in resampled images).

## `background.py`: the sky

$$F = N + B$$

A cutout of real sky brings read-out noise, sky noise, faint sources and artefacts without a model for any of them.
`rescale_noise` scales a patch to a given noise level, $B' = B\,\sigma/\sigma_B$. It is only meant for images in display units.

**For training a network, do not use only the emptiest patches.** Bottrell et al. (2019) classified mergers in realistic images.
Networks trained with realistic noise and PSF, but without unrelated sources in the field, reached 56% and took most galaxies
for pairs. Networks trained on images inserted into real fields reached 87%. Random positions on the sky contain such
sources; carefully selected empty ones do not. Only the sky used to measure the noise *kernel* has to be free of sources.

*Reference:* Bottrell et al. 2019, Sect. 3.1.4.

## `matching.py`: one PSF for all bands

The kernel that turns a source PSF $s$ into a target PSF $t$, from a Wiener filter with regularisation $\mu$ (pypher):

$$\hat K = \hat t\,\frac{\hat s^*}{|\hat s|^2 + \mu |\hat d|^2} \quad\Rightarrow\quad \hat s \hat K = \hat t\,\frac{|\hat s|^2}{|\hat s|^2 + \mu |\hat d|^2}$$

where $\hat d$ is the transform of the Laplacian. The second equation shows what the regularisation costs: small scales are
damped, so the matched PSF is slightly broader than the target. A smaller $\mu$ helps, but makes the kernel oscillate and
amplifies noise. The mismatch is reported as

$$r = \frac{\max |s * K - t|}{\max t}$$

Both PSFs are first scaled to unit sum, so matching keeps the flux. `normalise=False` uses them as given, which is only right
for real images with PSF stamps that hold the enclosed fraction of the flux.

`match_psfs` uses the broadest PSF as the target and leaves that band untouched. It warns if $r > 5\%$. If the PSFs have
similar widths but different shapes, none of them may be a good target. A Gaussian slightly broader than all of them, given as
`target=gaussian_psf(...)`, can then be matched much better, at a small cost in resolution.

*References:* Boucaud et al. 2016 (pypher); Aniano et al. 2011 (window functions, `method="photutils"`; the window has a fixed
width, not tuned to your PSFs, so prefer pypher or check the residual).

## `pipeline.py` and `observe.py`: putting it together

`observe` builds the chain above from a `Simulation` and an `Observation`; without a gain or a sky patch those steps are left
out. The order follows the light: optics (PSF), then detection (photon noise), then the sky patch, which has its own noise.
All steps work in float64, and the result is float32.

Random numbers come from `rng`: a seed, a `numpy.random.Generator`, or a legacy `RandomState`. NumPy's global state is never
used, so the same seed gives the same mock.

## References

- Aniano, G., Draine, B. T., Gordon, K. D., & Sandstrom, K. 2011, PASP, 123, 1218, [arXiv:1106.5065](https://arxiv.org/abs/1106.5065)
- Bottrell, C., et al. 2019, MNRAS, 490, 5390, [arXiv:1910.07031](https://arxiv.org/abs/1910.07031)
- Boucaud, A., et al. 2016, A&A, 596, A63, [arXiv:1609.02006](https://arxiv.org/abs/1609.02006)
- Casertano, S., et al. 2000, AJ, 120, 2747, [arXiv:astro-ph/0010245](https://arxiv.org/abs/astro-ph/0010245)
- Fruchter, A. S., & Hook, R. N. 2002, PASP, 114, 144, [arXiv:astro-ph/9808087](https://arxiv.org/abs/astro-ph/9808087)
- Hogg, D. W. 1999, [arXiv:astro-ph/9905116](https://arxiv.org/abs/astro-ph/9905116)
- Hogg, D. W., et al. 2002, [arXiv:astro-ph/0210394](https://arxiv.org/abs/astro-ph/0210394)
- King, I. R. 1983, PASP, 95, 163
- Oke, J. B., & Gunn, J. E. 1983, ApJ, 266, 713
