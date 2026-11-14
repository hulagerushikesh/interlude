# U2 reading list (draft, ahead of the unit)

Checked on 14 November 2026: both PDFs were downloaded and the parts below were opened.

1. Calvin Luo, *Understanding Diffusion Models: A Unified Perspective* (2022). Free: https://arxiv.org/pdf/2208.11970
   - Page 7, the three assumptions of a "Variational Diffusion Model", up to eq. (33). The noising step is eq. (31).
   - Page 11, eqs. (61) to (70): many noising steps collapse into one. This is the core of U2.
   - Skip pages 2 to 6 and the ELBO derivations for now; they belong to a different way of training these models.

2. Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*, section 6.4.4, Sums and Transformations of Random Variables (p. 193; PDF page 199). Why the variances of independent pieces add.

Luo uses discrete steps and writes ᾱ_t; this project uses continuous time and writes a_t and s_t. The two match with a_t = √ᾱ_t and s_t = √(1 − ᾱ_t).
