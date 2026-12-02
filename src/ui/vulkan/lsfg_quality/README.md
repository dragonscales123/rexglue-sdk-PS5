# src/ui/vulkan/lsfg_quality

LSFG 3.1's **quality** shader set for frame generation
(`frame_generation = lossless_quality`): four channels through the alpha, beta,
gamma and delta passes where the performance set in `../lsfg` keeps two. Less
ghosting and shimmer around moving things, for more GPU time.

These are the sources of `../lsfg` (GPL-3.0-or-later; lsfg-vk and the Eden
Emulator Project, see `../lsfg/README.md` and `../lsfg/LICENSE`) with
[Swordpdf/ps5-mvfg](https://github.com/Swordpdf/ps5-mvfg)'s quality patch
applied (`native/m3b3/patch_lsfg_quality.py`, v0.7): its `lsfg_quality/`
alpha, gamma and delta passes replace ours, `LsfgImageHistory` is four wide,
beta samples twelve images, and the shader ids read from Lossless.dll are the
quality set's (257..279, plus 255 and 256).

They are built with `-Dlsfg=lsfg_quality`, so both sets link into one binary;
`lsfg_rex_quality.cpp` exposes this one through `../lsfg/lsfg_rex.h`.
