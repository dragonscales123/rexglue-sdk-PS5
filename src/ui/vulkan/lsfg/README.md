# src/ui/vulkan/lsfg

Lossless Scaling frame generation (LSFG) for the Vulkan presenter
(`frame_generation = lossless`, see `vulkan_presenter.cpp`, `FrameGenSelectImage`).

These are **third-party sources**, not part of the SDK's own code, and they are
under a different license from the rest of the SDK:

- **Copyright 2025 lsfg-vk** and **Copyright 2026 Eden Emulator Project**
- **GPL-3.0-or-later** (the `SPDX-License-Identifier` header is in every file).
  A build that includes them is distributed under the GPL-3.0 as a whole.
- Taken from [Swordpdf/ps5-mvfg](https://github.com/Swordpdf/ps5-mvfg)
  (`third_party/lsfg-vk`), which ported them from the Eden emulator
  (`src/video_core/renderer_vulkan/present/lsfg_*`).

Changes here: `lsfg_vk.h` includes the SDK's Vulkan headers and VMA when
`REX_LSFG` is defined, and `lsfg_dispatch.h/.cpp` (new) route the `vk*` calls
through the SDK's device function table, as the SDK builds with
`VK_NO_PROTOTYPES`. The other files are unmodified.

At run time the shaders come from the player's own **Lossless Scaling**
`Lossless.dll` (version 3.2.2.0), placed next to the executable or named by the
`lossless_dll_path` setting. Lossless Scaling is a paid app; nothing of it is
included here.
