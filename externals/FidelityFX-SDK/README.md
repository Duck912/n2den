# FidelityFX SDK (subset)

The FSR 3.1 upscaler's and frame generation's GPU code from AMD's FidelityFX SDK. The upscaler is
used in place of a game's DLSS
evaluation (`src/video_core/renderer_vulkan/vk_fsr3_upscaler.cpp`).

- Source: https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, tag `v1.1.4`
  (commit `c6efa6bf7f2027b3ec94f28578bb5965eabb9e55`), FSR 3.1.4 upscaler.
- Licence: MIT, `LICENSE.txt` (the SDK's `sdk/LICENSE.txt`).
- `include/FidelityFX/gpu/`: from `sdk/include/FidelityFX/gpu/` (the core headers, `fsr3upscaler/`
  without the HLSL callbacks and the debug view, `spd/ffx_spd.h`, `fsr1/ffx_fsr1.h`).
- `shaders/fsr3upscaler/`: the Vulkan pass files from `sdk/src/backends/vk/shaders/fsr3upscaler/`
  (the eight upscaling passes; not the autogen-reactive or debug-view pass).

FSR 3.1 frame generation (the same tag and commit), used by the NVN-HLE sink's frame generation
(`src/video_core/renderer_vulkan/nvn/nvn_fsr3_fi.cpp`):

- `include/FidelityFX/gpu/frameinterpolation/` and `include/FidelityFX/gpu/opticalflow/`: from
  `sdk/include/FidelityFX/gpu/` (complete folders, including the HLSL callbacks, the debug view
  header and the SDK's `CMakeCompile*Shaders.txt`, which are not used).
- `shaders/frameinterpolation/` and `shaders/opticalflow/`: the Vulkan pass files from
  `sdk/src/backends/vk/shaders/` (the ten frame interpolation passes and the debug-view pass, which
  is not compiled; the seven optical flow passes).

The files are unmodified. They are compiled to SPIR-V by `src/video_core/host_shaders`; no
prebuilt binary or AMD tool from the SDK is used.
