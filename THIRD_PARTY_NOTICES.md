# Third-party notices (android-vulkan fork)

This fork is based on kenix3/libultraship at
`da6daf1a50a5e46d6641408d52227e31e85e46df` (MIT, see `LICENSE`).

## Android support patches

The first four commits on this branch apply the Android support patches
previously applied at build time by Shipwright-Android
(`libultraship-android.patch`, `libultraship-powervr.patch`,
`libultraship-android-fullscreen.patch`,
`libultraship-android-shader-cache.patch`), originating from Linkzenic's
Shipwright-Ports. Attribution: Linkzenic and contributors.

## Vulkan backend

`include/fast/backends/gfx_vulkan.h`, `src/fast/backends/gfx_vulkan.cpp`
and `src/fast/shaders/vulkan/default.shader.glsl` are adapted from the
SDL2 variant of the Vulkan backend in damiantw/PS5_Shipwright
(`ps5/patches/libultraship.patch`), which that project's `LICENSING.md`
licenses under MIT "as the projects they change". That variant derives
from KiritoDv's libultraship Vulkan backend (PR #1265) via
griches/PS5_Ghostship (Gary Riches). The GPU vertex pipeline stack of
that variant is not included; the backend implements this pin's
CPU-transform contract. No GPL-licensed platform-layer code from
PS5_Shipwright is included.

## Fetched dependencies (behind LUS_ENABLE_VULKAN)

- shaderc (google/shaderc v2024.4) — Apache-2.0.
- glslang (KhronosGroup/glslang) — BSD-3-Clause and other per-file
  licenses; see its `LICENSE.txt`.
- SPIRV-Tools (KhronosGroup/SPIRV-Tools) — Apache-2.0.
- SPIRV-Headers (KhronosGroup/SPIRV-Headers) — MIT/Khronos.
- Dear ImGui `imgui_impl_vulkan` — MIT (part of the existing ImGui
  FetchContent dependency).
- SDL2 — Zlib (existing dependency).

Full license texts ship with each fetched dependency's source tree.
