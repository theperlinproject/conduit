# Native NVIDIA frame generation integration

The Streamline backend exposes native DLSS Frame Generation, hardware-dependent
multi-frame generation, automatic performance backoff, dynamic MFG (when the
SDK reports support), and Reflex. This is an engine-facing contract, not an
implementation of the engine's motion-vector pass. Native FG is currently
restricted to desktop D3D12/SDR. The Vulkan FG path is deliberately not exposed
until its feature-chain and queue synchronization are verified. The portable
renderer must continue to work with the vendor runtime absent.

## Required host lifecycle

1. Build Windows x64 with `CONDUIT_D3D12=ON` and `CONDUIT_STREAMLINE=ON`.
   Install compatible, signed NVIDIA production libraries according to the SDK
   distribution terms. Conduit does not ship those libraries in its source.
   Set the host's application ID and an explicit trusted `modules_path`.
2. Call `vendor::session::begin(api::d3d12, request, hooks, &log)` **before**
   creating an instance/device. Request FG and Reflex. Pass returned hooks to
   instance and device creation. Call `attach(device)` and check `caps()`.
   If attachment fails, destroy interposed objects before unloading the session,
   and recreate the regular non-interposed renderer.
3. Create the presentation chain with `swapchain_desc.external_frame_pacing`
   enabled. Confirm `vendor_interposed()` and `external_frame_pacing()`.
   `frame_generator::configure_for_swapchain` validates the chain, extent,
   image count and VSync. On explicit enable/disable recreate the swapchain
   following NVIDIA's plugin load/unload procedure; the current API does not
   automate that procedure. Do not enable on arbitrary secondary swapchains.
4. Before simulation/input sampling, begin a new real-frame token and call
   Reflex sleep, then mark simulation start/end, render submit start/end and
   present start/end at their actual boundaries. Do not sleep after reading
   input and do not run a separate portable frame-generation pacer in this mode.
5. Produce frame-matched resources on the presenting graphics queue. Supply
   depth and **dense current-to-previous motion** (terrain, independently moving
   objects, skinned meshes, animated geometry), not an estimated camera-only
   flow field. Supply pre-HUD scene color at output resolution plus either a
   single-channel UI alpha buffer or premultiplied UI RGBA. Mask unsupported
   pixels using the declared invalid motion value. Use unjittered transforms and
   supply the jitter/scale metadata correctly. `dense_motion` must only be true
   when the engine really meets this contract.
6. Transition those textures to shader-readable states, tag them once using the
   active real-frame token on a graphics command list, submit, and leave them
   unchanged until present has consumed them. The SDK uses the presenting queue
   for input synchronization; other queues require explicit completion fences.
7. Call `prepare_present()` immediately before every present, even for menus.
   If false, do not present using that FG chain. If tagging fails or a token is
   unavailable, FG is suspended; if suspend itself fails, rebuild the normal
   chain. Call `state()` once after each real present. SDK counts are actual
   presentations since the last query, not the requested multiplier. In auto
   mode a generated frame may be dropped. Cache that result for overlays.
8. For resize, minimize, menus, camera cuts, device loss, and incompatible
   shaders, suspend first and reset history on re-entry. Drain work, release
   resources and recreate the presentation chain on mode changes. Release feature
   objects and call `shutdown()` while the device still exists; keep the
   session DLL loaded until the interposed chain/device/instance are destroyed.

## Validation

`vendor_test` uses the Null backend and mock swapchains to validate the resource
and presentation contracts with no GPU SDK. This does not validate GPU motion
vectors, NVIDIA runtime ABI, visual quality, or frame pacing. Run the pinned
Streamline SDK's DLSS-G debug visualization and Reflex checklists on supported
Windows RTX hardware before shipping. Test fast camera motion, moving entities,
transparent and animated geometry, menu transitions, held items, resolution
changes, VSync, refresh-rate changes, and actual display frame times.

Reference: https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_G.md
