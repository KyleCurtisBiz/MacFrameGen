# MacFrameGen

**GTA 6 at 60 fps (or 120 fps) on a Mac, from a 30 fps console, with a $25 capture card.**

https://github.com/user-attachments/assets/30caf645-6268-4b8b-a764-bce7f4133b9e

*Left: what the console sends. Right: the same footage with a generated frame between each pair, slowed to half
speed so the difference is easy to see. The right side was made from a recording with the offline tool in
[Research](Research) from the original baseline build. It is not a screen capture of the app running live.*

GTA 6 runs at 30 fps on console. On Windows there is a growing pile of tools that use NVIDIA and AMD hardware to
smooth it out. If you own an Apple Silicon MacBook Pro, you already have a fast GPU, neural accelerators, and an
XDR display sitting on your desk.

MacFrameGen is low-latency frame generation, neural 4K upscaling, and XDR HDR enhancement for a console plugged
into a Mac through a USB capture card. Plug your console into a capture card, plug the card into your Mac, and
the app turns a 30 fps console signal into smooth 60 fps or 120 fps output in real time:

- **Pure-Metal frame generation:** custom GPU optical flow + Z-buffered mesh warping + HUD protection (`1.6 to 1.9 ms`
  per frame at 1080p), in both smooth bidirectional interpolation (`60 fps` / `120 fps`) and zero-hold-back
  prediction (`60 fps` / `120 fps`) modes. Apple's built-in `VTLowLatencyFrameInterpolation` is also included for
  direct A/B comparison.
- **Full 4:2:2 color + Neural 4K upscaling:** reads native uncompressed `yuvs` (YUY2) straight off the card,
  preserves full `4:2:2` chroma end to end, and upscales luma to 4K in real time with the MIT-licensed
  `ArtCNN_C4F16` neural network via `MPSGraph`, paired with luma-preserving AMD RCAS sharpening (no colored text
  fringing) and neural-luma-guided chroma edge snapping. Apple MetalFX Spatial is also selectable for lower GPU
  cost.
- **16-bit Apple XDR HDR boost:** renders into a 16-bit linear floating-point `CAMetalLayer` with filmic contrast,
  skin-safe vibrance, gated gradient debanding, and automatic mini-LED EDR headroom on MacBook Pro XDR displays
  (automatically clamps to standard SDR on regular monitors).
- **Zero drivers, zero kernel extensions, zero private APIs, zero network calls.** Public Apple frameworks only.
- Works with any 30 fps console game, not only GTA 6. That is just the one it was built for.

> Not affiliated with Rockstar Games, Apple, Microsoft or Sony. This is a hobby project.

## What it does, measured

Everything below was measured live on one setup: a MacBook Pro (M5 Pro, 14-inch Liquid Retina XDR), macOS 27, an
Xbox Series S running GTA 6 at 30 fps, and a $25 MacroSilicon MS2131 USB 3 capture card sending uncompressed
1080p at 60 Hz (`yuvs`) on `open-ms2130` firmware (~17 ms card delay). Nothing here is a claim about other
hardware.

| | Pure Metal + Neural 4K + XDR (default) | Pure Metal + MetalFX + Sharp | Original Apple VT baseline |
|---|---|---|---|
| Output frame rate | 60 fps (or 120 fps) from 30 real | 60 fps (or 120 fps) from 30 real | 60 fps from 30 real |
| App-side GPU frame pacing | +/-0.1 to 0.5 ms around 16.7 ms, 0 late | +/-0.1 to 0.4 ms, 0 late | +/-1.5 to 2.0 ms on-screen |
| Time to generate one frame | 1.6 to 1.9 ms (GPU) | 1.6 to 1.9 ms (GPU) | 9 ms |
| Upscale + finish (to 3024x1702) | 4.2 to 4.4 ms (`ArtCNN` + RCAS + XDR) | ~0.6 ms (`MetalFX` + RCAS + XDR) | 3 to 5 ms (`MetalFX`) |
| Card timestamp to display handoff | 39.5 to 40.2 ms (17 ms card arrive) | ~36.0 ms (17 ms card arrive) | 49 ms (19 ms card arrive) |
| Delay added over raw passthrough | ~18.5 ms (`metal60`) / ~1.8 ms (`predict`) | ~18.5 ms (`metal60`) / ~1.8 ms (`predict`) | ~30 ms |
| CPU core spin loop | None (uses GPU warmer instead) | None (uses GPU warmer instead) | 70 to 79% of one CPU core |

Original baseline measurements and on-screen probe methodology from the initial Apple VideoToolbox build are in
[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

**About input delay:**
- **Smooth 60 fps / 120 fps (`metal60` / `metal120`, default):** bidirectional interpolation has to wait for the
  next real frame, which adds half a 30 fps frame (~16.7 ms) plus ~1.8 ms of GPU work. With a low-latency capture
  card, total card-to-display delay sits around 36 to 40 ms depending on upscaler. In third-person and open-world
  30 fps games, the smoothness and visual accuracy make this the best all-around mode.
- **Predict 60 fps / 120 fps (`predict` / `predict120`):** zero hold-back delay (shows every real frame
  immediately and extrapolates forward in ~1.8 ms), bringing card-to-display delay down near ~22 ms. The trade-off
  is occasional brief overshoot or twitching when fast camera turns stop suddenly.
- Full button-to-screen delay (controller wireless + console render + capture + display scanout) has not been
  filmed at 240 fps yet.

## What you need

- A Mac with Apple silicon running **macOS 26 or later**.
- A **USB capture card** that offers **1080p at 60 fps, uncompressed** (`yuvs` / YUY2 or `420v`). Many cheap USB 3
  cards do. Cards that only offer 60 fps as compressed video (MJPEG) will work but add delay and lose sharpness.
- An HDMI cable from the console to the card.
- Xcode's command-line tools, to build the app: `xcode-select --install`.

This was built for one setup and has only been run on that setup. See [What has been tested](#what-has-been-tested).

## Set up

1. **Console:** set video output to 1080p at 60 Hz (or 120 Hz if your card supports it). On a PlayStation, also
   turn off HDCP in the HDMI settings, or the card will show a black picture. (PlayStation is untested here.)
2. **Cables:** console HDMI out -> capture card HDMI in -> card's USB plug into the Mac. Use a USB 3 port or hub.
3. **Build and install:**

   ```bash
   git clone https://github.com/KyleCurtisBiz/MacFrameGen && cd MacFrameGen
   scripts/build-app.sh --install
   ```

4. Open **MacFrameGen** from Applications. Allow Camera (that is how macOS classes a capture card) and
   Microphone (the card's sound) when asked. The picture starts by itself.
5. Press **F** for full screen. On a 16:10 MacBook Pro screen, press **Z** if you prefer filling the screen edge
   to edge instead of 16:9 black bars.

To play on an external monitor, connect the monitor to the Mac and move the window there. The capture card does
not need an HDMI pass-through port.

If macOS asks for the permissions again after every rebuild, see the signing note at the top of
[scripts/build-app.sh](scripts/build-app.sh).

## Controls

Plain keys while the window is in front. Every option is also in the **Controls** menu and remembered across
launches.

| Key | What it does |
|---|---|
| **G** | Frame generation on or off. The quickest way to see the difference. |
| **M** | Cycle frame generation mode: `Smooth 60 fps (Metal Interp)`, `Smooth 120 fps (Metal Interp)`, `Predict 60 fps (Zero Lag)`, `Predict 120 fps (Zero Lag)`, `Interpolate 60 fps (Apple)`. |
| **U** | Cycle upscaler: `Neural 4K + Sharp (ArtCNN + RCAS)`, `Neural 4K Natural (ArtCNN)`, `MetalFX + Sharp (Fast)`, `Apple MetalFX (Classic)`, `Off (Catmull-Rom)`. |
| **H** | Cycle XDR HDR + filmic tone boost: `Balanced`, `Vivid`, `Off (Standard SDR)`. |
| **Z** | Toggle screen fit: `Normal (16:9)` or `Stretch to Fill (16:10)`. |
| **A** | Sound on or off. |
| **S** | Show or hide the corner frame rate display. |
| **F** | Full screen. |

Pick a different capture device in the **Source** menu.

### The corner display

A small counter in the top-left reads `30 -> 60 fps` (or `30 -> 120 fps`): the real frames the console is sending
each second, then the frames reaching the display. With frame generation off it is a single number. Press **S** to
hide it.

### Advanced menu

Nothing here is needed to play. It is for hardware tuning, power saving, and diagnostics.

- **Tune MS213x Card for Low Latency:** on by default. If a MacroSilicon MS2130, MS2131, or MS2130S capture card
  (`345f:213x`) is connected, sends volatile runtime settings over its vendor USB HID interface (`0xFF00`) after
  streaming starts, and restores defaults when stopped:
  - On `open-ms2130` firmware: enables genlocked low-latency mode (~16.6 ms).
  - On stock MS213x firmware: switches SDRAM to single-buffer mode (~17 ms less lag) and bypasses the card's
    built-in artificial sharpening and range lift.
  - This only touches volatile RAM settings, never writes to SPI flash or firmware, and unplugging the card always
    restores factory defaults. Turn it off here if you do not want the app sending HID settings to your card.
- **Fast GPU Mode (keeps GPU awake):** on by default. Runs a tiny periodic GPU warmer so GPU clocks do not drop
  between frames, without pegging a CPU core. Turn off to save battery power at the cost of a few milliseconds of
  extra frame time.
- **Even Frame Pacing (Interpolation mode):** on by default for Apple Interpolation mode (`interp`). Off shows
  each generated frame the moment it is ready, which is quicker and less smooth.
- **Show Detailed Numbers:** shows the same one-second metrics line written to
  `~/Library/Logs/MacFrameGen/macframegen.log`:

  ```
  1920x1080  [metal60]  real 30  gen 30  shown 60 fps  spacing +/-0.1 ms  gaps>25ms 0  late 0  arrive 17 ms  gen 1.8 ms  neural+rcas 4.3 ms  xdr-viv(1.7x)  delay 40.1 ms  metal-interp  FG on  gpu-warm
  ```

  - **real / gen / shown:** real frames accepted, frames generated, frames handed to the display, per second.
  - **spacing, gaps>25ms:** how evenly frames completed on the GPU. Good is near 0 and 0.
  - **late:** generated frames that missed their target slot.
  - **arrive:** how long after its timestamp a frame reached the Mac. This is the capture card, not the app.
  - **gen / upscaler:** GPU time for frame generation and for upscaling + finishing.
  - **xdr-...:** active HDR Boost mode and live display EDR headroom (`sdr-disp` on non-XDR monitors).
  - **delay:** card timestamp to the moment the real frame finishes for display.
- **Measure What Reaches the Screen (10 s):** records the app's own window for 10 seconds and reports how many
  distinct frames the display really showed. Needs the Screen Recording permission.

## How it works

1. **Capture (`CardSource.swift` + `MS213xTuner.swift`).** Prefers native uncompressed 1080p 60 Hz `yuvs` (4:2:2
   YUY2) straight from the USB card and converts it on the GPU in ~0.07 ms, skipping macOS software 4:2:0
   conversion. Sound runs in a separate `AVCaptureSession` so USB audio clock drift never buffers video frames.
2. **Drop repeats (`RepeatDetector.swift`).** A 30 fps console game inside a 60 Hz HDMI stream sends every game
   frame twice. An adaptive threshold skips repeats and stays locked during pause menus and static scenes.
3. **Generate (`FramePredictor.swift` + `FrameGenerator.swift`).** Computes multi-scale FP16 optical flow on the
   GPU, detects static HUD elements to keep text and minimaps clean, and warps frames using a Z-buffered mesh so
   foreground objects stay in front of backgrounds during camera orbits. Runs asynchronously on a shared Metal
   command queue with zero CPU waits between frame generation and display.
4. **Upscale (`NeuralUpscaler.swift` + `MetalDisplay.swift`).** Preserves full `4:2:2` chroma through the whole
   pipeline. In Neural 4K modes, runs the 7-layer `ArtCNN_C4F16` CNN in native FP16 NHWC via `MPSGraph` on Apple
   Silicon GPU Neural Accelerators, then fuses neural luma resampling with 4K-luma-guided chroma edge snapping.
   MetalFX Spatial and Catmull-Rom paths share the same 4:2:2 chroma reconstruction.
5. **Finish & XDR EDR (`MetalDisplay.swift`).** A single 16-bit FP16 compute pass applies luma-preserving AMD
   FidelityFX RCAS sharpening, gated gradient debanding, filmic contrast, skin-safe vibrance, and smooth
   highlight expansion into Apple XDR mini-LED headroom when available.
6. **Pace (`Engine.swift`).** Spaces generated and real frames evenly on the shared GPU queue so motion stays
   smooth without CPU polling.

The original architecture notes are in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## What has been tested

This is one person's project, built for one setup. Anything not listed as tested may work, and nobody has tried.

| | Tested | Not tested |
|---|---|---|
| **Mac** | MacBook Pro with M5 Pro (14-inch XDR), macOS 27 | Other Apple Silicon Macs. Older/base chips may need `MetalFX + Sharp` instead of `Neural 4K` to stay within the 16.7 ms budget. Intel Macs and macOS 25 or earlier cannot run it. |
| **Console and game** | Xbox Series S, GTA 6 at 30 fps | PlayStation, Switch, other consoles. Native 60 fps or 40 fps games (beyond synthetic self-tests). |
| **Capture card** | One $25 USB 3 card (MS2131, USB ID `345f:2131`) on stock firmware and `open-ms2130` firmware, 1080p 60 Hz uncompressed `yuvs` with sound | Other USB capture cards (Elgato, AVerMedia, Genki, compressed-only, 4K). |
| **Picture** | 1080p SDR from the console, displayed in 16-bit XDR EDR or SDR | HDR10 input from the console (expect washed-out color; disable HDR on the console). 4K input. |
| **Display** | Built-in 14-inch 120 Hz XDR screen, and an external 2560x1440 165 Hz SDR monitor | Ultrawide screens, external HDR monitors. |

### Known rough edges

- **Sound is not delayed to match the picture.** Frame generation holds the picture back ~18 to 40 ms depending
  on mode and card, while sound plays straight through, so sound is slightly ahead.
- **A black picture** usually means the console is sending copy-protected video. On a PlayStation, turn HDCP off
  in Settings > System > HDMI.
- **Fast occlusions and scene cuts** can still produce brief warping artifacts in generated frames, especially in
  `predict` and `120 fps` modes.
- **Console HDR input is not supported.** Leave HDR off in the console's HDMI settings and use the app's **H**
  (XDR HDR Boost) toggle instead.

## Limits

- **1080p input.** Capture and frame generation target 1080p (1920x1080); the upscaler handles scaling up to
  Retina and 4K displays.
- **Apple silicon and macOS 26+ only.**
- **Hardware latency floor.** Even with 1.8 ms GPU frame generation, total delay is bounded by your capture card
  (~17 ms on an MS2131 with `open-ms2130` firmware, ~34 ms on typical double-buffered stock cards) plus half a
  30 fps frame (~16.7 ms) in interpolation modes.

## Help wanted

The most useful thing you can do is run it on hardware that is not mine and report what happens.

- **Other Macs:** run `MacFrameGen --selftest` (the binary is inside the app at `Contents/MacOS/`) and post the
  output with your Mac model. You can also test `--upscaler metalfx-sharp` vs `--upscaler neural-sharp`. It needs
  no capture card and takes 6 seconds.
- **Other capture cards:** post the output of `MacFrameGen --list-devices` and whether the picture and sound work.
- **A real latency number:** film the controller and the screen at 240 fps and count frames from button to reaction.

## Building for development

```bash
swift build -c release                 # the binary
scripts/build-app.sh                   # the .app bundle in build/
.build/release/MacFrameGen --help      # command-line options
Research/build.sh                      # the offline experiments
```

The app is a Swift package with no external package dependencies. Sources are in
[Sources/MacFrameGen](Sources/MacFrameGen).

## License & Credits

- **MacFrameGen:** MIT License. See [LICENSE](LICENSE).
- **ArtCNN (`ArtCNN_C4F16` weights):** MIT License, Copyright (c) 2024 João Chrisóstomo. See
  [Resources/ArtCNN_LICENSE](Resources/ArtCNN_LICENSE).
