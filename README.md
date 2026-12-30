# Audivane Labs

Linux x86-64 preview (0.2.0) of **Audivane Roomcal** and **Audivane Speaker Lab** for [Audivane DSP 0.15](https://github.com/audivane/dsp/releases/latest).

- **Roomcal** measures stereo speakers, subwoofers, and two-ear responses, then builds room correction filters, headphone correction, and binaural exports for Audivane DSP.
- **Speaker Lab** simulates virtual loudspeakers and amplifiers, saves tonal targets to Roomcal, and exports fitted or full physical speaker models to Audivane DSP.

Open **Audivane Roomcal**, **Audivane Speaker Lab**, and **Audivane DSP** from your application menu, or switch between installed apps with **Apps** in the header (inside the session menu in a narrow Roomcal window). Each lab runs one window per desktop session, stops its local engine on close, and does not start at login. Audivane DSP runs as its own user service.

## Install

Install [Audivane DSP 0.15](https://github.com/audivane/dsp/releases/latest) and the matching `audivane-labs` 0.2.0 Linux x86-64 package (Arch `.pkg.tar.zst`, Debian/Ubuntu `.deb`, or Fedora `.rpm`) from Releases, then start the DSP service with `systemctl --user enable --now audivane-dsp`.

The package bundles an isolated Python 3.13 runtime with NumPy, SciPy, Matplotlib, and SOFA support, so no Python setup is needed. Host dependencies are `audivane-dsp`, `alsa-utils`, GTK 3, WebKitGTK 4.1 (2.40+), and glibc 2.39+ (plus `pw-record` and `pw-dump` for PipeWire capture).

## Device requirements

| Task | Required hardware and settings |
| --- | --- |
| **Room measurement** | Running Audivane DSP with your DAC selected; one mono 48 kHz microphone input (ALSA or PipeWire; optional REW calibration file). Subwoofers work on a follower DAC or in the mains' path. **Setup → Levels → Play burst** tests outputs without a mic; **System test tone** uses the system output. |
| **Two-ear capture** | Two simultaneous calibrated 48 kHz microphone inputs on the same capture clock, plus a calibration file for each ear. One mic cannot capture a live stereo ear pair. |
| **Directional HRTF** | Same two calibrated ear inputs plus a dedicated electrical loopback input on the same clock (main output 0 feeds the speaker; main output 1 carries timing chirps to the loopback). |
| **Live Virtual speaker** | Fixed 48 kHz stereo in DSP, one main output (no followers), and measured binaural processing off on that side. |
| **Live Codec** | Fixed 48 kHz stereo in DSP, one main output (no followers), and a processing block of 2,048 frames or less for the four bundled Linux codecs (AAC, MP2, Vorbis, MP3). |
| **File preprocessing** | Stems and Varispeed off in DSP. Virtual speaker exports require a 48 kHz source file. |

## Roomcal

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/roomcal-dark.webp">
  <img alt="Roomcal showing measurement positions around the listening seat" src="docs/roomcal-light.webp">
</picture>

- **Room correction**: In **Setup**, choose **Outputs** and **Mic**, then confirm the mic meter moves (a silent input needs a routing or channel check, not a higher sweep level). New room sessions default to −12 dBFS for bursts, sweeps, and verification; existing drafts keep their levels unless you click **Reset levels to −12 dBFS**. Measure in **Seat → Measure**, add optional **Spread** spots, build **Full** or **Minimum phase** filters in **Design**, apply in **Load** (shown in **DSP → Convolution → Room calibration**), and check in **Verify**.
- **Targets and drafts**: In **Design**, pick **Neutral for Speaker Lab** (0 dB/oct tilt, 0 dB bass shelf) when a virtual speaker sets the tonal balance, load a Speaker Lab curve via **Refresh library → Choose from Speaker Lab**, or upload a target CSV (up to 128 KiB) or `.avcapture` profile (up to 1 MiB). Select the session name in the header to **Rename** or move an empty draft to Trash (**Move to Trash**); saved measurements and ear takes protect a session from draft deletion.
- **Two-ear measurements**: Open **Ear measurements** (**Ears** on phones) for stereo room-to-ear **BRIR**, **Headphone EQ** (at least five accepted, reseated takes), or directional **HRTF** paired with an empty-head reference. Choose **New take → Capture** (−12 dBFS start for speakers, −40 dBFS for headphones), try **Demo**, or **Import** a 48 kHz WAV up to 64 MiB. After checks pass, choose **Create export → Save to DSP library**. Find BRIR, HRIR, and SOFA files in **DSP → Stereo image → Binaural (measured)** and headphone correction in **DSP → Convolution**. Measured binaural processing and a fitted virtual speaker cannot run together.

## Speaker Lab

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speaker-lab-dark.webp">
  <img alt="Speaker Lab showing a speaker design and its simulated response" src="docs/speaker-lab-light.webp">
</picture>

- **Design and full render**: Edit **Driver** (sealed or vented box, volume, port tuning, crossover, driver parameters), **Room**, and **Behavior** (motor, suspension, inductance, port loss, heating). Store **A** and **B** variants and preview a local clip at 48 kHz with an ideal amp. **Full render** simulates the first 12 seconds with selectable amp circuits, the coupled physical solver, optional **Shared supply** and **Physical tweeter**, and **Geometric room** or **Hybrid field** 3D bass simulation. Full renders and standard fits use 1 CPU worker; recovery-aware fitting can use up to 2. The Linux preview runs on CPU.
- **Destinations and exports**: Pick an uncorrected stereo Roomcal session under **Playback destination** to fold neutral room correction into an export, or a BRIR/HRTF (with optional headphone EQ) for headphone preview inside Speaker Lab (clear binaural playback before saving a speaker model to DSP).
  - **Save target to Roomcal** sends the small-signal tonal curve to Roomcal (plot starts at 10 Hz; Roomcal targets start at 20 Hz).
  - **Fit this design → Save to DSP** fits a live nonlinear model (**Physical**, **Independent supplies**, **Flat tweeter**) to the DSP library; refit after driver or amp changes. **Native model** downloads `speaker-native.json` for the browser player.
  - **Save offline model to DSP** exports a **Physical → Coupled solver** design at **4×** (192 kHz) or **8×** (384 kHz) without fitting, including shared supply and physical tweeter. **Physical model** downloads `speaker-physical.json` for the browser player.
  - **Save offline designer** exports a standalone HTML tool for sealed/vented woofer response and impedance in any WebAssembly browser.

## Example quickstart

### Try the synthetic examples

The `examples/` folder includes four synthetic 48 kHz files you can try before measuring a room or fitting a design:

- `examples/synthetic-speaker.json`: fitted virtual speaker for **DSP → Virtual speaker → Load…** (desktop live playback at fixed 48 kHz stereo, or browser export).
- `examples/synthetic-physical.json`: coupled physical speaker design for browser **Virtual speaker → Load** full-track renders.
- `examples/synthetic-target.csv`: target curve for **Roomcal → Design → Upload CSV or capture**.
- `examples/synthetic-brir.wav`: four-channel BRIR for **DSP → Stereo image → Binaural (measured)**.

### Build and audition a virtual speaker in DSP

1. Open **Audivane Speaker Lab**, pick **Load example → Deep bass** (16 Hz port tuning), and adjust volume, port tuning, and driver resonance on the bass plot (small-signal response, not excursion or SPL limits). Under **Full render**, select **Physical**, **Independent supplies**, and **Flat tweeter**, then click **Fit this design**.
2. Click **Save to DSP**, then open **Audivane DSP → Virtual speaker**.
3. Choose **Set fixed 48 kHz** if offered, keep one stereo output active, turn off measured binaural processing on that side, select your entry, and click **Apply speaker**. The model runs after Pitch and before Stereo image; adjust **Drive**, **Trim**, and driver levels, and inspect magnitude, phase, and L−R phase in the model plot (probes a fresh copy in memory).
4. For a full-track physical render instead, select **Physical → Coupled solver → Save offline model to DSP** in Speaker Lab, open a 48 kHz track in **DSP → Files**, select the design under **Virtual speaker → File preprocessing**, tune amp/crossover/tweeter/solver/nonlinear controls (**Reset design** restores imported values), and export from **Files → Preprocess → Save entire track**.

### Measure a stereo room

1. Start **Audivane DSP** with your DAC selected and open **Audivane Roomcal**.
2. In **Setup**, choose **Outputs** and **Mic**, check the mic meter, and use **Levels → Play burst** if you want to check speaker channels first.
3. Run **Seat → Measure** (plus optional **Spread** spots), open **Design → Run design** (or click **Neutral for Speaker Lab** first), apply a variant in **Load**, and check the result in **Verify**.

## DSP 0.15 workflows

- **Desktop files and exports**: **Files → Stream → Open audio** plays to the system output (choose Audivane DSP for live processing). **Files → Preprocess → Save entire track** exports chain A as 32-bit float WAV, 24-bit WAV, or 24-bit FLAC (loop selection and monitor level do not affect export). **DSP chain** keeps EQ and convolution for portable files; **DSP + destination** adds enabled Roomcal or binaural processing for that setup (bypass live correction on replay). A speaker model with built-in Roomcal requires **DSP + destination** with separate Roomcal off.
- **Browser player**: **Player → Add files** streams through browser DSP; **Preprocess → Render track** saves a local 32-bit float WAV up to 256 MiB (a 5-minute 48 kHz stereo track is about 110 MiB; 4× upsampling exceeds the limit). Load downloaded **Native model** or **Physical model** files via **Virtual speaker → Load** for export.
- **Live codecs and blind ABX**: **Stages → Codec** runs before Pitch on fixed 48 kHz stereo with one output and no followers (or a 48 kHz track in browser). Added 48 kHz delay (excluding device buffers): **PCM16** 0 ms, **aptX / aptX HD** 1.96 ms, **SBC** 4.19 ms, **LDAC** 5.33 ms, **Opus** 7.5 ms, **LC3** 12.5 ms; Linux bundle at 256-frame default / 1,024-frame block: **MP2** 53.33 / 80 ms, **AAC** 80 / 106.67 ms, **Vorbis** 96 / 122.67 ms, **MP3** 117.33 to 186.67 / 144 to 213.33 ms by bitrate. Smaller blocks lower delay. Set side A in **Codec** or **Virtual speaker**, pick **Compare in B**, and apply in **A/B compare** for delay-aligned live comparison (Stems and Varispeed feed both sides; both share DAC, rate, and limiter). For offline codec renders, add up to two stages in **Codec → File preprocessing** (48 kHz stereo WAV/FLAC; turn off live codec first). For blind passage tests, open **A/B compare → File passage** (0.5 to 30 seconds), turn off the live codec, and choose **Prepare comparison → Start blind ABX**.
- **Latency and Visualizer**: Under **Device → Advanced**, **Processing block** sets frames per cycle (hover latency in the status bar to see what the device accepted) and **Main queue** picks **Low latency** (2 periods) or **Standard** (3 periods); set both before **Apply**. Raise the block if you hear dropouts or Varispeed caps at 1×; **Use default** restores 256 frames at 48 kHz and Standard, and upgrades preserve saved settings. **Visualizer** displays **Input**, **Output**, or **Both** with fractional-octave smoothing, **Peak** hold, **Freeze**, independent **Settings**, a stereo scope, and a silent test tone for Circuit Lab.

## Build from source

Build standalone from the repository root with no sibling checkout required. Prerequisites on x86-64 Linux: native build tools, `pkg-config`, GTK 3 and WebKitGTK 4.1 development libraries, Rust stable, modern Node.js/npm, Python 3.11+, `uv`, and nFPM 2.48.0 on `PATH` (or set `NFPM=/path/to/nfpm`).

```sh
rustup target add wasm32-unknown-unknown
uv python install 3.13.18
research/projects/desktop-labs/build-linux ./dist archlinux deb rpm
```

Omit the package format arguments to build the Arch package alone.

## License

Audivane Labs is free software under [AGPL-3.0-only](LICENSE).
