# Gas Giant

A Jupiter-like planet you can fly into, simulated and ray-traced in real time on
the GPU. Written in Rust with [wgpu](https://wgpu.rs) and
[winit](https://github.com/rust-windowing/winit).

- **Simulated weather.** A fluid simulation forms the bands, jets, storms and
  great spot, and keeps running while you watch.
- **One continuous trip.** Fly from deep space through the cloud decks and
  lightning storms, down to where hydrogen turns to liquid metal.
- **Physically based light.** Sunlight fades with depth, moonlight reaches the
  night side, and the interior glows with its own heat. The range is far more than
  a screen can show, so you control the exposure.

## Running

You need a recent stable Rust toolchain (edition 2024) and a GPU supported by wgpu.

```sh
cargo run --release
```

The planet forms from scratch at every start. You can watch it develop behind the
progress bar; this can take a minute or more, depending on the GPU and quality.

If it is slow or short of memory, lower the quality and the rays per pixel:

```sh
cargo run --release -- --quality medium --samples 2
```

| `--quality` | Cloud map | GPU memory for the maps, approx. |
| --- | --- | --- |
| `low` | 2K | 64 MB |
| `medium` | 4K | 256 MB |
| `high` | 8K | 1 GB |
| `ultra` | 16K | 4 GB |

The default is `ultra` on discrete GPUs and `medium` on others. If the maps do not
fit in GPU memory, their size is halved until they do.

## Controls

| Input | Action |
| --- | --- |
| Right click | Grab the mouse to look around: click to toggle, or hold |
| `W` `A` `S` `D` | Move |
| `Q` `E` | Roll left, right |
| `Shift` | Move faster |
| Scroll | Movement speed |
| Left drag | Move the sun |
| `-` `=` | Darker, brighter (or drag the slider at the right edge) |
| `0` | Normal exposure |
| `[` `]` | Weather speed |
| `,` `.` | Spin speed |
| `Space` | Pause the weather and spin |
| `R` | Back to the start |
| `F` | Fullscreen |
| `F12` | Save a PNG in the current directory |
| `Esc` | Release the mouse, or quit |

Speed scales with height, so just fly at the planet to go inside. It gets dark on
the way down: raise the exposure to keep seeing.

## Screenshots

`--screenshot` renders an image without opening a window:

```sh
cargo run --release -- --screenshot orbit.png
```

`--then` starts the options of another image. The planet is only simulated once,
at the quality given for the first image; other options start again from their
defaults.

```sh
cargo run --release -- --quality medium --screenshot orbit.png \
    --then --altitude 3 --screenshot clouds.png
```

`--altitude` puts the camera inside the atmosphere, in thousandths of a planet
radius above the cloud tops (-199 to 50, negative is below them). `--altitude`,
`--heading`, `--pitch`, `--exposure` and `--steps` only affect screenshots.

Run with `--help` for all options.

## How it works

1. **Flow.** Quasi-geostrophic potential vorticity is advected on a
   latitude-longitude grid of up to 4096x2048. Each step solves a Poisson problem
   directly, with an FFT in longitude and a tridiagonal system in latitude. The jets
   are modelled on Jupiter's measured winds.
2. **Clouds.** The wind carries high-resolution maps of cloud colour and texture.
   Live steps are computed in slices spread over several frames.
3. **Orbit.** From a distance, the planet is a ray-traced oblate cloud deck with a
   haze shell.
4. **Inside.** Closer in, a ray-marched volume takes over. Jittered frames are
   accumulated into a sharp image, and the resolution adapts to the GPU if it
   supports timestamp queries.
5. **Post-processing.** Bloom and tone mapping.

It is not to scale everywhere: the cloud decks are far taller than real ones, and
the sun's disc is larger than it would look from Jupiter.

| File | Contents |
| --- | --- |
| `src/main.rs` | Command line options and screenshots |
| `src/app.rs` | Window, input and frame loop |
| `src/camera.rs` | Free-flying camera |
| `src/profile.rs` | Jets, bands and Poisson solver coefficients |
| `src/sim.rs` | Atmosphere simulation |
| `src/render.rs` | Planet pass, bloom and tone mapping |
| `src/volume.rs` | Cloud volume seen from inside |
| `src/capture.rs` | Off-screen rendering to PNG |
| `src/gpu.rs` | Helpers over wgpu |
| `src/shaders/` | WGSL shaders, with the equations in their comments |

## Development

```sh
cargo test
```

The tests run on the CPU and need no GPU. Set `RUST_LOG=gas_giant=info` to log the
chosen GPU, grid sizes, loading time and frame times.
