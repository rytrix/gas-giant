// Ray-traced planet: oblate cloud deck, haze shell, sun and stars. Linear HDR out.

struct Globals {
    cam_pos: vec4f,      // w: sun angular radius
    cam_right: vec4f,    // xyz scaled by tan(fov/2) * aspect
    cam_up: vec4f,       // xyz scaled by tan(fov/2)
    cam_fwd: vec4f,      // w: angular size of one pixel
    sun: vec4f,          // w: intensity
    rotation: f32,       // planet spin, radians
    blend: f32,          // 0..1 between the two newest simulation states
    dt: f32,             // simulation time between those states
    samples: u32,
    resolution: vec2f,
    volume: f32,         // 0: clouds are a surface, 1: only the volume shows them
    sky: f32,            // extra gas scattering seen from within
    time: f32,           // simulation time on display
    exposure: f32,       // applied here: the true range of light overflows half floats
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> G: Globals;
@group(0) @binding(1) var vel_tex: texture_2d<f32>;
@group(0) @binding(2) var dye_a: texture_2d<f32>;
@group(0) @binding(3) var dye_b: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var noise_tex: texture_3d<f32>;   // see noise.wgsl
@group(0) @binding(6) var tile: sampler;

// Cloud-top relief per unit of `cloud_height`, in planet radii.
const HEIGHT: f32 = 0.0019;
const ATM_TOP: f32 = 0.016;
const HAZE_H: f32 = 0.0026;
const GAS_H: f32 = 0.0042;
// Vertical optical depths above the cloud deck.
const TAU_HAZE: vec3f = vec3f(0.050, 0.055, 0.062);
const TAU_GAS: vec3f = vec3f(0.004, 0.007, 0.013);

struct VsOut { @builtin(position) pos: vec4f, @location(0) ndc: vec2f }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return VsOut(vec4f(p, 0.0, 1.0), p);
}

// Both states are advected to the display time, then blended: continuous motion
// even though the simulation itself takes only a few large steps per second.
fn fetch(p: vec3f, v: vec3f, gx: vec2f, gy: vec2f) -> vec4f {
    let a = uv_from_dir(normalize(p - v * (G.dt * G.blend)));
    let b = uv_from_dir(normalize(p + v * (G.dt * (1.0 - G.blend))));
    return mix(textureSampleGrad(dye_a, samp, a, gx, gy), textureSampleGrad(dye_b, samp, b, gx, gy), G.blend);
}

// Convective cells far below the weather map's resolution. The noise is carried
// by the wind in two overlapping, restarting phases, so it shears into the flow
// but never winds up.
const PUFF_PERIOD: f32 = 0.05;

fn puff_layer(p: vec3f, footprint: f32) -> f32 {
    var sum = 0.0;
    var freq = 7.3;
    var amp = 0.42;
    for (var i = 0; i < 4; i++) {
        let lod = log2(footprint * freq * 128.0);
        if lod > 5.5 { break; }
        // Fade each octave out before its mip turns to grey.
        let n = textureSampleLevel(noise_tex, tile, p * freq + f32(i) * 0.37, max(lod, 0.0));
        sum += (mix(n.r, n.g, 0.35) - 0.48) * amp * (1.0 - smoothstep(3.0, 5.5, lod));
        freq *= 3.9;
        // Fine cells crowd into some places and leave others smooth.
        amp *= 0.62 * (0.25 + 1.5 * smoothstep(0.36, 0.66, n.a));
    }
    return sum;
}

fn puffs(p: vec3f, v: vec3f, footprint: f32) -> f32 {
    let t = G.time / PUFF_PERIOD;
    let a = fract(t);
    let b = fract(t + 0.5);
    let ka = floor(t) * 0.317;
    let kb = floor(t + 0.5) * 0.317 + 0.5;
    let w = abs(2.0 * a - 1.0);
    let pa = p - v * ((a - 0.5) * PUFF_PERIOD);
    let pb = p - v * ((b - 0.5) * PUFF_PERIOD);
    return mix(puff_layer(pa + ka, footprint), puff_layer(pb + kb, footprint), w);
}

// How strongly the deck bubbles: most in bright rising cloud and stormy belts.
fn bubbling(d: vec4f) -> f32 {
    return (0.35 + 1.5 * smoothstep(0.50, 0.78, d.g) + 0.35 * d.r) * (1.0 - 0.55 * d.b) * (1.0 - 0.7 * d.a);
}

// Optical depth to space from altitude h, for a path with cosine mu.
// Schueler's Chapman approximation; huge below the horizon, giving the shadow.
fn slant(h: f32, mu: f32, scale: f32) -> f32 {
    let x = (1.0 + h) / scale;
    let c = sqrt(1.5708 * x);
    let dens = exp(-h / scale);
    if mu >= 0.0 { return dens * c / ((c - 1.0) * mu + 1.0); }
    let s = sqrt(max(1.0 - mu * mu, 1e-6));
    let low = (1.0 + h) * s - 1.0;                    // lowest altitude on the path
    let c0 = sqrt(1.5708 * (1.0 + low) / scale);
    let e = min(-low / scale, 40.0);
    return max(2.0 * c0 * exp(e) - dens * c / ((c - 1.0) * -mu + 1.0), 0.0);
}

fn sun_transmittance(h: f32, mu: f32) -> vec3f {
    return exp(-min(TAU_HAZE * slant(h, mu, HAZE_H) + TAU_GAS * (1.0 + G.sky) * slant(h, mu, GAS_H), vec3f(60.0)));
}

struct Shell { light: vec3f, through: vec3f }

// Single scattering through the shell plus a small isotropic multiple-scatter term.
fn march(o: vec3f, d: vec3f, t0: f32, t1: f32, sun: vec3f, cos_view_sun: f32) -> Shell {
    let n = 14;
    let gas_phase = 0.75 * (1.0 + cos_view_sun * cos_view_sun);
    let haze_phase = 0.62 * hg(cos_view_sun, 0.72) + 0.38 * hg(cos_view_sun, -0.25);
    let ds = (t1 - t0) / f32(n) * length(d);
    var light = vec3f(0.0);
    var through = vec3f(1.0);
    for (var i = 0; i < n; i++) {
        let p = o + d * mix(t0, t1, (f32(i) + 0.5) / f32(n));
        let r = length(p);
        let h = max(r - 1.0, 0.0);
        let haze = TAU_HAZE * (exp(-h / HAZE_H) / HAZE_H);
        let gas = TAU_GAS * (1.0 + G.sky) * (exp(-h / GAS_H) / GAS_H);
        let mu = dot(p, sun) / r;
        let direct = sun_transmittance(h, mu);
        let diffuse = 0.18 * (smoothstep(-0.14, 0.35, mu) + MOONLIGHT);
        let source = haze * vec3f(0.97, 0.94, 0.88) * (haze_phase * direct + diffuse)
                   + gas * (gas_phase * direct + diffuse);
        let ext = haze + gas;
        let step_t = exp(-ext * ds);
        light += through * source / ext * (1.0 - step_t);
        through *= step_t;
    }
    return Shell(light * 0.25, through);
}

// On the same scale as sunlit cloud, so a picture of the day side shows next to none.
fn stars(d: vec3f) -> vec3f {
    var sum = vec3f(0.0);
    let px = G.cam_fwd.w;
    // The galactic plane: more faint stars, unresolved glow and dark dust lanes.
    let pole = vec3f(0.48, -0.62, 0.62);
    let lat = dot(d, pole);
    let plane = exp(-lat * lat * 26.0);
    for (var layer = 0u; layer < 4u; layer++) {
        let scale = 48.0 * pow(1.85, f32(layer));
        let c = floor(d * scale);
        let rnd = hash3(bitcast<vec3u>(vec3i(c)) + vec3u(layer * 91u));
        if rnd.x > 0.030 + 0.10 * plane * f32(layer) / 3.0 { continue; }
        let h2 = hash3(bitcast<vec3u>(vec3i(c)) + vec3u(layer * 91u + 7u));
        let s = normalize((c + 0.25 + 0.5 * h2) / scale);
        let r = length(d - s) / (px * 0.62);
        // Few bright stars, very many faint ones.
        let mag = 0.0004 / pow(rnd.y + 0.006, 0.95) * pow(0.72, f32(layer));
        let heat = h2.x * h2.x;
        let tint = mix(mix(vec3f(1.0, 0.72, 0.48), vec3f(1.0, 0.95, 0.88), smoothstep(0.0, 0.35, heat)),
                       vec3f(0.66, 0.78, 1.0), smoothstep(0.35, 0.95, heat));
        sum += tint * min(mag, 1.6) * exp(-r * r);
    }
    let cloud = textureSampleLevel(noise_tex, tile, d * 1.3, 0.0).a * 0.6 + textureSampleLevel(noise_tex, tile, d * 4.1, 0.0).a * 0.4;
    let dust = smoothstep(0.42, 0.62, textureSampleLevel(noise_tex, tile, d * 2.2 + 0.4, 0.0).a) * exp(-lat * lat * 160.0);
    sum += vec3f(0.60, 0.54, 0.51) * 1e-6 * plane * smoothstep(0.25, 0.75, cloud) * (1.0 - 0.8 * dust);
    return sum;
}

fn trace(dir: vec3f, footprint: f32) -> vec3f {
    let sun = G.sun.xyz;
    let cos_sun = dot(dir, sun);

    // Work in a space where the spheroid is a unit sphere.
    let squash = vec3f(1.0, 1.0, 1.0 / (1.0 - OBLATENESS));
    let o = G.cam_pos.xyz * squash;
    let d = dir * squash;
    let sun_s = normalize(sun * squash);

    let shell = sphere(o, d, 1.0 + ATM_TOP);
    // Daylight drowns the stars.
    let daylight = G.sky * smoothstep(-0.12, 0.12, dot(normalize(o), sun_s));
    var bg = stars(dir) * exp(-0.6 * daylight);
    let sr = G.cam_pos.w;
    let ang = acos(clamp(cos_sun, -1.0, 1.0));
    // Limb-darkened solar disc with a tight aureole.
    let disc = 1.0 - smoothstep(sr - footprint, sr + footprint, ang);
    bg += vec3f(1.0, 0.96, 0.90) * (disc * 900.0 * sqrt(max(1.0 - 0.7 * ang * ang / (sr * sr), 0.1))
        + 0.9 * exp(-ang / (sr * 1.6)));
    if shell.x > shell.y || shell.y < 0.0 { return bg; }

    let ground = sphere(o, d, 1.0);
    // Under the cloud tops the volume hides everything but the upward sky.
    let deep = sphere(o, d, 0.985);
    if G.volume >= 1.0 && ((ground.x <= ground.y && ground.x > 0.0) || (deep.x <= deep.y && deep.y > 0.0)) {
        return vec3f(0.0);
    }
    let t0 = max(shell.x, 0.0);
    if ground.x > ground.y || ground.x < 0.0 {
        let a = march(o, d, t0, shell.y, sun_s, cos_sun);
        return bg * a.through + a.light * G.sun.w;
    }

    let hit = o + d * ground.x;
    let n = normalize(hit * squash);     // true surface normal
    let view = -dir;
    let ndv = max(dot(n, view), 0.02);

    // Into the rotating planet frame.
    let cr = cos(G.rotation);
    let srn = sin(G.rotation);
    let p = normalize(vec3f(hit.x * cr + hit.y * srn, hit.y * cr - hit.x * srn, hit.z));
    let e = east_of(p);
    let nn = cross(p, e);
    let cos_lat = max(length(p.xy), 1e-4);

    // Analytic pixel footprint -> texture gradients (no derivative seams).
    let ew = vec3f(e.x * cr - e.y * srn, e.y * cr + e.x * srn, 0.0);
    let nw = normalize(cross(n, ew));
    let s = footprint * ground.x;
    var major = view - n * dot(n, view);
    let ml = length(major);
    let mdir = select(vec2f(1.0, 0.0), vec2f(dot(major, ew), dot(major, nw)) / ml, ml > 1e-4);
    let to_uv = vec2f(1.0 / (TAU * cos_lat), 1.0 / PI);
    let gx = mdir * (s / ndv) * to_uv;
    let gy = vec2f(-mdir.y, mdir.x) * s * to_uv;

    let vel = textureSampleLevel(vel_tex, samp, uv_from_dir(p), 0.0).xy;
    let v3 = vel.x * e + vel.y * nn;
    let dye = fetch(p, v3, gx, gy);
    let puff = puffs(p, v3, s) * bubbling(dye);

    // Relief: broad swells from the weather map plus the small convective cells.
    // Colour filaments are mostly differences in haze, not height, so the map is
    // smoothed first; embossing every filament would look like carved wood.
    let soft_gx = vec2f(max(s, 0.0011), 0.0) * to_uv.x;
    let soft_gy = vec2f(0.0, max(s, 0.0011) / PI);
    let wide = max(s * 1.5, 0.0013);
    let h_e = cloud_height(fetch(normalize(p + e * wide), v3, soft_gx, soft_gy));
    let h_w = cloud_height(fetch(normalize(p - e * wide), v3, soft_gx, soft_gy));
    let h_n = cloud_height(fetch(normalize(p + nn * wide), v3, soft_gx, soft_gy));
    let h_s = cloud_height(fetch(normalize(p - nn * wide), v3, soft_gx, soft_gy));
    let around = 0.25 * (h_e + h_w + h_n + h_s);
    let h0 = around + puff;
    let eps = max(s * 1.1, 0.00030);
    let bubble = bubbling(dye);
    let hx = puffs(normalize(p + e * eps), v3, s) * bubble - puff;
    let hy = puffs(normalize(p + nn * eps), v3, s) * bubble - puff;
    let calm_poles = 1.0 - 0.6 * smoothstep(0.75, 0.97, abs(p.z));
    // Soften very steep slopes; real cloud edges are not cliffs.
    var slope = (vec2f(h_e - h_w, h_n - h_s) / (2.0 * wide) + 0.95 * vec2f(hx, hy) / eps) * HEIGHT * calm_poles;
    slope /= sqrt(1.0 + dot(slope, slope) * 0.35);
    let nb = normalize(n - (ew * slope.x + nw * slope.y));

    // Hollows between cloud tops are darker, crests brighter.
    let crest = clamp(0.7 * puff + 0.8 * (cloud_height(dye) - around), -0.6, 0.6);

    let broad = textureSampleLevel(noise_tex, tile, p * 1.7 + 0.3, 0.0).a - 0.5;
    let fine_tint = textureSampleLevel(noise_tex, tile, p * 6.1 + 0.7, 0.0).a - 0.5;
    var shown = dye;
    shown.g += puff * 0.30;
    var albedo = cloud_albedo(shown, p.z) * (1.0 + 0.36 * crest);
    // Chemistry varies from place to place: warmer here, greyer there.
    albedo *= 1.0 + (broad * 0.55 + fine_tint * 0.30) * vec3f(0.10, -0.01, -0.22);

    // Cast shadows from neighbouring cloud tops when the sun is low.
    var shadow = 1.0;
    let elevation = dot(n, sun);
    if elevation > -0.05 && elevation < 0.75 {
        let flat_ = vec2f(dot(sun, ew), dot(sun, nw));
        let across = length(flat_);
        let toward = (e * flat_.x + nn * flat_.y) / max(across, 1e-3);
        let rise = max(elevation, 0.02) / max(across, 1e-3);
        for (var i = 0; i < 5; i++) {
            let dist = max(0.0007, s * 1.5) * pow(1.9, f32(i));
            let q = normalize(p + toward * dist);
            let g = vec2f(dist * 0.22, 0.0) * to_uv.x;
            let hq = cloud_height(textureSampleGrad(dye_b, samp, uv_from_dir(q), g, vec2f(0.0, dist * 0.22 / PI)));
            let over = (hq - h0) * HEIGHT * calm_poles - dist * rise;
            shadow = min(shadow, 1.0 - clamp(over / (0.00025 + dist * 0.18), 0.0, 1.0));
        }
        shadow = mix(shadow, 1.0, smoothstep(0.55, 0.75, elevation));
    }

    // Minnaert limb darkening, stronger in the blue where haze absorbs.
    let mu0_flat = dot(n, sun);
    let mu0 = mix(mu0_flat, dot(nb, sun), 0.85);
    let soft = 0.035;
    let lit = 0.5 * (mu0 + sqrt(mu0 * mu0 + soft * soft)) * smoothstep(-0.10, 0.06, mu0_flat);
    let k = vec3f(0.98, 1.02, 1.08);
    let shade = pow(vec3f(lit), k) * pow(vec3f(max(ndv, 0.06)), k - 1.0);
    // Light reaching the terminator has crossed far more gas, so it reddens.
    let reach = mix(sun_transmittance(0.0, max(mu0_flat, 0.0)), vec3f(1.0), 0.6);
    let surface = albedo * shade * reach * (0.42 + 0.58 * shadow) + albedo * MOONLIGHT * 0.6 * (0.6 + 0.4 * ndv);

    let a = march(o, d, t0, ground.x, sun_s, cos_sun);
    return (surface * a.through + a.light) * G.sun.w;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    var sum = vec3f(0.0);
    let n = G.samples;
    let scale = 1.0 / sqrt(f32(n));
    for (var i = 0u; i < n; i++) {
        // R2 low-discrepancy subpixel pattern.
        let j = fract(vec2f(0.5) + f32(i) * vec2f(0.7548777, 0.5698403)) - 0.5;
        let ndc = in.ndc + j * 2.0 / G.resolution;
        let dir = normalize(G.cam_fwd.xyz + ndc.x * G.cam_right.xyz + ndc.y * G.cam_up.xyz);
        // Cap bright samples so edges against the sun still antialias.
        sum += min(trace(dir, G.cam_fwd.w * scale) * G.exposure, vec3f(400.0));
    }
    return vec4f(sum / f32(n), 1.0);
}
