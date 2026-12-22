// Bloom pyramid and final tone mapping.

struct Post {
    fade: f32,
    bloom: f32,
    encode_srgb: f32,
    frame: f32,
    slider: vec4f,          // x, top, bottom, unit; in pixels
    stops: f32,
    range: f32,
    slider_opacity: f32,
    loading: f32,           // opacity of the loading screen
    progress: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    text: array<vec4u, 8>,  // glyph numbers
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> O: Post;

struct VsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return VsOut(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

fn tap(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv + o, 0.0).rgb; }

@fragment
fn down(in: VsOut) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(src));
    var c = tap(in.uv, vec2f(0.0)) * 0.25;
    for (var i = 0; i < 4; i++) {
        let s = vec2f(f32(i & 1) * 2.0 - 1.0, f32(i >> 1) * 2.0 - 1.0);
        c += tap(in.uv, s * t) * 0.125 + tap(in.uv, s * t * 2.0) * 0.0625;
    }
    return vec4f(c, 1.0);
}

@fragment
fn up(in: VsOut) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(src));
    var c = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            c += tap(in.uv, vec2f(f32(x), f32(y)) * t) * f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
        }
    }
    return vec4f(c, 1.0);
}

// After Khronos PBR Neutral: leaves cloud colours untouched, rolls off only highlights.
fn neutral(c_in: vec3f) -> vec3f {
    let start = 0.62;
    let desat = 0.15;
    let x = min(c_in.r, min(c_in.g, c_in.b));
    // Shadows are deepened by scaling: subtracting would shift the hue of dim, glowing gas.
    let top = max(c_in.r, max(c_in.g, c_in.b));
    let peak = top - select(0.04, x - 6.25 * x * x, x < 0.08);
    var c = c_in * (peak / max(top, 1e-6));
    if peak < start { return c; }
    let d = 1.0 - start;
    let np = 1.0 - d * d / (peak + d - start);
    c *= np / peak;
    let g = 1.0 - 1.0 / (desat * (peak - np) + 1.0);
    return mix(c, vec3f(np), g);
}

// ------------------------------------------------------------- shapes and text

fn rounded(p: vec2f, half_: vec2f, r: f32) -> f32 {
    let q = abs(p) - half_ + r;
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

// 3x5 glyphs, one bit per cell from the top left: digits, plus, minus, A to Z, percent
// and a blank.
const GLYPHS: array<u32, 40> = array(
    0x7b6fu, 0x2c97u, 0x73e7u, 0x73cfu, 0x5bc9u, 0x79cfu, 0x79efu, 0x7292u, 0x7befu, 0x7bcfu, 0x05d0u, 0x01c0u,
    0x2bedu, 0x6baeu, 0x3923u, 0x6b6eu, 0x79a7u, 0x79a4u, 0x396bu, 0x5bedu, 0x7497u, 0x126au, 0x5badu, 0x4927u,
    0x5fedu, 0x6b6du, 0x2b6au, 0x6ba4u, 0x2b51u, 0x6badu, 0x388eu, 0x7492u, 0x5b6fu, 0x5b6au, 0x5bfdu, 0x5aadu,
    0x5a92u, 0x72a7u, 0x52a5u, 0u);

fn glyph(which: u32, p: vec2f) -> f32 {
    let c = vec2i(floor(p));
    if c.x < 0 || c.x > 2 || c.y < 0 || c.y > 4 { return 0.0; }
    return f32((GLYPHS[which] >> u32(14 - c.y * 3 - c.x)) & 1u);
}

// Coverage of a mark whose signed distance is `d` pixels.
fn mark(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }

// ------------------------------------------------------------- exposure slider

// Lays the slider over a display-encoded colour.
fn slider(under: vec3f, pos: vec2f) -> vec3f {
    let u = O.slider.w;
    let p = (pos - vec2f(O.slider.x, 0.5 * (O.slider.y + O.slider.z))) / u;
    let half_ = 0.5 * (O.slider.z - O.slider.y) / u;
    if abs(p.x) > 30.0 || abs(p.y) > half_ + 70.0 { return under; }
    // A dark plate keeps it readable over blinding light.
    let plate = mark(rounded(p - vec2f(0.0, 8.0), vec2f(23.0, half_ + 50.0), 14.0) * u);
    var ink = mark(rounded(p, vec2f(1.0, half_), 1.0) * u) * 0.55;
    // Ticks every 6 stops, the longest at normal exposure.
    let gap = half_ * 6.0 / O.range;
    let near = round(p.y / gap) * gap;
    if abs(near) < half_ + 1.0 {
        ink = max(ink, mark(rounded(p - vec2f(0.0, near), vec2f(select(5.0, 11.0, abs(near) < 1.0), 0.8), 0.5) * u) * 0.6);
    }
    let knob = p + vec2f(0.0, half_ * O.stops / O.range);
    ink = max(ink, mark((length(knob) - 7.5) * u));
    // A sun above.
    let s = p + vec2f(0.0, half_ + 26.0);
    let ray = abs(fract(atan2(s.y, s.x) / 6.2831853 * 8.0) - 0.5) * 6.2831853 / 8.0 * length(s);
    ink = max(ink, mark((length(s) - 4.2) * u));
    ink = max(ink, mark(max(ray - 0.8, abs(length(s) - 8.2) - 1.8) * u));
    // The number of stops below.
    let n = u32(round(abs(O.stops)));
    let cell = 2.4;
    let q = (p - vec2f(0.0, half_ + 20.0)) / cell;
    let wide = select(7.0, 11.0, n > 9u);
    if n == 0u {
        ink = max(ink, glyph(0u, q + vec2f(1.5, 0.0)));
    } else {
        let x = q + vec2f(wide * 0.5, 0.0);
        ink = max(ink, glyph(select(11u, 10u, O.stops > 0.0), x));
        if n > 9u { ink = max(ink, glyph(n / 10u, x - vec2f(4.0, 0.0))); }
        ink = max(ink, glyph(n % 10u, x - vec2f(wide - 3.0, 0.0)));
    }
    let plated = mix(under, under * 0.25 + 0.04, plate * O.slider_opacity);
    return mix(plated, vec3f(0.93), ink * O.slider_opacity);
}

// -------------------------------------------------------------- loading screen

// A progress bar over a line of text of the same width, low in the picture.
fn loading(under: vec3f, pos: vec2f) -> vec3f {
    if O.loading <= 0.0 { return under; }
    let size = vec2f(textureDimensions(src));
    // Whole pixels keep the letters crisp.
    let cell = max(round(size.y / 1080.0 * 3.0), 1.0);
    let width = 32.0 * 4.0 - 1.0;
    let origin = floor(vec2f(0.5 * (size.x - width * cell), size.y * 0.90));
    let p = (pos - origin) / cell;
    if p.x < -2.0 || p.x > width + 2.0 || p.y < -8.0 || p.y > 6.0 { return under; }

    let bar = p - vec2f(0.5 * width, -5.0);
    let groove = mark(rounded(bar, vec2f(0.5 * width, 0.8), 0.8) * cell);
    let filled = groove * mark((p.x - width * O.progress) * cell);
    var ink = max(groove * 0.22, filled * 0.9);
    if p.x >= 0.0 && p.x < width && p.y >= 0.0 {
        let i = u32(p.x / 4.0);
        ink = max(ink, glyph(O.text[i / 4u][i % 4u], vec2f(p.x - 4.0 * f32(i), p.y)) * 0.75);
    }
    return mix(under, vec3f(0.93), ink * O.loading);
}

@fragment
fn composite(in: VsOut) -> @location(0) vec4f {
    let sharp = textureSampleLevel(src, samp, in.uv, 0.0).rgb;
    let glow = textureSampleLevel(bloom_tex, samp, in.uv, 0.0).rgb;
    var c = neutral(mix(sharp, glow, O.bloom) * O.fade);
    c = clamp(c, vec3f(0.0), vec3f(1.0));
    let enc = select(1.055 * pow(max(c, vec3f(1e-6)), vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
    // Triangular dither hides 8-bit banding in the terminator and glow.
    let r = hash3(vec3u(vec2u(in.pos.xy), u32(O.frame))) + hash3(vec3u(vec2u(in.pos.xy), u32(O.frame) + 9973u)) - 1.0;
    let dithered = loading(slider(enc + r / 255.0, in.pos.xy), in.pos.xy);
    let lin = select(pow((max(dithered, vec3f(0.0)) + 0.055) / 1.055, vec3f(2.4)), dithered / 12.92, dithered <= vec3f(0.04045));
    return vec4f(select(lin, dithered, O.encode_srgb > 0.5), 1.0);
}
