// Flying through the clouds. Everything is in the rotating planet frame, with z
// stretched so the oblate planet is a unit sphere, and positions are relative to
// the camera so that fine detail survives 32-bit floats.
//
// Pass 1 (local_map)  flattens the weather around the camera into one texture.
// Pass 2 (raymarch)   integrates light through the cloud decks at reduced size.
// Pass 3 (resolve)    accumulates jittered frames into a sharp full-size image.

struct Vol {
    eye: vec4f,            // xyz position, w altitude above the mean cloud tops
    right: vec4f,          // unit camera axes, planet frame, not stretched
    up: vec4f,
    fwd: vec4f,
    sun: vec4f,            // w intensity
    prev_right: vec4f,
    prev_up: vec4f,
    prev_fwd: vec4f,
    moved: vec4f,          // eye - previous eye, not stretched; w: 1 if history is usable
    map_east: vec4f,       // axes of the local map, w: 1 / half extent
    map_north: vec4f,
    map_up: vec4f,
    noise: array<vec4f, 7>,   // eye in noise tiles (wrapped), w: tiles per radius
    flash: array<vec4f, 2>,   // lightning relative to the eye (stretched), w: power
    tan: vec2f,            // half-angle tangents, now and last frame
    prev_tan: vec2f,
    jitter: vec2f,
    size: vec2f,           // ray-march resolution
    frame: u32,
    blend: f32,            // between the two newest simulation states
    dt: f32,
    pixel: f32,            // angular size of one ray-marched pixel
    time: f32,             // seconds, for waves and rain
    exposure: f32,         // applied here: the true range of light overflows half floats
    exposed: f32,          // exposure relative to the previous frame
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> V: Vol;
@group(0) @binding(1) var samp: sampler;           // repeat u, clamp v
@group(0) @binding(2) var vel_tex: texture_2d<f32>;
@group(0) @binding(3) var dye_a: texture_2d<f32>;
@group(0) @binding(4) var dye_b: texture_2d<f32>;
@group(0) @binding(5) var map_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var map_tex: texture_2d<f32>;
@group(0) @binding(7) var noise_tex: texture_3d<f32>;
@group(0) @binding(8) var tile: sampler;           // repeat everywhere
@group(0) @binding(9) var color_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var depth_out: texture_storage_2d<r32float, write>;
@group(0) @binding(11) var color_tex: texture_2d<f32>;
@group(0) @binding(12) var depth_tex: texture_2d<f32>;
@group(0) @binding(13) var history_tex: texture_2d<f32>;
@group(0) @binding(14) var edge: sampler;          // clamp everywhere

// Vertical structure, in planet radii. One unit is a thousandth of the radius:
// far taller than real cloud decks, for the same reason relief globes exaggerate.
const UNIT: f32 = 0.001;
const CEILING: f32 = 4.5 * UNIT;
// About 0.8 radii from the centre hydrogen has become a liquid metal. There is no
// surface on the way: gas turns into liquid so gradually that no line can be drawn.
const SEA: f32 = 200.0;
const FLOOR: f32 = -SEA * UNIT;
const FAR: f32 = 1.2;

// ---------------------------------------------------------------- local map

// Bicubic B-spline: the weather map is magnified a lot down here.
fn smooth_sample(t: texture_2d<f32>, uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t));
    let x = uv * size - 0.5;
    let i = floor(x);
    let f = x - i;
    let g = 1.0 - f;
    let w0 = g * g * g / 6.0;
    let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    let w3 = f * f * f / 6.0;
    let w2 = 1.0 - w0 - w1 - w3;
    let a = w0 + w1;
    let b = w2 + w3;
    let pa = (i - 0.5 + w1 / a) / size;
    let pb = (i + 1.5 + w3 / b) / size;
    return a.y * (a.x * textureSampleLevel(t, samp, vec2f(pa.x, pa.y), 0.0) + b.x * textureSampleLevel(t, samp, vec2f(pb.x, pa.y), 0.0))
         + b.y * (a.x * textureSampleLevel(t, samp, vec2f(pa.x, pb.y), 0.0) + b.x * textureSampleLevel(t, samp, vec2f(pb.x, pb.y), 0.0));
}

@compute @workgroup_size(8, 8)
fn local_map(@builtin(global_invocation_id) id: vec3u) {
    let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(map_out));
    var xy = (uv * 2.0 - 1.0) / V.map_east.w;
    xy *= min(1.0, 0.97 / max(length(xy), 1e-5));
    let p = normalize(V.map_east.xyz * xy.x + V.map_north.xyz * xy.y + V.map_up.xyz * sqrt(1.0 - dot(xy, xy)));
    let vel = textureSampleLevel(vel_tex, samp, uv_from_dir(p), 0.0).xy;
    let e = east_of(p);
    let v = vel.x * e + vel.y * cross(p, e);
    let a = smooth_sample(dye_a, uv_from_dir(normalize(p - v * (V.dt * V.blend))));
    let b = smooth_sample(dye_b, uv_from_dir(normalize(p + v * (V.dt * (1.0 - V.blend)))));
    let dye = mix(a, b, V.blend);
    textureStore(map_out, id.xy, vec4f(cloud_albedo(dye, p.z), cloud_height(dye)));
}

// Weather at a camera-relative position: rgb cloud colour, a cloud height.
fn weather(rel: vec3f) -> vec4f {
    let p = V.eye.xyz + rel;
    let xy = vec2f(dot(p, V.map_east.xyz), dot(p, V.map_north.xyz)) * V.map_east.w;
    return textureSampleLevel(map_tex, edge, xy * 0.5 + 0.5, 0.0);
}

// ------------------------------------------------------------------ clouds

fn noise(which: i32, rel: vec3f, lod: f32) -> vec4f {
    let n = V.noise[which];
    return textureSampleLevel(noise_tex, tile, n.xyz + rel * n.w, lod);
}

// Mip level at which noise `which` is resolved by a footprint.
fn noise_lod(which: i32, footprint: f32) -> f32 {
    return max(log2(footprint * V.noise[which].w * 128.0), 0.0);
}

const LAYER: f32 = 19.0;   // spacing of the tattered decks under the storms, in units

struct Deck {
    value: f32,      // > 0 inside cloud; roughly distance to the edge in units
    top: f32,        // local top of the upper deck
    thick: f32,      // density relative to a solid cloud
    rough: f32,      // how strongly turbulence carves this place
    level: f32,      // 0 ammonia, 1 brown middle deck, 2 water storms, 3 the last tatters below
    broad: f32,      // large-scale rising (+) or sinking (-) air
}

fn deck_shape(rel: vec3f, h_in: f32, height: f32, footprint: f32) -> Deck {
    let h = h_in / UNIT;
    let large = noise(0, rel, noise_lod(0, footprint));
    let broad = large.a - 0.5;
    // Seen from high up, the weather map's own swirls matter more than single towers.
    let aloft = smoothstep(7.0, 45.0, V.eye.w / UNIT);
    let veil = noise(1, rel, noise_lod(1, footprint));
    var billow = (veil.r - 0.5) * (1.0 - 0.72 * aloft);
    // Mostly gentle swells, with the occasional tower or chasm.
    let swell = broad * (5.5 + 22.0 * abs(broad)) * (1.0 - 0.7 * aloft);
    var top = mix(-4.4 - 1.5 * aloft, 1.1 + 1.4 * aloft, clamp(height * 1.05 - 0.12, 0.0, 1.15)) + swell;
    // The tallest towers flatten out below the ceiling.
    if top > 1.0 { top = 1.0 + 1.9 * (1.0 - exp((1.0 - top) / 1.9)); }
    var d: Deck;
    d.top = top;
    d.broad = broad;
    // Boiling where air rises, smooth sheets elsewhere: uniform lumps look artificial.
    let stormy = smoothstep(0.36, 0.66, large.g * 0.55 + large.r * 0.25 + height * 0.28);
    let high_up = smoothstep(3.0, 26.0, V.eye.w / UNIT);
    d.rough = mix(0.42 - 0.17 * high_up, 1.12 + 0.20 * high_up, stormy) * (1.0 - 0.42 * high_up) * (1.0 - 0.45 * aloft);
    // Cloud interiors are patchy: thin veils between dense cores.
    d.thick = mix(0.45, 1.0, smoothstep(0.44, 0.66, veil.g * 0.6 + large.b * 0.4));
    if h > -6.4 {
        // Towers grow where the weather map says air is rising.
        // Steeper above the top, so no puffs hang loose in the sky.
        let vertical = min((top - h) * select(0.55, 1.35, h > top), min((h + 4.9 + (large.b - 0.5) * 5.0 + broad * 3.0) * 0.62, (h + 6.4) * 1.6 - 1.3));
        billow *= mix(0.55, 1.1, stormy) * (1.0 - 0.75 * smoothstep(0.0, 1.6, h - top));
        d.value = min(vertical, 0.75) + billow * 2.8;
        d.level = 0.0;
    } else if h > -13.0 {
        let vertical = min((-7.6 + broad * 5.0 - h) * 0.6, (h + 12.4) * 0.8);
        d.value = min(vertical, 0.05) + billow * 4.0 - broad * 3.4;
        d.level = 1.0;
    } else if h < -32.0 {
        // Under the storms clouds are rare and thin, and dissolve as the gas around
        // them becomes as dense as they are.
        if h < -125.0 {
            d.value = -9.0;
            d.level = 3.0;
            return d;
        }
        let fading = smoothstep(34.0, 120.0, -h);
        d.rough *= 1.0 - 0.7 * fading;
        d.thick *= 1.0 - 0.75 * fading;
        let x = (-h - 32.0) / LAYER;
        let f = fract(x) * LAYER;
        let cover = fract(sin(floor(x) * 12.9898 + 4.1) * 43758.547);
        // Both ends of a layer reach the same value, so that no seam shows.
        let inside = smoothstep(0.0, 4.0, f) * (1.0 - smoothstep(LAYER - 4.0, LAYER, f));
        var vertical = min((f - 3.7 + broad * 6.0 * inside) * 0.45, (LAYER - 3.7 - f + (large.b - 0.5) * 7.0 * inside) * 0.45);
        d.value = min(vertical, mix(-1.5, -0.2, cover)) + billow * 5.4 + broad * 5.5 - 0.5 - 2.2 * fading;
        d.level = 3.0;
    } else {
        let vertical = min((-15.5 + broad * 7.0 - h) * 0.45, (h + 30.0) * 0.5);
        // Loose enough to leave caverns between the storm towers.
        d.value = min(vertical, -0.45) + billow * 5.2 + broad * 4.2;
        d.level = 2.0;
    }
    return d;
}

// Carves edges with turbulence down to a few thousandths of a unit. `base` is 0 at
// the bottom of a cloud and 1 at the top: tops are cauliflower, undersides ragged.
var<private> carved: f32;   // what the last `erode` removed; hollows are positive

fn erode(value: f32, rel: vec3f, footprint: f32, base: f32, strength: f32) -> f32 {
    carved = 0.0;
    // Only edges need fine structure; the interior is opaque anyway.
    if value > 1.5 { return value; }
    let mid = noise(3, rel, noise_lod(3, footprint));
    // Eddies fold the finer octaves over each other, which makes wisps.
    let curl = (vec3f(mid.a, mid.b, mid.g) - vec3f(0.5, 0.45, 0.45)) * 0.34 * UNIT;
    let small = noise(2, rel + curl, noise_lod(2, footprint));
    let billowy = 0.62 - (mid.r * 0.55 + mid.g * 0.45);
    let fine = 0.52 - (small.r * 0.6 + small.g * 0.4);
    let sign_ = mix(0.55, 1.0, smoothstep(0.1, 0.55, base));
    var rough = billowy * 1.7 + fine * 1.05 * sign_;
    let lod4 = noise_lod(5, footprint);
    if lod4 < 4.5 {
        let tiny = noise(5, rel + curl * 0.35, lod4);
        rough += (0.5 - (tiny.r * 0.5 + tiny.g * 0.5)) * 0.62 * sign_ * (1.0 - smoothstep(2.5, 4.5, lod4));
        let lod5 = noise_lod(6, footprint);
        if lod5 < 4.5 {
            rough += (0.5 - noise(6, rel, lod5).g) * 0.36 * (1.0 - smoothstep(2.5, 4.5, lod5));
        }
    }
    carved = rough * min(strength, 1.0);
    return value - (rough * strength + 0.10) * (1.0 - smoothstep(0.6, 1.5, value));
}

// 0 at the underside of whichever deck contains h, 1 at its top.
fn height_in_deck(deck: Deck, h: f32) -> f32 {
    let u = h / UNIT;
    if deck.level < 0.5 { return clamp((u + 5.4) / max(deck.top + 5.4, 0.5), 0.0, 1.0); }
    if deck.level < 1.5 { return clamp((u + 12.4) / 4.8, 0.0, 1.0); }
    if deck.level < 2.5 { return clamp((u + 30.0) / 14.0, 0.0, 1.0); }
    return clamp((15.0 - fract((-u - 32.0) / LAYER) * LAYER) / 11.0, 0.0, 1.0);
}

// Optical thickness of the ice cloud sheet above the towers. It is far thinner than
// a march step, so it is drawn as a surface, which keeps its fibres sharp.
const ICE: f32 = 3.4 * UNIT;

fn ice_sheet(rel: vec3f, footprint: f32) -> f32 {
    let n = V.noise[4];
    // The noise is stretched along the wind. Multipliers must stay whole numbers for
    // the wrapped eye position to line up.
    let q = n.xyz + rel * vec3f(1.0, 1.0, 3.6) * n.w;
    let lod = log2(footprint * n.w * 128.0);
    let broad = textureSampleLevel(noise_tex, tile, q, max(lod + 1.0, 0.0));
    let patchy = smoothstep(0.47, 0.72, broad.a * 0.7 + noise(0, rel, 1.0).a * 0.3);
    if patchy <= 0.0 { return 0.0; }
    let bend = vec3f(broad.b, broad.r, broad.g) * vec3f(0.6, 0.6, 1.5);
    let a = textureSampleLevel(noise_tex, tile, q * vec3f(2.0, 2.0, 4.0) + bend, max(lod + 3.0, 0.0)).a;
    let b = textureSampleLevel(noise_tex, tile, q * vec3f(5.0, 5.0, 11.0) + bend * 2.0, max(lod + 4.5, 0.0)).a;
    let c = textureSampleLevel(noise_tex, tile, q * vec3f(13.0, 13.0, 33.0) + bend * 4.0, max(lod + 6.0, 0.0)).a;
    let d = textureSampleLevel(noise_tex, tile, q * vec3f(41.0, 41.0, 97.0) + bend * 9.0, max(lod + 7.5, 0.0)).a;
    let fibre = a * 0.38 + b * 0.30 + c * 0.20 + d * 0.12;
    let near = 1.0 - smoothstep(8.0, 26.0, V.eye.w / UNIT);
    let streak = smoothstep(0.44, 0.68, fibre);
    return near * patchy * (0.10 + streak * streak) * 0.30;
}

fn sigma_of(level: f32) -> f32 { return max(9.0 - 3.3 * level, 1.7) / UNIT; }

fn altitude(d: vec3f, t: f32) -> f32 {
    // (|p|^2 - 1) / (|p| + 1), expanded so the large terms cancel exactly.
    let h = V.eye.w;
    let n = 2.0 * h + h * h + 2.0 * t * dot(V.eye.xyz, d) + t * t * dot(d, d);
    return n / (sqrt(1.0 + n) + 1.0);
}

const LIGHT_STEPS: array<f32, 6> = array(0.055, 0.24, 0.80, 2.0, 4.4, 8.5);

// Optical depth of cloud towards the sun.
fn shadow_erode(value: f32, rel: vec3f, footprint: f32, strength: f32) -> f32 {
    let mid = noise(3, rel, noise_lod(3, footprint));
    let small = noise(2, rel, noise_lod(2, footprint));
    let rough = (0.62 - (mid.r * 0.55 + mid.g * 0.45)) * 1.7 + (0.52 - (small.r * 0.6 + small.g * 0.4)) * 1.05;
    return value - (rough * strength + 0.10) * (1.0 - smoothstep(0.6, 1.5, value));
}

fn cloud_shadow(rel: vec3f, h: f32, height: f32, sun: vec3f, mu: f32, first: i32, footprint: f32) -> f32 {
    let fine_shadows = footprint < 0.03 * UNIT && first == 0;
    var tau = 0.0;
    var from_ = 0.0;
    for (var i = first; i < 6; i += 1 + first) {
        let s = LIGHT_STEPS[i] * UNIT;
        let q = rel + sun * s;
        let deck = deck_shape(q, h + s * mu, height, s * 0.35);
        var v = deck.value - 0.10;
        // The nearest samples see fine structure, so small lumps shade themselves.
        if i < 2 && v > -0.4 && v < 1.5 && fine_shadows { v = shadow_erode(deck.value, q, max(s * 0.12, footprint), deck.rough); }
        tau += clamp(v * 1.9, 0.0, 1.0) * deck.thick * sigma_of(deck.level) * (s * 1.35 - from_);
        from_ = s * 1.35;
    }
    return tau;
}

// ------------------------------------------------------------- the hot depths

// Kelvin at a depth: a stretched version of Jupiter's adiabat, from the freezing cloud
// tops past room temperature in the water storms to 6000 K where hydrogen turns to metal.
fn temperature(u: f32) -> f32 {
    if u < 32.0 { return 165.0 + 6.9 * max(u, 0.0); }
    return 385.0 * exp(2.746 * pow((u - 32.0) / 168.0, 0.82));
}

// Black-body light at red, green and blue wavelengths, on the scale where a sunlit cloud
// is about 1. The constants are Planck's law relative to the surface of the sun.
fn glow(kelvin: f32) -> vec3f {
    let x = min(vec3f(23587.0, 26160.0, 30942.0) / kelvin, vec3f(80.0));
    return vec3f(7.29e7, 1.144e8, 2.634e8) / (exp(x) - 1.0) / V.sun.w;
}

// Share of the light above the storms that is left at a depth. The gas gets denser all
// the way down, so each unit takes more than the one before.
fn sunken(u: f32) -> f32 {
    let x = max(u - 17.0, 0.0);
    return exp2(-min(0.12 * x + 0.02 * x * x, 100.0));
}

// What the clouds are made of, going down: salts, then silicates.
fn condensate(u: f32) -> vec3f {
    return mix(vec3f(0.66, 0.64, 0.62), vec3f(0.52, 0.41, 0.33), smoothstep(65.0, 95.0, u));
}

// How far gas has become liquid at a depth: 0 is gas, 1 behaves like a liquid.
fn liquid(u: f32) -> f32 { return smoothstep(62.0, 165.0, u); }

// Distance over which the gas, then the fluid, swallows light, in units.
fn clarity(u: f32) -> f32 {
    return 7.5 * exp(-2.0 * pow(clamp((u - 46.0) / 154.0, 0.0, 1.0), 0.8));
}

// Slow currents in the dense fluid, like ink in water: x is how warm and clear the
// place is, y marks the thin sheets where two currents slide past each other.
fn currents(rel: vec3f, up: vec3f, footprint: f32) -> vec2f {
    let drift = up * (V.time * 0.035 * UNIT);
    let size = 1.0 / V.noise[0].w;
    let a = noise(0, rel - drift, noise_lod(0, footprint)).a - 0.5;
    let b = noise(0, rel + vec3f(0.37, 0.61, 0.23) * size, noise_lod(0, footprint)).a - 0.5;
    let warp = vec3f(a, b, a - b) * 26.0 * UNIT;
    let c = noise(1, rel + warp + drift, noise_lod(1, footprint)).a;
    let fold = warp * 0.4 + vec3f(c - 0.5, b, 0.5 - c) * 5.0 * UNIT;
    let d = noise(3, rel + fold, noise_lod(3, footprint)).a;
    let body = smoothstep(0.41, 0.60, c * 0.62 + d * 0.22 + (a + 0.5) * 0.16);
    let e = (c + (d - 0.5) * 0.22 - 0.5) / 0.022;
    return vec2f(body, exp(-e * e));
}

// Light reaching the metal along `r`: the glow of the slightly cooler fluid above it.
fn glow_around(rel: vec3f, r: vec3f, up: vec3f) -> vec3f {
    let rise = clamp(dot(r, up), 0.0, 1.0);
    let near = noise(1, rel + r * 3.0 * UNIT, 2.0).a;
    let far = noise(0, rel + r * 14.0 * UNIT, 1.0).a;
    let warm = smoothstep(0.42, 0.60, near * 0.55 + far * 0.45);
    return glow(temperature(SEA - 6.0 * rise) * (0.86 + 0.15 * warm));
}

fn metal_height(q: vec3f, lod: f32) -> f32 {
    return noise(1, q, lod).a + 0.20 * noise(3, q, lod + 1.7).a;
}

// Liquid metallic hydrogen, seen through the last of the fluid above it. Like mercury
// it is all mirror: its look is nothing but the bent reflection of its surroundings.
fn metal(rel: vec3f, dir: vec3f, dist: f32) -> vec3f {
    let up = normalize(V.eye.xyz + rel);
    let a = normalize(cross(up, vec3f(0.31, 0.17, 0.93)));
    let b = cross(up, a);
    let slant = max(-dot(dir, up), 0.03);
    let lod = noise_lod(1, dist * V.pixel / sqrt(slant));

    // Heavy, smooth swells, drawn out into streaks by the currents.
    let size = 1.0 / V.noise[0].w;
    let wa = noise(0, rel, 0.0).a - 0.5;
    let wb = noise(0, rel + vec3f(0.37, 0.61, 0.23) * size, 0.0).a - 0.5;
    let warp = (a * wa + b * wb) * 30.0 * UNIT;
    let q = rel * 0.8 + rel * 0.2 + warp + (up + a * 0.5) * (V.time * 0.05 * UNIT);
    let e = 0.9 * UNIT;
    let h = metal_height(q, lod);
    let slope = vec2f(metal_height(q + a * e, lod) - h, metal_height(q + b * e, lod) - h) * 1.15;
    let n = normalize(up - a * slope.x - b * slope.y);
    var r = reflect(dir, n);
    r = normalize(r + up * max(0.03 - dot(r, up), 0.0) * 1.2);
    let facing = clamp(-dot(dir, n), 0.0, 1.0);
    let mirror = mix(vec3f(0.86, 0.87, 0.90), vec3f(1.0), pow(1.0 - facing, 5.0));
    // What it does not reflect it emits, being as hot as everything else here.
    let own = glow(temperature(SEA));
    let bright = 0.72 * mirror;
    let shine = bright * glow_around(rel, r, up) + (1.0 - bright) * own;

    // Where the change to metal is not complete the sheen fades into dark fluid.
    let turned = smoothstep(0.30, 0.56, h * 0.6 + (wa + 0.5) * 0.4);
    return mix(own * 0.9, shine, 0.25 + 0.75 * turned);
}

// ----------------------------------------------------------------- raymarch

fn interleaved(p: vec2f, frame: u32) -> f32 {
    let q = p + 5.588238 * f32(frame % 64u);
    return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8)
fn raymarch(@builtin(global_invocation_id) id: vec3u) {
    if any(vec2f(id.xy) >= V.size) { return; }
    let ndc = ((vec2f(id.xy) + 0.5 + V.jitter) / V.size * 2.0 - 1.0) * vec2f(1.0, -1.0);
    let dir = normalize(V.fwd.xyz + V.right.xyz * (ndc.x * V.tan.x) + V.up.xyz * (ndc.y * V.tan.y));
    let squash = vec3f(1.0, 1.0, 1.0 / (1.0 - OBLATENESS));
    let d = dir * squash;
    let sun = normalize(V.sun.xyz * squash);

    let shell = sphere(V.eye.xyz, d, 1.0 + CEILING);
    let bottom = sphere(V.eye.xyz, d, 1.0 + FLOOR);
    var t = max(shell.x, 0.0);
    var t_end = min(shell.y, FAR);
    if bottom.x <= bottom.y && bottom.x > 0.0 { t_end = min(t_end, bottom.x); }
    if shell.x > shell.y || shell.y <= 0.0 {
        textureStore(color_out, id.xy, vec4f(0.0, 0.0, 0.0, 1.0));
        textureStore(depth_out, id.xy, vec4f(FAR));
        return;
    }

    let cos_sun = dot(dir, V.sun.xyz);
    let g0 = 0.72 * hg(cos_sun, 0.62) + 0.28 * hg(cos_sun, -0.22);
    let g1 = 0.72 * hg(cos_sun, 0.36) + 0.28 * hg(cos_sun, -0.13);
    let g2 = 0.8 + 0.2 * g1;
    let fog_phase = 0.55 * hg(cos_sun, 0.76) + 0.45 * hg(cos_sun, 0.1);

    let rnd = interleaved(vec2f(id.xy), V.frame);
    var light = vec3f(0.0);
    var through = 1.0;
    var depth = 0.0;
    var weight = 0.0;
    var last_air = vec3f(0.0);
    var shadow_cloud = 0.0;
    var shadow_air = 0.0;
    var hollow = 1.0;
    var bounce = 0.0;
    var cloud_lit = -9;
    var air_lit = -9;
    // Where the ray crosses the ice sheet: once from below, twice from above.
    let sheet = sphere(V.eye.xyz, d, 1.0 + ICE);
    let ice_phase = 0.70 * hg(cos_sun, 0.72) + 0.55 * hg(cos_sun, 0.15);
    // Structures far down are bigger and hazier, so steps can be longer.
    let sunk = smoothstep(22.0, 50.0, -V.eye.w / UNIT);
    let soft = 1.0 + 1.2 * smoothstep(35.0, 80.0, -V.eye.w / UNIT);
    let hits_metal = bottom.x <= bottom.y && bottom.x > 0.0;
    // Deep down it gets hotter so fast that even a trace of what lies below shows.
    let opaque = select(0.006, 0.0002, V.eye.w < -30.0 * UNIT);
    for (var i = 0; i < 380; i++) {
        // Steps lengthen as the cloud in front hides more of what lies behind.
        let fine = max(mix(0.034, 0.055, sunk) * UNIT, t * mix(0.0062, 0.0125, sunk)) * (1.0 + 2.2 * (1.0 - through)) * soft;
        var ds = fine;
        // Jitter inside each step; accumulation over frames removes the noise.
        let ts = t + fine * rnd;
        let rel = d * ts;
        let h = altitude(d, ts);
        let footprint = max(ts * V.pixel, 0.0006 * UNIT);
        let m = weather(rel);
        var deck = deck_shape(rel, h, m.a, footprint);
        carved = 0.0;
        let clearance = -0.35 - deck.value;
        // Structure behind thick cloud need not be as fine.
        if deck.value > -0.35 { deck.value = erode(deck.value, rel, footprint / (0.12 + 0.88 * through), height_in_deck(deck, h), deck.rough); }
        // Inside a solid cloud nothing would be visible at all, so it thins out around
        // the camera and turbulence opens rifts in it.
        let rift = clamp(1.0 - 1.5 * carved, 0.12, 1.7);
        let clearing = mix(0.035, 1.0, smoothstep(0.15, 3.2, ts / UNIT));
        let cavity = clamp(1.0 - 0.95 * carved, 0.35, 1.5);
        // Open air: leap by the clearance to where edges may begin. Leaps differ
        // between pixels, or their ends would draw contour lines on the clouds.
        if clearance > 0.0 { ds = max(fine, min(clearance * 0.50 * UNIT, fine * 11.0) * (0.7 + 0.3 * rnd)); }

        // Edges soften with depth, as cloud and gas become alike.
        let dens = clamp(deck.value * mix(3.4, 0.7, smoothstep(34.0, 110.0, -h / UNIT)), 0.0, 1.0);
        let depth_u = -h / UNIT;
        let sigma_c = dens * deck.thick * sigma_of(deck.level) * clearing * mix(rift, 1.0, clearing);
        // Gas and fine haze thicken steadily with depth.
        let fog = exp(clamp(depth_u / 6.5, -3.0, 1.0) + 0.35 * clamp(depth_u / 6.5 - 1.0, 0.0, 6.0));
        // Below the storms the gas is dry and clears again, then slowly closes in.
        var sigma_f = fog / (95.0 * UNIT) * (1.0 - smoothstep(2.5, 4.5, -depth_u));
        sigma_f = mix(sigma_f, 1.0 / (clarity(depth_u) * UNIT), smoothstep(24.0, 46.0, depth_u));
        let wet = liquid(depth_u);
        var flow = vec2f(0.5, 0.0);
        if wet > 0.0 {
            flow = currents(rel, normalize(V.eye.xyz + rel), footprint);
            sigma_f *= mix(1.0, 0.22 + 2.3 * (1.0 - flow.x) * (1.0 - flow.x) + 3.2 * flow.y, wet);
        }
        let sigma = sigma_c + sigma_f;
        // Thin veils need no more samples than their opacity can show.
        if sigma_c > 0.0 { ds = clamp(0.22 / sigma, fine, fine * 5.0); }
        // The fluid has structure everywhere, so do not leap across it.
        if wet > 0.0 { ds = min(ds, max(fine, mix(6.0, 0.16, sqrt(wet)) * UNIT + t * 0.03)); }
        ds = min(ds, t_end - t);

        if sigma * ds > 1e-5 {
            let p = V.eye.xyz + rel;
            let mu = dot(p, sun) / length(p);
            // Little daylight gets below the water storms.
            let day = smoothstep(-0.10, 0.10, mu) * sunken(depth_u);
            let matters = day * V.exposure > 0.002;
            // Sunlight that got down here crossed haze that eats blue first.
            let over = 0.085 * fog / max(mu + 0.12, 0.12);
            let gas = exp(-min(over, 30.0) * vec3f(0.62, 1.0, 1.50)) * day;
            // Light varies slowly along the ray, so not every step looks for the sun.
            var shadow = 0.0;
            if dens > 0.0 {
                if matters && i - cloud_lit >= select(3, select(2, 1, through > 0.6), through > 0.25) {
                    shadow_cloud = cloud_shadow(rel, h, m.a, sun, mu, 0, footprint);
                }
                shadow = shadow_cloud;
            } else {
                if matters && i - air_lit >= 5 {
                    shadow_air = cloud_shadow(rel, h, m.a, sun, mu, 1, footprint);
                    air_lit = i;
                }
                shadow = shadow_air;
            }

            // The shadow march is short, so stand in for the decks further overhead.
            let roof = 0.7 * smoothstep(4.5, 8.0, depth_u) + 1.9 * smoothstep(10.0, 15.0, depth_u)
                     + 1.6 * smoothstep(15.0, 23.0, depth_u);
            shadow += roof * 1.1;

            let open = exp(-max(deck.top - h / UNIT, 0.0) * 0.30);
            // Hollows see less sky: this shapes clouds that the sun does not reach.
            if dens > 0.0 && i - cloud_lit >= select(3, select(2, 1, through > 0.6), through > 0.25) {
                let lift = p / length(p);
                let a = deck_shape(rel + lift * 0.45 * UNIT, h + 0.45 * UNIT, m.a, 0.12 * UNIT).value;
                let b = deck_shape(rel + lift * 1.5 * UNIT, h + 1.5 * UNIT, m.a, 0.4 * UNIT).value;
                hollow = exp(-1.1 * clamp(a, 0.0, 1.2) - 0.8 * clamp(b, 0.0, 1.2));
                // Undersides catch light thrown back up by the deck below.
                let under = deck_shape(rel - lift * 0.8 * UNIT, h - 0.8 * UNIT, m.a, 0.25 * UNIT).value;
                bounce = exp(-1.7 * clamp(under + 0.25, 0.0, 1.6));
                cloud_lit = i;
            }
            let high = exp(-min(0.05 * fog, 20.0) * vec3f(0.7, 1.0, 1.5));
            let ambient = day * high * exp(-0.50 * roof) * mix(vec3f(0.24, 0.20, 0.155), vec3f(0.36, 0.41, 0.50), open) * (0.35 + 0.65 * open)
                        * (0.35 + 0.65 * clamp(mu * 2.5, 0.0, 1.0))
                        // At night there are only the moons.
                        + MOONLIGHT * sunken(depth_u) * high * exp(-0.50 * roof) * (0.35 + 0.65 * open);

            // Deeper decks are progressively browner.
            let stain = pow(vec3f(0.80, 0.62, 0.47), vec3f(clamp((depth_u - 3.0) / 7.0, 0.0, 1.6)));
            let albedo = mix(m.rgb * stain, condensate(depth_u), smoothstep(28.0, 42.0, depth_u));

            // Three octaves of ever more diffuse light stand in for multiple scattering.
            let beam = 1.05 * g0 * exp(-shadow) + 0.52 * g1 * exp(-shadow * 0.33) + 0.34 * g2 * exp(-shadow * 0.085)
                     + 0.085 * exp(-shadow * 0.018);
            // Light that has bounced more has taken on more of the cloud's colour.
            let tint = mix(albedo * (0.35 + 0.65 * albedo), albedo, exp(-shadow * 0.25));
            let below = day * high * vec3f(0.150, 0.118, 0.086) * exp(-0.30 * roof) * bounce * bounce;
            var cloud = tint * (gas * beam * 0.86 * (0.55 + 0.45 * hollow) * mix(1.0, cavity, 0.35)
                      + (ambient * 1.45 * (0.06 + 0.94 * hollow) + below) * cavity * mix(1.9, 0.62, deck.thick));
            // Clear gas scatters blue; haze further down turns it to amber.
            let murk = mix(vec3f(0.66, 0.80, 1.0), vec3f(0.92, 0.80, 0.64), smoothstep(-2.5, 5.0, depth_u));
            var air = murk * (gas * fog_phase * exp(-shadow * 0.5) * 0.72 + ambient * 0.62);

            // Everything glows with its own temperature. Clouds also catch the glow of the
            // hotter gas below them and, less, of the cooler gas above.
            // The currents' differences in temperature are exaggerated; true ones, a tiny
            // fraction of a percent, would leave nothing but an even glare.
            if depth_u > 34.0 {
                let reach = clarity(depth_u);
                let kelvin = temperature(depth_u) * (1.0 + mix(0.05 * deck.broad, 0.17 * (flow.x - 0.5) - 0.05 * flow.y, wet));
                let own = glow(kelvin);
                let under = glow(temperature(depth_u + reach));
                let over_ = glow(temperature(depth_u - reach));
                cloud += (1.0 - albedo) * own + albedo * 0.5 * (under * bounce * bounce + over_ * hollow) * cavity;
                air += mix(own, 0.5 * (under + over_), 0.3);
            }
            last_air = air;

            for (var k = 0; k < 2; k++) {
                if V.flash[k].w > 0.0 {
                    let r = length(rel - V.flash[k].xyz) / UNIT;
                    let bolt = V.flash[k].w * sunken(depth_u) * vec3f(0.62, 0.72, 1.0) * exp(-r * 0.20) / (0.8 + r * r * 0.30);
                    cloud += bolt;
                    air += bolt * 0.35;
                }
            }

            let through_step = exp(-sigma * ds);
            let gain = through * (1.0 - through_step);
            light += gain * (cloud * sigma_c + air * sigma_f) / sigma;
            depth += gain * ts;
            weight += gain;
            through *= through_step;
        }
        for (var k = 0; k < 2; k++) {
            let at = sheet[k];
            if at > t && at <= t + ds && sheet.x <= sheet.y {
                let q = d * at;
                let up = (V.eye.xyz + q) / (1.0 + ICE);
                let slant = max(abs(dot(up, d)), 0.10);
                let tau = ice_sheet(q, at * V.pixel / sqrt(slant)) / slant;
                let mu = dot(up, sun);
                let day = smoothstep(-0.12, 0.08, mu);
                let shine = vec3f(0.97, 0.97, 1.0) * day * (ice_phase * exp(-vec3f(0.04, 0.09, 0.17) / max(mu + 0.1, 0.1))
                         + vec3f(0.17, 0.20, 0.26)) + MOONLIGHT;
                let kept = exp(-tau);
                light += through * (1.0 - kept) * shine;
                through *= kept;
            }
        }
        t += ds;
        if t >= t_end || through < opaque { break; }
    }
    if hits_metal && t >= t_end && through >= opaque {
        light += through * metal(d * t_end, dir, t_end);
        depth += through * t_end;
        weight += through;
        through = 0.0;
    }
    // Rays that never leave the atmosphere end in the haze.
    let deep = sphere(V.eye.xyz, d, 0.985);
    let ground = sphere(V.eye.xyz, d, 1.0);
    if (ground.x <= ground.y && ground.x > 0.0) || (deep.x <= deep.y && deep.y > 0.0) || V.eye.w < -0.03 {
        light += through * last_air;
        through = 0.0;
    }
    if through < 0.006 { through = 0.0; }
    textureStore(color_out, id.xy, vec4f(min(light * V.sun.w * V.exposure, vec3f(60.0)), through));
    // Mostly clear pixels follow the sky, not the thin haze in front of it.
    textureStore(depth_out, id.xy, vec4f(select(FAR, depth / max(weight, 1e-4), weight > 0.15)));
}

// ------------------------------------------------------------------ resolve

fn sharp_history(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(history_tex));
    let x = uv * size;
    let c = floor(x - 0.5) + 0.5;
    let f = x - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let wm = w1 + w2;
    let a = (c - 1.0) / size;
    let m = (c + w2 / wm) / size;
    let b = (c + 2.0) / size;
    // The four corner taps carry almost no weight and are dropped.
    let s = textureSampleLevel(history_tex, edge, m, 0.0) * wm.x * wm.y
          + textureSampleLevel(history_tex, edge, vec2f(a.x, m.y), 0.0) * w0.x * wm.y
          + textureSampleLevel(history_tex, edge, vec2f(b.x, m.y), 0.0) * w3.x * wm.y
          + textureSampleLevel(history_tex, edge, vec2f(m.x, a.y), 0.0) * wm.x * w0.y
          + textureSampleLevel(history_tex, edge, vec2f(m.x, b.y), 0.0) * wm.x * w3.y;
    return s / (wm.x * wm.y + (w0.x + w3.x) * wm.y + wm.x * (w0.y + w3.y));
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
    let full = vec2f(textureDimensions(color_out));
    let uv = (vec2f(id.xy) + 0.5) / full;
    // Position among this frame's jittered samples.
    let x = uv * V.size - 0.5 - V.jitter;
    let near = clamp(round(x), vec2f(0.0), V.size - 1.0);
    let off = x - near;

    // Only part of the texture is in use when the resolution has been turned down.
    let now = textureSampleLevel(color_tex, edge, clamp(x + 0.5, vec2f(0.5), V.size - 0.5) / vec2f(textureDimensions(color_tex)), 0.0);
    var mean = vec4f(0.0);
    var square = vec4f(0.0);
    var depth = FAR;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let q = vec2i(clamp(near + vec2f(f32(i), f32(j)), vec2f(0.0), V.size - 1.0));
            let c = textureLoad(color_tex, q, 0);
            mean += c / 9.0;
            square += c * c / 9.0;
            depth = min(depth, textureLoad(depth_tex, q, 0).r);
        }
    }

    let ndc = (uv * 2.0 - 1.0) * vec2f(1.0, -1.0);
    let dir = normalize(V.fwd.xyz + V.right.xyz * (ndc.x * V.tan.x) + V.up.xyz * (ndc.y * V.tan.y));
    let rel = dir * depth + V.moved.xyz;
    let z = dot(rel, V.prev_fwd.xyz);
    let prev = vec2f(dot(rel, V.prev_right.xyz) / V.prev_tan.x, dot(rel, V.prev_up.xyz) / V.prev_tan.y) / z;
    let prev_uv = (prev * vec2f(1.0, -1.0)) * 0.5 + 0.5;

    var result = now;
    if V.moved.w > 0.5 && z > 0.0 && all(prev_uv >= vec2f(0.0)) && all(prev_uv <= vec2f(1.0)) {
        let sd = sqrt(max(square - mean * mean, vec4f(0.0)));
        let history = clamp(sharp_history(prev_uv) * vec4f(vec3f(V.exposed), 1.0), mean - sd * 1.6, mean + sd * 1.6);
        // Trust samples that landed near this pixel more.
        let alpha = mix(0.025, 0.13, exp(-dot(off, off) * 7.0));
        result = mix(history, now, alpha);
    }
    textureStore(color_out, id.xy, max(result, vec4f(0.0)));
}
