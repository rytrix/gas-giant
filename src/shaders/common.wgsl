// Shared by every shader: constants, sphere mapping, hashing and noise.
// Planet frame: +z is the north pole. Maps are equirectangular, row 0 = south pole.

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;

fn dir_from_lonlat(lon: f32, lat: f32) -> vec3f {
    let c = cos(lat);
    return vec3f(c * cos(lon), c * sin(lon), sin(lat));
}

fn east_of(p: vec3f) -> vec3f {
    let l = max(length(p.xy), 1e-6);
    return vec3f(-p.y / l, p.x / l, 0.0);
}

fn uv_from_dir(p: vec3f) -> vec2f {
    // atan2 keeps latitude accurate at the poles, where asin(z) loses precision.
    let lat = atan2(p.z, length(p.xy));
    return vec2f(atan2(p.y, p.x) / TAU + 0.5, lat / PI + 0.5);
}

fn pcg3(v_in: vec3u) -> vec3u {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

fn hash3(v: vec3u) -> vec3f {
    return vec3f(pcg3(v)) * (1.0 / 4294967296.0);
}

fn grad3(c: vec3i, f: vec3f) -> f32 {
    let g = hash3(bitcast<vec3u>(c)) * 2.0 - 1.0;
    return dot(g, f);
}

// Gradient noise, roughly in [-1, 1].
fn noise3(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let o = vec2i(0, 1);
    return 1.5 * mix(
        mix(mix(grad3(i, f), grad3(i + o.yxx, f - vec3f(1.0, 0.0, 0.0)), u.x),
            mix(grad3(i + o.xyx, f - vec3f(0.0, 1.0, 0.0)), grad3(i + o.yyx, f - vec3f(1.0, 1.0, 0.0)), u.x), u.y),
        mix(mix(grad3(i + o.xxy, f - vec3f(0.0, 0.0, 1.0)), grad3(i + o.yxy, f - vec3f(1.0, 0.0, 1.0)), u.x),
            mix(grad3(i + o.xyy, f - vec3f(0.0, 1.0, 1.0)), grad3(i + o.yyy, f - vec3f(1.0, 1.0, 1.0)), u.x), u.y),
        u.z);
}

// Light of Jupiter's big moons on its night side, as a share of sunlight: a fifth of a
// full moon on Earth.
const MOONLIGHT: f32 = 1e-5;
