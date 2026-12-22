struct Params {
    dt: f32,
    time: f32,
    step: u32,
    drag: f32,
    forcing: f32,
    inject: f32,
    storm_count: u32,
    spot_aspect: f32,
    spot_moat: f32,
    row_offset: u32,   // first cloud-map row of this slice
    _pad1: f32,
    _pad2: f32,
    // lon, lat, semi-axis (radians), vorticity amplitude
    spot: vec4f,
    // lon, lat, radius, signed strength
    storms: array<vec4f, 16>,
}

// Latitude profiles built on the CPU (see profile.rs).
struct Lat {
    u: f32,        // zonal wind
    pv: f32,       // potential vorticity of the undisturbed jets
    band: f32,     // cloud colour: 0 = bright zone, 1 = dark belt
    turb: f32,     // how convective the latitude is
    festoon: f32,  // blue-grey hot spot source
    _a: f32, _b: f32, _c: f32,
}

fn random_offset(step: u32, salt: u32) -> vec3f {
    return hash3(vec3u(step, salt, 77u)) * 512.0;
}

// Displacement from `center` in units of the radius, stretched east-west.
fn ellipse_distance(p: vec3f, lonlat: vec2f, radius: f32, aspect: f32) -> f32 {
    let c = dir_from_lonlat(lonlat.x, lonlat.y);
    if dot(p, c) < 0.5 { return 1e3; }
    let e = east_of(c);
    let n = cross(c, e);
    return length(vec2f(dot(p, e) / aspect, dot(p, n))) / radius;
}

// Value noise from a tiling random volume: one fetch instead of eight hashes.
// Only used where every step draws a fresh offset, so the tiling never shows.
fn fast_noise(p: vec3f) -> vec4f {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return textureSampleLevel(noise_vol, noise_samp, (i + u + 0.5) / 64.0, 0.0) * 2.0 - 1.0;
}
