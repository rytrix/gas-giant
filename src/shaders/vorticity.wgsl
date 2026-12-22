// Quasi-geostrophic potential vorticity on the sphere.
//
//   Dq/Dt = -drag * q' + forcing,     q = f + zeta_jets + q',
//   (laplacian - 1/Ld^2) psi = q',    (u', v') = (-dpsi/dlat, dpsi/dlon / cos lat)
//
// The Poisson problem is solved exactly: FFT in longitude, then one tridiagonal
// system in latitude per wavenumber. The poles need no special treatment.

// const W, H and LOG_W are prepended by sim.rs to suit the GPU.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> lat_table: array<Lat>;
@group(0) @binding(2) var<storage, read> q_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> spec: array<vec2f>;
@group(0) @binding(5) var<storage, read> twiddle: array<vec2f>;
@group(0) @binding(6) var<storage, read> tridiag: array<vec2f>;
@group(0) @binding(7) var<storage, read> lower: array<f32>;
@group(0) @binding(8) var vel_tex: texture_2d<f32>;
@group(0) @binding(9) var vel_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var samp: sampler;
@group(0) @binding(11) var noise_vol: texture_3d<f32>;
@group(0) @binding(12) var noise_samp: sampler;

fn lat_of_row(j: u32) -> f32 { return ((f32(j) + 0.5) / f32(H) - 0.5) * PI; }

fn lat_at(v: f32) -> Lat {
    let n = arrayLength(&lat_table);
    let x = clamp(v, 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(x), n - 2u);
    let f = x - f32(i);
    let a = lat_table[i];
    let b = lat_table[i + 1u];
    return Lat(mix(a.u, b.u, f), mix(a.pv, b.pv, f), mix(a.band, b.band, f),
               mix(a.turb, b.turb, f), mix(a.festoon, b.festoon, f), 0.0, 0.0, 0.0);
}

// Row/column wrap: crossing a pole lands on the opposite meridian.
fn cell(i_in: i32, j_in: i32) -> u32 {
    var i = i_in;
    var j = j_in;
    if j < 0 { j = -1 - j; i += i32(W / 2u); }
    if j >= i32(H) { j = 2 * i32(H) - 1 - j; i += i32(W / 2u); }
    return u32(j) * W + (u32(i + i32(4u * W)) & (W - 1u));
}

fn cubic(f: f32) -> vec4f {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4f(-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0,
                 -1.5 * f3 + 2.0 * f2 + 0.5 * f, 0.5 * f3 - 0.5 * f2);
}

fn sample_q(uv: vec2f) -> f32 {
    let x = uv * vec2f(f32(W), f32(H)) - 0.5;
    let b = vec2i(floor(x));
    let f = x - floor(x);
    let wx = cubic(f.x);
    let wy = cubic(f.y);
    var s = 0.0;
    for (var j = 0; j < 4; j++) {
        var r = 0.0;
        for (var i = 0; i < 4; i++) {
            r += wx[i] * q_in[cell(b.x + i - 1, b.y + j - 1)];
        }
        s += wy[j] * r;
    }
    return s;
}

fn velocity(p: vec3f) -> vec3f {
    let v = textureSampleLevel(vel_tex, samp, uv_from_dir(p), 0.0).xy;
    let e = east_of(p);
    return v.x * e + v.y * cross(p, e);
}

@compute @workgroup_size(8, 8)
fn advect(@builtin(global_invocation_id) id: vec3u) {
    let lat = lat_of_row(id.y);
    let lon = ((f32(id.x) + 0.5) / f32(W) - 0.5) * TAU;
    let p = dir_from_lonlat(lon, lat);
    let here = lat_at((f32(id.y) + 0.5) / f32(H));

    let mid = normalize(p - 0.5 * P.dt * velocity(p));
    let uv = uv_from_dir(normalize(p - P.dt * velocity(mid)));
    var q = sample_q(uv) + lat_at(uv.y).pv - here.pv;
    q *= exp(-P.drag * P.dt);

    // Convection: small-scale stirring, white in time.
    let o = random_offset(P.step, 1u);
    let n = 0.9 * fast_noise(p * 24.0 + o).x + 0.8 * fast_noise(p * 52.0 + o.yzx).y
          + 0.7 * fast_noise(p * 120.0 + o.zxy).z + 0.6 * fast_noise(p * 260.0 + o.xzy).w;
    q += P.forcing * sqrt(P.dt) * here.turb * n;

    for (var s = 0u; s < P.storm_count; s++) {
        let st = P.storms[s];
        let d = ellipse_distance(p, st.xy, st.z, 1.3);
        q += st.w * P.dt * exp(-d * d);
    }

    // The great spot is held against slow erosion by nudging its core.
    let d = ellipse_distance(p, P.spot.xy, P.spot.z, P.spot_aspect);
    let core = 1.0 - smoothstep(0.75, 1.15, d);
    q = mix(q, P.spot.w * (0.55 + 0.45 * smoothstep(0.0, 0.9, d)), core * (1.0 - exp(-2.5 * P.dt)));

    // Anticyclonic debris collecting around it would slowly bloat the vortex.
    let moat = smoothstep(1.15, 1.45, d) * (1.0 - smoothstep(2.0, 2.8, d));
    q -= max(q, 0.0) * moat * (1.0 - exp(-P.spot_moat * P.dt));

    q_out[id.y * W + id.x] = clamp(q, -400.0, 400.0);
}

// Every line is shared by 256 invocations.
const PER: u32 = W / 256u;
var<workgroup> line: array<vec2f, W>;

fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// In-place radix-2; `line` must hold bit-reversed input.
fn fft_line(li: u32, conj: f32) {
    workgroupBarrier();
    for (var s = 0u; s < LOG_W; s++) {
        let half = 1u << s;
        for (var k = 0u; k < PER / 2u; k++) {
            let b = li * (PER / 2u) + k;
            let lo = b & (half - 1u);
            let i0 = ((b >> s) << (s + 1u)) | lo;
            let i1 = i0 + half;
            let tw = twiddle[lo << (LOG_W - 1u - s)] * vec2f(1.0, conj);
            let t = cmul(tw, line[i1]);
            let a = line[i0];
            line[i0] = a + t;
            line[i1] = a - t;
        }
        workgroupBarrier();
    }
}

fn bitrev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOG_W); }

@compute @workgroup_size(256)
fn fft_forward(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let row = wid.x * W;
    for (var k = 0u; k < PER; k++) {
        let i = li * PER + k;
        line[bitrev(i)] = vec2f(q_in[row + i], 0.0);
    }
    fft_line(li, 1.0);
    for (var k = 0u; k < PER; k++) {
        let i = li * PER + k;
        spec[row + i] = line[i] / f32(W);
    }
}

// Thomas algorithm; the elimination factors are precomputed in f64.
@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let m = min(i, W - i);
    var d = vec2f(0.0);
    for (var j = 0u; j < H; j++) {
        d = (spec[j * W + i] - lower[j] * d) * tridiag[m * H + j].y;
        spec[j * W + i] = d;
    }
    for (var j = H - 1u; j > 0u; j--) {
        d = spec[(j - 1u) * W + i] - tridiag[m * H + j - 1u].x * d;
        spec[(j - 1u) * W + i] = d;
    }
}

@compute @workgroup_size(256)
fn fft_inverse(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let row = wid.x * W;
    for (var k = 0u; k < PER; k++) {
        let i = li * PER + k;
        line[bitrev(i)] = spec[row + i];
    }
    fft_line(li, -1.0);
    for (var k = 0u; k < PER; k++) {
        let i = li * PER + k;
        spec[row + i] = line[i];
    }
}

fn psi(i: i32, j: i32) -> f32 { return spec[cell(i, j)].x; }

@compute @workgroup_size(8, 8)
fn derive_velocity(@builtin(global_invocation_id) id: vec3u) {
    let i = i32(id.x);
    let j = i32(id.y);
    let dlat = PI / f32(H);
    let dlon = TAU / f32(W);
    // Fourth-order central differences.
    let dy = (8.0 * (psi(i, j + 1) - psi(i, j - 1)) - (psi(i, j + 2) - psi(i, j - 2))) / (12.0 * dlat);
    let dx = (8.0 * (psi(i + 1, j) - psi(i - 1, j)) - (psi(i + 2, j) - psi(i - 2, j))) / (12.0 * dlon);
    let u = lat_at((f32(id.y) + 0.5) / f32(H)).u - dy;
    let v = dx / cos(lat_of_row(id.y));
    textureStore(vel_out, id.xy, vec4f(clamp(vec2f(u, v), vec2f(-8.0), vec2f(8.0)), q_in[id.y * W + id.x], 0.0));
}
