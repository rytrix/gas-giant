// High-resolution cloud tracers carried by the simulated wind.
//   r: band colour (0 zone .. 1 belt)   g: cloud texture / brightness, centred on 0.5
//   b: red chromophore                  a: blue-grey cloud-free hot spots

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> lat_table: array<Lat>;
@group(0) @binding(2) var vel_tex: texture_2d<f32>;
@group(0) @binding(3) var dye_in: texture_2d<f32>;
@group(0) @binding(4) var dye_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var samp: sampler;
@group(0) @binding(8) var noise_vol: texture_3d<f32>;
@group(0) @binding(9) var noise_samp: sampler;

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

fn velocity(p: vec3f) -> vec3f {
    let v = textureSampleLevel(vel_tex, samp, uv_from_dir(p), 0.0).xy;
    let e = east_of(p);
    return v.x * e + v.y * cross(p, e);
}

// Catmull-Rom from nine bilinear taps: keeps filaments sharp under repeated advection.
fn sample_dye(uv: vec2f, size: vec2f) -> vec4f {
    let x = uv * size;
    let c = floor(x - 0.5) + 0.5;
    let f = x - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (c - 1.0) / size;
    let t12 = (c + w2 / w12) / size;
    let t3 = (c + 2.0) / size;
    var s = vec4f(0.0);
    s += textureSampleLevel(dye_in, samp, vec2f(t0.x, t0.y), 0.0) * w0.x * w0.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t12.x, t0.y), 0.0) * w12.x * w0.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t3.x, t0.y), 0.0) * w3.x * w0.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t0.x, t12.y), 0.0) * w0.x * w12.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t12.x, t12.y), 0.0) * w12.x * w12.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t3.x, t12.y), 0.0) * w3.x * w12.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t0.x, t3.y), 0.0) * w0.x * w3.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t12.x, t3.y), 0.0) * w12.x * w3.y;
    s += textureSampleLevel(dye_in, samp, vec2f(t3.x, t3.y), 0.0) * w3.x * w3.y;
    return s;
}

fn relax(tau: f32) -> f32 { return 1.0 - exp(-P.dt / tau); }

fn band_target(p: vec3f, v: f32) -> f32 {
    let wobble = 0.010 * noise3(p * vec3f(5.0, 5.0, 14.0)) + 0.005 * noise3(p * vec3f(17.0, 17.0, 40.0));
    return lat_at(v + wobble / PI).band;
}

@compute @workgroup_size(8, 8)
fn init(@builtin(global_invocation_id) id: vec3u) {
    let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(dye_out));
    let p = dir_from_lonlat((uv.x - 0.5) * TAU, (uv.y - 0.5) * PI);
    textureStore(dye_out, id.xy, vec4f(band_target(p, uv.y), 0.5, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn advect(@builtin(global_invocation_id) slice: vec3u) {
    let id = vec3u(slice.x, slice.y + P.row_offset, 0u);
    let size = vec2f(textureDimensions(dye_out));
    let uv0 = (vec2f(id.xy) + 0.5) / size;
    let p = dir_from_lonlat((uv0.x - 0.5) * TAU, (uv0.y - 0.5) * PI);
    let here = lat_at(uv0.y);

    let mid = normalize(p - 0.5 * P.dt * velocity(p));
    let uv = uv_from_dir(normalize(p - P.dt * velocity(mid)));
    var d = sample_dye(uv, vec2f(textureDimensions(dye_in)));

    // Sinking (cyclonic) air clears to brown, rising anticyclones whiten.
    let q = textureSampleLevel(vel_tex, samp, uv0, 0.0).z;
    let anticyclone = -q * sign(uv0.y - 0.5) * smoothstep(0.02, 0.06, abs(uv0.y - 0.5));
    let lift = clamp(anticyclone / 45.0, -1.0, 1.0);

    d.r = mix(d.r, clamp(band_target(p, uv0.y) - 0.45 * lift, 0.0, 1.0), relax(3.2));
    d.g = mix(d.g, 0.5 + 0.12 * lift, relax(2.2));
    d.b = mix(d.b, 0.0, relax(6.0));
    d.a = mix(d.a, 0.0, relax(1.6));

    // Fresh condensate at every scale; shear then draws it into filaments.
    let o = random_offset(P.step, 2u);
    let coarse = fast_noise(p * 13.0 + o);
    let n = 0.8 * coarse.x + 0.8 * fast_noise(p * 37.0 + o.zxy).y
          + 0.65 * fast_noise(p * 110.0 + o.yzx).z + 0.45 * fast_noise(p * 290.0 + o.zyx).w
          + 0.32 * fast_noise(p * 760.0 + o.xyz).x;
    let amp = P.inject * sqrt(P.dt) * (0.35 + here.turb);
    d.g += amp * n;
    d.r += 0.35 * amp * (coarse.y + fast_noise(p * 37.0 + o.xzy).z);

    // Hot spots: a wave train on the edge of the equatorial jet, trailing festoons.
    let lon = (uv0.x - 0.5) * TAU;
    let x = lon - 1.02 * P.time;
    let wave = 0.5 + 0.5 * sin(11.0 * x + 1.3 * sin(2.0 * x + 0.4));
    d.a += here.festoon * smoothstep(0.55, 1.0, wave) * P.dt * 2.6;

    for (var s = 0u; s < P.storm_count; s++) {
        let st = P.storms[s];
        let e = ellipse_distance(p, st.xy, st.z, 1.3);
        let k = exp(-e * e * 1.6) * P.dt * 5.0 * min(abs(st.w) / 40.0, 1.0);
        d.g += k * 0.5 * (1.0 - d.g);
        d.r -= k * 0.8 * d.r;
    }

    let e = ellipse_distance(p, P.spot.xy, P.spot.z, P.spot_aspect);
    let red = 1.0 - smoothstep(0.8, 1.15, e);
    d.b = mix(d.b, 0.86, red * relax(0.9)) + red * amp * 1.5 * (coarse.z + n);
    // Pale collar that isolates the spot from the belt.
    let collar = smoothstep(1.1, 1.3, e) * (1.0 - smoothstep(1.4, 1.75, e));
    d.r = mix(d.r, 0.08, collar * relax(1.2));

    // Dither below half-float precision so slow relaxation does not stall.
    let r = hash3(vec3u(id.xy, P.step)) - 0.5;
    d += vec4f(r, r.x + r.y) * vec4f(4.8e-4);
    textureStore(dye_out, id.xy, clamp(d, vec4f(0.0), vec4f(1.0)));
}

@group(0) @binding(6) var mip_src: texture_2d<f32>;
@group(0) @binding(7) var mip_dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3u) {
    let b = id.xy * 2u;
    let s = textureLoad(mip_src, b, 0) + textureLoad(mip_src, b + vec2u(1u, 0u), 0)
          + textureLoad(mip_src, b + vec2u(0u, 1u), 0) + textureLoad(mip_src, b + vec2u(1u, 1u), 0);
    textureStore(mip_dst, id.xy, s * 0.25);
}
