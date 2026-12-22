// Tiling 3D noise for the cloud volume, built once at start-up.
//   r: billowy Perlin-Worley   g, b: finer Worley octaves   a: smooth Perlin

@group(0) @binding(0) var noise_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var mip_src: texture_3d<f32>;

fn wrap(c: vec3i, period: i32) -> vec3i { return ((c % period) + period) % period; }

fn worley(p: vec3f, period: i32) -> f32 {
    let x = p * f32(period);
    let c = vec3i(floor(x));
    let f = fract(x);
    var best = 1.0;
    for (var k = -1; k <= 1; k++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let o = vec3i(i, j, k);
                let r = vec3f(o) + hash3(vec3u(wrap(c + o, period) + period * 131)) - f;
                best = min(best, dot(r, r));
            }
        }
    }
    return 1.0 - sqrt(best);
}

fn perlin(p: vec3f, period: i32) -> f32 {
    let x = p * f32(period);
    let c = vec3i(floor(x));
    let f = fract(x);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var s = 0.0;
    for (var i = 0; i < 8; i++) {
        let o = vec3i(i & 1, (i >> 1) & 1, i >> 2);
        let w = mix(1.0 - u, u, vec3f(o));
        s += w.x * w.y * w.z * grad3(wrap(c + o, period) + period * 57, f - vec3f(o));
    }
    return 1.5 * s;
}

fn worley_fbm(p: vec3f, f: i32) -> f32 {
    return worley(p, f) * 0.60 + worley(p, f * 2) * 0.27 + worley(p, f * 4) * 0.13;
}

@compute @workgroup_size(4, 4, 4)
fn generate(@builtin(global_invocation_id) id: vec3u) {
    let p = (vec3f(id) + 0.5) / vec3f(textureDimensions(noise_out));
    let smooth_ = 0.5 + 0.75 * (perlin(p, 3) * 0.6 + perlin(p, 7) * 0.28 + perlin(p, 14) * 0.14);
    let fine = 0.5 + 0.75 * (perlin(p, 4) * 0.55 + perlin(p, 8) * 0.28 + perlin(p, 16) * 0.17);
    let w = worley_fbm(p, 4);
    let billow = clamp(mix(w, fine, 0.38) * 1.35 - 0.16, 0.0, 1.0);
    textureStore(noise_out, id, clamp(vec4f(billow, worley_fbm(p, 8), worley_fbm(p, 16), smooth_), vec4f(0.0), vec4f(1.0)));
}

@compute @workgroup_size(4, 4, 4)
fn shrink(@builtin(global_invocation_id) id: vec3u) {
    var s = vec4f(0.0);
    for (var i = 0u; i < 8u; i++) {
        s += textureLoad(mip_src, id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), 0);
    }
    textureStore(noise_out, id, s / 8.0);
}
