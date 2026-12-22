// Lays the resolved cloud volume over the sky and planet.

struct Overlay { weight: f32, _a: f32, _b: f32, _c: f32 }

@group(0) @binding(0) var<uniform> O: Overlay;
@group(0) @binding(1) var volume: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

// Blended as: src.rgb + dst.rgb * src.a
@fragment
fn overlay(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let v = textureLoad(volume, vec2i(pos.xy), 0);
    return vec4f(v.rgb * O.weight, mix(1.0, v.a, O.weight));
}
