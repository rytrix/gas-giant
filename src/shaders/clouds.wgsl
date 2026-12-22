// Cloud appearance and geometry shared by the orbital and in-atmosphere renderers.

const OBLATENESS: f32 = 0.065;

// Near and far hit distances for a sphere at the origin; x > y means a miss.
fn sphere(o: vec3f, d: vec3f, r: f32) -> vec2f {
    let a = dot(d, d);
    let b = dot(o, d);
    // Perpendicular offset form, well conditioned for distant cameras.
    let perp = o - d * (b / a);
    let h = r * r - dot(perp, perp);
    if h < 0.0 { return vec2f(1.0, -1.0); }
    let s = sqrt(h / a);
    return vec2f(-b / a - s, -b / a + s);
}

fn hg(c: f32, g: f32) -> f32 {
    return (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5);
}

fn srgb(r: f32, g: f32, b: f32) -> vec3f { return pow(vec3f(r, g, b) / 255.0, vec3f(2.2)); }

fn cloud_albedo(d: vec4f, sin_lat: f32) -> vec3f {
    let zone = srgb(236.0, 231.0, 220.0);
    let cream = srgb(221.0, 203.0, 175.0);
    let tan_ = srgb(196.0, 166.0, 134.0);
    let brown = srgb(157.0, 118.0, 92.0);
    let umber = srgb(116.0, 86.0, 71.0);
    // Thick bright cloud covers the chromophores beneath it.
    let c = clamp(d.r - 0.55 * (d.g - 0.5), 0.0, 1.0) * 4.0;
    var col = mix(zone, cream, smoothstep(0.0, 1.0, c));
    col = mix(col, tan_, smoothstep(1.0, 2.0, c));
    col = mix(col, brown, smoothstep(2.0, 3.0, c));
    col = mix(col, umber, smoothstep(3.0, 4.0, c));

    let polar = smoothstep(0.62, 0.93, abs(sin_lat));
    let lum = dot(col, vec3f(0.2126, 0.7152, 0.0722));
    col = mix(col, mix(vec3f(lum), srgb(148.0, 146.0, 146.0), 0.5) * vec3f(0.80, 0.83, 0.88), polar * 0.75);

    let red = mix(srgb(206.0, 155.0, 116.0), srgb(158.0, 86.0, 56.0), smoothstep(0.35, 0.95, d.b));
    col = mix(col, red, smoothstep(0.05, 0.75, d.b) * 0.92);
    col = mix(col, srgb(108.0, 112.0, 120.0), smoothstep(0.1, 0.9, d.a) * 0.8);
    return col * (1.0 + 0.85 * (d.g - 0.5));
}

fn cloud_height(d: vec4f) -> f32 { return (1.0 - d.r) * 0.45 + d.g - 0.35 * d.a + 0.3 * d.b; }
