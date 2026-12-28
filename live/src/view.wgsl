struct Item {
    dst: vec4<f32>,
    src: vec4<f32>,
    clip: vec4<f32>,
    params: vec4<f32>,
    flags: vec4<u32>,
};

struct View {
    size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> items: array<Item>;
@group(0) @binding(2) var t_in: texture_2d<f32>;
@group(0) @binding(3) var t_out: texture_2d<f32>;
@group(0) @binding(4) var t_raw: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) index: u32,
};

@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VsOut {
    let it = items[i];
    var corners = array<vec2<f32>, 6>(
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0));
    let c = corners[v];
    let p = it.clip.xy + c * it.clip.zw;
    var o: VsOut;
    o.pos = vec4(p.x / view.size.x * 2.0 - 1.0, 1.0 - p.y / view.size.y * 2.0, 0.0, 1.0);
    o.index = i;
    return o;
}

fn inferno(x: f32) -> vec3<f32> {
    let t = clamp(x, 0.0, 1.0);
    let c0 = vec3(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
    let c1 = vec3(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
    let c2 = vec3(11.60249308247187, -3.972853965665698, -15.9423941062914);
    let c3 = vec3(-41.70399613139459, 17.43639888205313, 44.35414519872813);
    let c4 = vec3(77.162935699427, -33.40235894210092, -81.80730925738993);
    let c5 = vec3(-71.31942824499214, 32.62606426397723, 73.20951985803202);
    let c6 = vec3(25.13112622477341, -12.24266895238567, -23.07032500287172);
    return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), vec3(0.0), vec3(1.0));
}

fn texel(it: Item, q: vec2<i32>) -> vec3<f32> {
    let lim = vec2<i32>(it.src.zw) - vec2(1);
    let l = clamp(q, vec2(0), lim);
    let step = i32(it.flags.z);
    let p = vec2<i32>(it.src.xy) + vec2(l.x * step, l.y);
    switch it.flags.x {
        case 0u: { return textureLoad(t_in, p, 0).rgb; }
        case 1u: { return textureLoad(t_out, p, 0).rgb; }
        case 2u: { return textureLoad(t_raw, p, 0).rgb; }
        default: {
            let d = min(abs(textureLoad(t_out, p, 0).rgb - textureLoad(t_in, p, 0).rgb) * 4.0, vec3(1.0));
            return inferno(dot(d, vec3(0.299, 0.587, 0.114)));
        }
    }
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return select(hi, lo, c < vec3(0.04045));
}

fn sample_scaled(it: Item, uv: vec2<f32>, dst: vec2<f32>, nearest: bool) -> vec3<f32> {
    let src = it.src.zw;
    if (nearest) {
        return texel(it, vec2<i32>(floor(uv * src)));
    }
    // Sharp bilinear: integer nearest pre-scale followed by bilinear resampling.
    let k = max(floor(dst / src), vec2(1.0));
    let virt = src * k;
    let s = clamp(uv * virt - 0.5, vec2(0.0), virt - 1.0);
    let i0 = floor(s);
    let i1 = min(i0 + 1.0, virt - 1.0);
    let f = s - i0;
    let a = vec2<i32>(floor(i0 / k));
    let b = vec2<i32>(floor(i1 / k));
    let top = mix(texel(it, a), texel(it, vec2(b.x, a.y)), f.x);
    let bot = mix(texel(it, vec2(a.x, b.y)), texel(it, b), f.x);
    return mix(top, bot, f.y);
}

// One pixel of the output canvas at the selected resolution, rounded to 8 bits like the pipeline.
fn canvas_px(it: Item, q: vec2<f32>) -> vec3<f32> {
    let size = it.params.xy;
    let p = clamp(q, vec2(0.0), size - 1.0);
    let c = sample_scaled(it, (p + 0.5) / size, size, it.flags.y == 0u);
    return round(c * 255.0) / 255.0;
}

fn canvas_sample(it: Item, uv: vec2<f32>) -> vec3<f32> {
    let size = it.params.xy;
    let scale = it.dst.zw / size;
    if (abs(scale.x - 1.0) < 1e-3 && abs(scale.y - 1.0) < 1e-3) {
        return canvas_px(it, floor(uv * size));
    }
    if (scale.x < 1.0 && scale.y < 1.0) {
        let n = clamp(vec2<i32>(ceil(1.0 / scale)), vec2(1), vec2(3));
        let foot = 1.0 / scale;
        let origin = uv * size - foot * 0.5;
        var acc = vec3(0.0);
        for (var y = 0; y < n.y; y++) {
            for (var x = 0; x < n.x; x++) {
                let o = (vec2<f32>(f32(x), f32(y)) + 0.5) / vec2<f32>(n) * foot;
                acc += canvas_px(it, floor(origin + o));
            }
        }
        return acc / f32(n.x * n.y);
    }
    if (it.flags.y == 0u) {
        return canvas_px(it, floor(uv * size));
    }
    let k = max(floor(scale), vec2(1.0));
    let virt = size * k;
    let s = clamp(uv * virt - 0.5, vec2(0.0), virt - 1.0);
    let i0 = floor(s);
    let i1 = min(i0 + 1.0, virt - 1.0);
    let f = s - i0;
    let a = floor(i0 / k);
    let b = floor(i1 / k);
    let top = mix(canvas_px(it, a), canvas_px(it, vec2(b.x, a.y)), f.x);
    let bot = mix(canvas_px(it, vec2(a.x, b.y)), canvas_px(it, b), f.x);
    return mix(top, bot, f.y);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let it = items[in.index];
    let frag = in.pos.xy - view.size.zw;
    let uv = (frag - it.dst.xy) / it.dst.zw;
    let src = it.src.zw;
    let scale = it.dst.zw / src;
    var c: vec3<f32>;
    if (it.params.x > 0.0) {
        c = canvas_sample(it, uv);
    } else if (scale.x < 1.0 && scale.y < 1.0) {
        // Downscaling: average a few taps over the covered area.
        let n = clamp(vec2<i32>(ceil(1.0 / scale)), vec2(1), vec2(4));
        let foot = 1.0 / scale;
        let origin = uv * src - foot * 0.5;
        var acc = vec3(0.0);
        for (var y = 0; y < n.y; y++) {
            for (var x = 0; x < n.x; x++) {
                let o = (vec2<f32>(f32(x), f32(y)) + 0.5) / vec2<f32>(n) * foot;
                acc += texel(it, vec2<i32>(floor(origin + o)));
            }
        }
        c = acc / f32(n.x * n.y);
    } else {
        c = sample_scaled(it, uv, it.dst.zw, it.flags.y == 0u);
    }
    if (it.flags.w == 1u) {
        c = to_linear(c);
    }
    return vec4(c, 1.0);
}
