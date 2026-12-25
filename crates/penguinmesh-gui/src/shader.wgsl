// Shaders of the 3D view: shaded surface, ridge lines, corner points.
// Colors are computed in linear RGB and written sRGB-encoded, which is what
// both egui and PNG files expect of an 8-bit image.

struct Globals {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,            // xyz: camera position, w: 1; or, for an
                               // orthographic view, the direction
                               // towards the camera, w: 0
    viewport: vec4<f32>,       // x, y: size in pixels; z: near plane distance;
                               // w: the patch pointed at, plus one (0: none)
    style: vec4<f32>,          // x: draw triangle edges; y: color by patch;
                               // z: patches are selected (see `selected`);
                               // w: hovered ridge (-1: none)
    sizes: vec4<f32>,          // x: ridge width; y: highlighted ridge width;
                               // z: corner size; w: mesh point size (pixels)
    surface_color: vec4<f32>,
    back_color: vec4<f32>,     // tint of triangles seen from the inside
    edge_color: vec4<f32>,     // a: strength of the triangle edges
    ridge_color: vec4<f32>,
    selected_color: vec4<f32>,
    hovered_color: vec4<f32>,
    corner_color: vec4<f32>,
    vertex_color: vec4<f32>,   // mesh points shown while drawing
    // Planes that the view is cut at: nothing is drawn where the product
    // of xyz and the position is larger than w. All zero for none.
    cuts: array<vec4<f32>, 3>,
}

@group(0) @binding(0) var<uniform> g: Globals;
// One bit for every patch, set for the selected ones: the words of 32
// bits are the texels of a texture, row by row. (A texture, and not a
// storage buffer, which WebGL does not have.)
@group(0) @binding(1) var selected: texture_2d<u32>;

fn is_selected(patch_id: f32) -> bool {
    if (patch_id < 0.0) {
        return false;
    }
    let i = u32(patch_id + 0.5);
    let word = i / 32u;
    let size = textureDimensions(selected);
    if (word >= size.x * size.y) {
        return false;
    }
    let texel = textureLoad(selected, vec2<u32>(word % size.x, word / size.x), 0);
    return ((texel.r >> (i % 32u)) & 1u) == 1u;
}

// Lines and points lie exactly on the surface. Pulling them slightly towards
// the camera keeps them from flickering against it.
fn towards_eye(p: vec3<f32>, amount: f32) -> vec3<f32> {
    return p + (g.eye.xyz - p * g.eye.w) * amount;
}

// Whether a position lies on the side of a plane of `g.cuts` that is not
// drawn.
fn cut_away(p: vec3<f32>) -> bool {
    return dot(g.cuts[0].xyz, p) > g.cuts[0].w
        || dot(g.cuts[1].xyz, p) > g.cuts[1].w
        || dot(g.cuts[2].xyz, p) > g.cuts[2].w;
}

fn encode(linear: vec3<f32>) -> vec4<f32> {
    let low = linear * 12.92;
    let high = 1.055 * pow(linear, vec3<f32>(1.0 / 2.4)) - 0.055;
    return vec4<f32>(select(high, low, linear <= vec3<f32>(0.0031308)), 1.0);
}

// ---------------------------------------------------------------- surface

struct SurfaceIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,   // a: opacity of the part
    @location(3) bary: vec3<f32>,
    @location(4) patch_id: f32,      // -1 for none
}

struct SurfaceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) bary: vec3<f32>,
    @location(4) @interpolate(flat) patch_id: f32,
}

@vertex
fn surface_vs(in: SurfaceIn) -> SurfaceOut {
    var out: SurfaceOut;
    out.clip = g.view_proj * vec4<f32>(in.position, 1.0);
    out.world = in.position;
    out.normal = in.normal;
    out.color = in.color;
    out.bary = in.bary;
    out.patch_id = in.patch_id;
    return out;
}

@fragment
fn surface_fs(in: SurfaceOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (cut_away(in.world)) {
        discard;
    }
    // Headlight: the light sits at the camera, so nothing visible is unlit.
    let n = normalize(in.normal);
    let v = normalize(g.eye.xyz - in.world * g.eye.w);
    let diffuse = abs(dot(n, v));

    // Color by patch switches the colors of the faces of patches only: a
    // cell of the volume mesh or of the layers (no patch) keeps its own,
    // which tells its quality or that it is of the layers.
    var base = in.color.rgb;
    if (in.patch_id >= 0.0) {
        base = mix(g.surface_color.rgb, in.color.rgb, g.style.y);
    }
    // While patches are selected, they keep their colors and the others
    // are faded toward gray, so that the selection stands out without
    // hiding the colors of the patches; a line goes round it (renderer.rs).
    // With Color by patch off, the selected ones are tinted too. The
    // patch pointed at is tinted in the color of what is pointed at, and
    // nothing else changes for it: the picture stays still while the
    // pointer passes over patches.
    if (in.patch_id >= 0.0) {
        if (g.style.z > 0.5) {
            if (is_selected(in.patch_id)) {
                base = mix(base, g.selected_color.rgb, 0.35 * (1.0 - g.style.y));
            } else {
                base = mix(base, g.surface_color.rgb, 0.75);
            }
        }
        if (g.viewport.w > 0.5 && abs(in.patch_id - (g.viewport.w - 1.0)) < 0.5) {
            base = mix(base, g.hovered_color.rgb, 0.5);
        }
    }
    if (!front) {
        base = mix(base, g.back_color.rgb, 0.65);
    }
    var color = base * (0.32 + 0.68 * diffuse);

    // Triangle edges from barycentric coordinates: each coordinate is zero
    // on one edge, and fwidth gives its change per pixel, so the line stays
    // about one pixel wide at any zoom.
    if (g.style.x > 0.5) {
        let width = fwidth(in.bary) * 1.2;
        let a = smoothstep(vec3<f32>(0.0), width, in.bary);
        let edge = 1.0 - min(a.x, min(a.y, a.z));
        color = mix(color, g.edge_color.rgb, edge * g.edge_color.a);
    }
    return vec4<f32>(encode(color).rgb, in.color.a);
}

// ------------------------------------------------------------------ lines
// One instance per ridge segment, drawn as a rectangle of constant width in
// pixels, because the GPU has no wide lines.

struct LineIn {
    @location(0) a: vec3<f32>,
    @location(1) b: vec3<f32>,
    @location(2) ridge: f32,   // ridge index, -2 for a path being drawn,
                               // -3 for a selected ridge, -4 for an edge of
                               // layers, -5 for an edge where layers end,
                               // -6 for a mark of where something is wrong,
                               // -7 and -8 for edges of layers that do not
                               // fit each other, -9 for a ridge with a fan
                               // of the volume layers, -10 for one that
                               // could have one, -11 for the one pointed
                               // at, -12 for a selected one, -13 for a
                               // ridge linked to a selected one, -14 for
                               // the line round selected patches
}

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) world: vec3<f32>,
    // Pixels along the segment from its start, and the length of a dash
    // and the gap after it: 0 for a line drawn whole. The pixels are to
    // grow evenly across the screen, not with the depth: they are given
    // multiplied by the w of the position (x) with that w (y), and x / y
    // is the number of pixels. (WebGL has no interpolation that leaves
    // out the depth.)
    @location(2) dash: vec2<f32>,
    @location(3) @interpolate(flat) period: f32,
}

@vertex
fn line_vs(@builtin(vertex_index) index: u32, in: LineIn) -> LineOut {
    // Two triangles: along is 0 at a and 1 at b, side is -1 or +1.
    var along_of = array<f32, 6>(0.0, 1.0, 1.0, 0.0, 1.0, 0.0);
    var side_of = array<f32, 6>(-1.0, -1.0, 1.0, -1.0, 1.0, 1.0);
    let along = along_of[index];
    let side = side_of[index];

    var color = g.ridge_color.rgb;
    var width = g.sizes.x;
    if (abs(in.ridge - g.style.w) < 0.5) {
        color = g.hovered_color.rgb;
        width = g.sizes.y;
    }
    var lift = 0.003;
    if (in.ridge < -1.5) {
        color = g.hovered_color.rgb;
        width = g.sizes.y;
        lift = 0.005; // a path being drawn stays above existing ridges
    }
    if (in.ridge < -2.5) {
        color = g.selected_color.rgb;
        lift = 0.004;
    }
    // Edges of layers lie under the ridges, in the orange of 0xff8a3d.
    if (in.ridge < -3.5) {
        color = vec3<f32>(1.0, 0.254, 0.047);
        width = g.sizes.x * 0.45;
        lift = 0.002;
    }
    if (in.ridge < -4.5) {
        width = g.sizes.x * 0.8;
    }
    // Marks of where something is wrong lie over everything, in red.
    if (in.ridge < -5.5) {
        color = vec3<f32>(1.0, 0.02, 0.02);
        width = g.sizes.x * 0.8;
        lift = 0.006;
    }

    // Layers that do not fit the layers they meet are drawn as layers,
    // each as it would be alone, in the red of what is wrong.
    if (in.ridge < -6.5) {
        color = vec3<f32>(1.0, 0.02, 0.02);
        width = g.sizes.x * 0.45;
        lift = 0.002;
    }
    if (in.ridge < -7.5) {
        width = g.sizes.x * 0.8;
    }

    // Ridges of fans of the volume layers, thinner than ridges, as they
    // lie on the cells that are looked at: in the blue of ridges, those
    // with a fan whole and those that could have one dashed, the one
    // pointed at whole and wider. The selected ones are amber, as the
    // reds are where the layers cannot be made, and lie over those.
    var period = 0.0;
    if (in.ridge < -8.5) {
        color = g.ridge_color.rgb;
        width = g.sizes.x * 0.6;
        lift = 0.004;
    }
    if (in.ridge < -9.5) {
        period = g.sizes.x * 3.0;
    }
    if (in.ridge < -10.5) {
        width = g.sizes.x * 1.4;
        period = 0.0;
    }
    if (in.ridge < -11.5) {
        color = g.hovered_color.rgb;
        width = g.sizes.x * 1.2;
        lift = 0.007;
    }
    // Ridges linked to a selected one: dashed, in the color of the
    // selection.
    if (in.ridge < -12.5) {
        color = g.selected_color.rgb;
        width = g.sizes.x;
        lift = 0.004;
        period = g.sizes.x * 3.0;
    }
    // The line round selected patches: wide, and over the grid points,
    // which would hide it.
    if (in.ridge < -13.5) {
        lift = 0.0055;
        period = 0.0;
        width = g.sizes.x * 1.8;
        lift = 0.0075;
    }
    // The line round the patch whose row is pointed at: over that of the
    // selected ones.
    if (in.ridge < -14.5) {
        color = g.hovered_color.rgb;
        width = g.sizes.x * 1.2;
        lift = 0.006;
    }

    var ca = g.view_proj * vec4<f32>(towards_eye(in.a, lift), 1.0);
    var cb = g.view_proj * vec4<f32>(towards_eye(in.b, lift), 1.0);

    var out: LineOut;
    out.color = color;
    out.world = mix(in.a, in.b, along);
    out.period = period;

    // Clip against the near plane; w is the distance in front of the camera.
    let near = g.viewport.z;
    if (ca.w < near && cb.w < near) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0); // outside the view: discarded
        return out;
    }
    if (ca.w < near) {
        ca = mix(ca, cb, (near - ca.w) / (cb.w - ca.w));
    } else if (cb.w < near) {
        cb = mix(cb, ca, (near - cb.w) / (ca.w - cb.w));
    }

    let half_viewport = 0.5 * g.viewport.xy;
    let pa = ca.xy / ca.w * half_viewport;
    let pb = cb.xy / cb.w * half_viewport;
    var dir = pb - pa;
    let len = length(dir);
    if (len > 1e-6) {
        dir = dir / len;
    } else {
        dir = vec2<f32>(1.0, 0.0);
    }
    let normal = vec2<f32>(-dir.y, dir.x);

    // Extend both ends by half the width so that consecutive segments overlap.
    let c = mix(ca, cb, along);
    let pixel = mix(pa, pb, along)
        + normal * side * 0.5 * width
        + dir * (along * 2.0 - 1.0) * 0.5 * width;
    out.clip = vec4<f32>(pixel / half_viewport * c.w, c.z, c.w);
    out.dash = vec2<f32>(along * len * c.w, c.w);
    return out;
}

@fragment
fn line_fs(in: LineOut) -> @location(0) vec4<f32> {
    if (cut_away(in.world)) {
        discard;
    }
    if (in.period > 0.0 && fract(in.dash.x / in.dash.y / in.period) > 0.6) {
        discard;
    }
    return encode(in.color);
}

// ----------------------------------------------------------------- points
// One instance per point, drawn as a disc of constant size in pixels.
// kind 0: corner of the ridge graph; 1: mesh point; 2: marker of the draw tool;
// 3: grid point on a ridge.

struct PointOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) kind: f32,
    @location(2) world: vec3<f32>,
}

@vertex
fn point_vs(
    @builtin(vertex_index) index: u32,
    @location(0) position: vec3<f32>,
    @location(1) kind: f32,
) -> PointOut {
    var corner_of = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let uv = corner_of[index];
    var size = g.sizes.z;
    var lift = 0.006;
    if (kind > 0.5) {
        size = g.sizes.w;
        lift = 0.002;
    }
    if (kind > 1.5) {
        size = g.sizes.z * 1.5;
        lift = 0.008;
    }
    if (kind > 2.5) {
        size = g.sizes.z * 0.7;
        lift = 0.005;
    }
    let c = g.view_proj * vec4<f32>(towards_eye(position, lift), 1.0);
    var out: PointOut;
    out.uv = uv;
    out.kind = kind;
    out.world = position;
    out.clip = vec4<f32>(c.xy + uv * size / g.viewport.xy * c.w, c.z, c.w);
    return out;
}

@fragment
fn point_fs(in: PointOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    if (r > 1.0 || cut_away(in.world)) {
        discard;
    }
    if (in.kind > 0.5 && in.kind < 1.5) {
        return encode(g.vertex_color.rgb);
    }
    // Dark rim around a light disc, readable on any surface color.
    var fill = g.corner_color.rgb;
    if (in.kind > 1.5) {
        fill = g.hovered_color.rgb;
    }
    if (in.kind > 2.5) {
        fill = vec3<f32>(0.10, 0.80, 0.45);
    }
    let rim = smoothstep(0.55, 0.75, r);
    return encode(mix(fill, g.ridge_color.rgb * 0.35, rim));
}
