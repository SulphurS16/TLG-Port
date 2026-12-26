// What the programs of this crate share: the table, memory by address, a picture's numbers.
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_image_load_formatted : require

layout(set = 0, binding = 0) uniform texture2D images[];
layout(set = 0, binding = 2) uniform image2D stores[];

// How a picture is seen (`camera.comp` writes it).
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Camera {
    vec4 world0, world1, world2; // from the view to the world, in rows; x to the right, y up, z ahead
    vec4 back0, back1, back2;    // from this view to the last picture's
    vec4 lens;                   // 1/A, 1/B, Q, Qn of the projection: clip = (A x, B y, Q z - Qn, z)
    vec4 before;                 // A and B of the last picture; its shift in pixels
    vec4 light;                  // toward the light; how far from the eye shadows are wanted (0: none)
    vec2 shift;                  // of this picture, in pixels
    uint fresh;                  // 1: nothing is known of a picture before
    uint pad;
};
// A picture (`light.rs` writes it).
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Frame {
    Camera c;
    uint64_t tree;
    uvec2 size;
    uint depth;                  // places in the table
    uint normals;                // in the world, 0 to 1 for -1 to 1
    float none;                  // the depth where nothing is
    uint number;                 // counts pictures
    uint rays;                   // of a point's occlusion
    float reach;                 // of these, in metres
    float width;                 // the sine of half the light's width
    float far;                   // how far off things cast shadows
    uint pad0, pad1;
};

vec3 to_world(Frame f, vec3 v) { return vec3(dot(f.c.world0.xyz, v), dot(f.c.world1.xyz, v), dot(f.c.world2.xyz, v)); }
vec3 eye(Frame f) { return vec3(f.c.world0.w, f.c.world1.w, f.c.world2.w); }

// How far along the view a depth is.
float far_of(Frame f, float d) {
    float q = f.c.lens.z - d;
    return f.c.lens.w / (abs(q) < 1e-9 ? (q < 0.0 ? -1e-9 : 1e-9) : q);
}
float depth_at(Frame f, ivec2 p) { return texelFetch(images[f.depth], p, 0).r; }
// Nothing is there.
bool nothing(Frame f, float d) { return f.none > 0.5 ? d >= f.none : d <= f.none; }

// The point a pixel shows, in view space. `p` in whole pixels of the picture.
vec3 view_of(Frame f, vec2 p, float z) {
    vec2 at = (p + 0.5 - f.c.shift) * 2.0 / vec2(f.size);
    return vec3((at.x - 1.0) * f.c.lens.x * z, (1.0 - at.y) * f.c.lens.y * z, z);
}
vec3 point(Frame f, ivec2 p) {
    p = clamp(p, ivec2(0), ivec2(f.size) - 1);
    return view_of(f, vec2(p), far_of(f, depth_at(f, p)));
}
// Where a point of this camera's was in the last picture, in pixels; how far along that view.
vec3 was_at(Frame f, vec3 v) {
    vec4 p = vec4(v, 1.0);
    vec3 w = vec3(dot(f.c.back0, p), dot(f.c.back1, p), dot(f.c.back2, p));
    if (w.z <= 1e-3) return vec3(-1e6, -1e6, w.z);
    vec2 n = vec2(f.c.before.x * w.x, f.c.before.y * w.y) / w.z;
    return vec3(vec2(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5) * vec2(f.size) + f.c.before.zw - 0.5, w.z);
}

// The surface's own direction in view space, from its neighbours: on each axis the nearer one.
vec3 facing(Frame f, ivec2 p, vec3 v) {
    vec3 l = v - point(f, p - ivec2(1, 0)), r = point(f, p + ivec2(1, 0)) - v;
    vec3 u = v - point(f, p - ivec2(0, 1)), d = point(f, p + ivec2(0, 1)) - v;
    vec3 n = cross(abs(u.z) < abs(d.z) ? u : d, abs(l.z) < abs(r.z) ? l : r);
    float s = dot(n, n);
    if (s < 1e-20) return -normalize(v);
    n *= inversesqrt(s);
    return dot(n, v) > 0.0 ? -n : n;
}
// The picture's own direction there, in the world, with the detail of its textures.
vec3 normal_at(Frame f, ivec2 p) {
    vec3 n = texelFetch(images[f.normals], p, 0).xyz * 2.0 - 1.0;
    float s = dot(n, n);
    return s < 1e-4 ? vec3(0.0, 1.0, 0.0) : n * inversesqrt(s);
}

// Two numbers from 0 to 1 for a pixel and the `i`-th time it is asked: neighbours and successive times fill the square evenly
// (a Hilbert curve over 64 x 64 pixels, stepped along by the two-dimensional golden ratio).
uint curve(uvec2 p) {
    uint n = 0u;
    for (uint s = 32u; s > 0u; s /= 2u) {
        uvec2 r = uvec2((p.x & s) != 0u, (p.y & s) != 0u);
        n += s * s * ((3u * r.x) ^ r.y);
        if (r.y == 0u) {
            if (r.x == 1u) p = uvec2(63u) - p;
            p = p.yx;
        }
    }
    return n;
}
vec2 spread(uvec2 p, uint i) { return fract(0.5 + float(curve(p & 63u) + 288u * (i & 63u)) * vec2(0.75487766624669276, 0.56984029099805327)); }
