#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// The shadows, into a target of the engine's of the same size, where the lesser of the two stays. Toward the end of what the light's maps reach they fade, as nobody has any beyond.
layout(location = 0) out vec4 color;
layout(push_constant) uniform Job {
    layout(offset = 40) Frame f;
    uint from;
    uint far;       // how far along the view everything is
} j;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float v = imageLoad(stores[j.from], p).r, z = imageLoad(stores[j.far], p).r, most = j.f.c.light.w;
    float l = length(view_of(j.f, vec2(p), min(z, 1e6)));
    color = vec4(mix(v, 1.0, smoothstep(0.85 * most, most, l)));
}
