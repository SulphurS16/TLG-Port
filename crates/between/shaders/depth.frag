#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
// The depth of another image of the same size, texel by texel.
layout(set = 0, binding = 0) uniform texture2D images[];
// (Behind the vertex program's words: `gpu::VERTEX_WORDS`.)
layout(push_constant) uniform Constants { layout(offset = 40) uint from; };
void main() {
    gl_FragDepth = texelFetch(images[from], ivec2(gl_FragCoord.xy), 0).r;
}
