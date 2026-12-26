#version 460
// A triangle over the whole picture.
void main() { gl_Position = vec4(vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0), 0.0, 1.0); }
