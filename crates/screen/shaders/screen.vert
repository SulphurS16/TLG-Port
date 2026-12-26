#version 460
// One triangle over the whole viewport.
layout(location = 0) out vec2 at;
void main() {
    at = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
    // (Viewports are Direct3D's here: up is up.)
    gl_Position = vec4(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, 0.0, 1.0);
}
