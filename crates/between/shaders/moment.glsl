// The numbers of a picture's moment, the only ones that change from picture to picture (`Numbers` in lib.rs), at the beginning of a buffer of words.
layout(set = 0, binding = 3, std430) buffer Words { uint w[]; } buffers[];
float number(uint b, uint i) {
    return uintBitsToFloat(buffers[nonuniformEXT(b)].w[i]);
}
vec4 row(uint b, uint i) {
    return vec4(number(b, i), number(b, i + 1), number(b, i + 2), number(b, i + 3));
}
const uint PART = 0;    // where between the frame before (0) and this one (1) the picture is
const uint OLD = 1;     // where the picture before it was
const uint FAR = 2;     // what went further than this in a frame, squared, was put somewhere else
const uint EYE = 4;     // where the camera stands: three numbers, and what they left of it
const uint WHOLE = 12;  // from the world, seen from there, to the picture: four rows
const uint VIEW = 28;   // the same, to the camera's view
