// Whether something is in a ray's way.
#extension GL_EXT_ray_query : require

// Where a ray from the point a pixel shows begins, so that it doesn't meet that surface itself: a little nearer to the eye, which sees it. (Along the surface's own direction,
// guessed from its neighbours, rays began inside of things wherever a single point showed between blades of grass.)
vec3 start(Frame f, vec3 v) {
    float l = length(v);
    return to_world(f, v * (1.0 - (0.008 + 8e-4 * l) / l)) + eye(f);
}

// How far off something is in a ray's way (not always the nearest); below 0: nothing.
float hit(Frame f, vec3 from, vec3 to, float most) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, accelerationStructureEXT(f.tree), gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 0xFF, from, 0.0, to, most);
    rayQueryProceedEXT(q);
    return rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT ? rayQueryGetIntersectionTEXT(q, true) : -1.0;
}
bool blocked(Frame f, vec3 from, vec3 to, float least, float most) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, accelerationStructureEXT(f.tree), gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 0xFF, from, least, to, most);
    rayQueryProceedEXT(q);
    return rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
