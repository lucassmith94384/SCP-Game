shader_type spatial;
// LOD2: one quad that turns to the camera about the vertical and shows the nearest of 8 baked views.
render_mode cull_disabled, skip_vertex_transform, diffuse_burley, specular_schlick_ggx;

uniform sampler2D albedo_texture : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D normal_texture : hint_normal, filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec4 tint : source_color = vec4(1.0);
uniform float translucency : hint_range(0.0, 1.0) = 0.08;
// A flat quad can't shade itself. This darkens it to match the real branches.
uniform float shade : hint_range(0.0, 1.0) = 0.74;
uniform float cutoff : hint_range(0.0, 1.0) = 0.4;
const vec2 FRAMES = vec2(4.0, 2.0);

void vertex() {
	vec3 origin = MODEL_MATRIX[3].xyz;
	// Orthogonal cameras, such as the sun's shadow camera, look the same way everywhere.
	bool ortho = PROJECTION_MATRIX[3][3] > 0.5;
	vec3 to_cam = ortho ? INV_VIEW_MATRIX[2].xyz : CAMERA_POSITION_WORLD - origin;
	to_cam.y = 0.0;
	to_cam = length(to_cam) > 0.001 ? normalize(to_cam) : vec3(0.0, 0.0, 1.0);
	vec3 right = vec3(to_cam.z, 0.0, -to_cam.x);
	float sx = length(MODEL_MATRIX[0].xyz);
	float sy = length(MODEL_MATRIX[1].xyz);
	vec3 world = origin + right * VERTEX.x * sx + vec3(0.0, VERTEX.y * (UV.y < 0.5 ? 0.989 : 1.0) * sy, 0.0);
	if (IN_SHADOW_PASS) {
		// Behind the tree as seen from the light, so the quad doesn't shade itself.
		world -= to_cam * abs(VERTEX.x) * sx * 0.7;
	}
	// Which side of the tree is this? Uses the tree's own rotation.
	vec3 local = transpose(mat3(MODEL_MATRIX)) * to_cam;
	float view = mod(floor(atan(local.x, local.z) / TAU * 8.0 + 0.5), 8.0);
	// The top edge stays clear of the frame above, whose trunk would bleed in.
	UV.y = max(UV.y, 0.011);
	UV = (UV + vec2(mod(view, FRAMES.x), floor(view / FRAMES.x))) / FRAMES;

	VERTEX = (VIEW_MATRIX * vec4(world, 1.0)).xyz;
	NORMAL = normalize(mat3(VIEW_MATRIX) * to_cam);
	TANGENT = normalize(mat3(VIEW_MATRIX) * right);
	BINORMAL = normalize(mat3(VIEW_MATRIX) * vec3(0.0, 1.0, 0.0));
}

void fragment() {
	vec4 tex = texture(albedo_texture, UV);
	vec2 px = UV * vec2(textureSize(albedo_texture, 0));
	float mip = max(0.0, 0.5 * log2(max(dot(dFdx(px), dFdx(px)), dot(dFdy(px), dFdy(px)))));
	ALPHA = clamp(tex.a * (1.0 + mip * 0.1), 0.0, 1.0);
	ALPHA_SCISSOR_THRESHOLD = cutoff;
	if (!FRONT_FACING) {
		NORMAL = -NORMAL;
	}
	ALBEDO = tex.rgb * tint.rgb * shade;
	NORMAL_MAP = texture(normal_texture, UV).rgb;
	ROUGHNESS = 0.9;
	SPECULAR = 0.15;
	BACKLIGHT = ALBEDO * translucency;
}
