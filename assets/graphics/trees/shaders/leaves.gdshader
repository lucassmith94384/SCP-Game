shader_type spatial;
// Needles and leaves: cut-out cards that are lit from both sides and don't thin out in the distance.
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;

uniform sampler2D albedo_texture : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D normal_texture : hint_normal, filter_linear_mipmap_anisotropic, repeat_disable;
// Optional PBR map: R occlusion, G roughness. Left empty it changes nothing.
uniform sampler2D orm_texture : hint_default_white, filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec4 tint : source_color = vec4(1.0);
uniform float normal_strength : hint_range(0.0, 2.0) = 0.8;
uniform float roughness : hint_range(0.0, 1.0) = 0.8;
uniform float specular : hint_range(0.0, 1.0) = 0.2;
// Sunlight that shines through the leaves.
uniform float translucency : hint_range(0.0, 1.0) = 0.25;
// Colour of the leaf backs, for plants with pale or rusty undersides. White changes nothing.
uniform vec4 underside : source_color = vec4(1.0);
uniform float cutoff : hint_range(0.0, 1.0) = 0.5;

void fragment() {
	vec4 tex = texture(albedo_texture, UV);
	// Small mipmaps average the alpha away. Raise it again, or far crowns turn bare.
	vec2 px = UV * vec2(textureSize(albedo_texture, 0));
	float mip = max(0.0, 0.5 * log2(max(dot(dFdx(px), dFdx(px)), dot(dFdy(px), dFdy(px)))));
	ALPHA = clamp(tex.a * (1.0 + mip * 0.1), 0.0, 1.0);
	ALPHA_SCISSOR_THRESHOLD = cutoff;
	// Vertex normals point out of the crown for both faces, so undo the back-face flip.
	if (!FRONT_FACING) {
		NORMAL = -NORMAL;
	}
	// COLOR.r is the baked crown shadow.
	ALBEDO = tex.rgb * tint.rgb * COLOR.r * (FRONT_FACING ? vec3(1.0) : underside.rgb);
	NORMAL_MAP = texture(normal_texture, UV).rgb;
	NORMAL_MAP_DEPTH = normal_strength;
	vec3 orm = texture(orm_texture, UV).rgb;
	AO = orm.r;
	AO_LIGHT_AFFECT = 0.3;
	ROUGHNESS = roughness * orm.g;
	SPECULAR = specular;
	BACKLIGHT = ALBEDO * translucency;
}
