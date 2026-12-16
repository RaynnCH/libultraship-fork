@prism(type='fragment', name='Fast3D Fragment Shader (Vulkan)', version='1.0.0', description='Vulkan port of the OpenGL Fast3D template: same CPU-transform vertex layout and combiner formula, explicit locations/bindings, uniforms in UBOs', author='Emill & Prism Team; Vulkan adaptation for the Android libultraship fork')

#version 450

// Vertex attribute / varying locations are fixed (not packed by presence):
//   0 aVtxPos, 1 aTexCoord0, 2 aTexClampS0, 3 aTexClampT0,
//   4 aTexCoord1, 5 aTexClampS1, 6 aTexClampT1,
//   7 aFog, 8 aGrayscaleColor, 9..12 aInput1..aInput4
// The C++ backend (gfx_vulkan.cpp) builds VkVertexInputAttributeDescriptions
// with these locations and sequential offsets in interpreter packing order.

@if(VERTEX_SHADER)
    layout(location = 0) in vec4 aVtxPos;

    @for(i in 0..2)
        @if(o_textures[i])
            layout(location = @{1 + (i * 3)}) in vec2 aTexCoord@{i};
            layout(location = @{1 + (i * 3)}) out vec2 vTexCoord@{i};
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        layout(location = @{2 + (i * 3)}) in float aTexClampS@{i};
                        layout(location = @{2 + (i * 3)}) out float vTexClampS@{i};
                    @else
                        layout(location = @{3 + (i * 3)}) in float aTexClampT@{i};
                        layout(location = @{3 + (i * 3)}) out float vTexClampT@{i};
                    @end
                @end
            @end
        @end
    @end

    @if(o_fog)
        layout(location = 7) in vec4 aFog;
        layout(location = 7) out vec4 vFog;
    @end

    @if(o_grayscale)
        layout(location = 8) in vec4 aGrayscaleColor;
        layout(location = 8) out vec4 vGrayscaleColor;
    @end

    @for(i in 0..o_inputs)
        @if(o_alpha)
            layout(location = @{9 + i}) in vec4 aInput@{i + 1};
            layout(location = @{9 + i}) out vec4 vInput@{i + 1};
        @else
            layout(location = @{9 + i}) in vec3 aInput@{i + 1};
            layout(location = @{9 + i}) out vec3 vInput@{i + 1};
        @end
    @end

    void main() {
        @for(i in 0..2)
            @if(o_textures[i])
                vTexCoord@{i} = aTexCoord@{i};
                @for(j in 0..2)
                    @if(o_clamp[i][j])
                        @if(j == 0)
                            vTexClampS@{i} = aTexClampS@{i};
                        @else
                            vTexClampT@{i} = aTexClampT@{i};
                        @end
                    @end
                @end
            @end
        @end
        @if(o_fog)
            vFog = aFog;
        @end
        @if(o_grayscale)
            vGrayscaleColor = aGrayscaleColor;
        @end
        @for(i in 0..o_inputs)
            vInput@{i + 1} = aInput@{i + 1};
        @end
        // Clip space is already CPU-transformed; the interpreter emits z in
        // 0..1 for this backend (GetClipParameters) and the negative-height
        // viewport handles Y. No GLES-style z scaling.
        gl_Position = aVtxPos;
    }
@else
    layout(location = 0) out vec4 vOutColor;

    @for(i in 0..2)
        @if(o_textures[i])
            layout(location = @{1 + (i * 3)}) in vec2 vTexCoord@{i};
            @for(j in 0..2)
                @if(o_clamp[i][j])
                    @if(j == 0)
                        layout(location = @{2 + (i * 3)}) in float vTexClampS@{i};
                    @else
                        layout(location = @{3 + (i * 3)}) in float vTexClampT@{i};
                    @end
                @end
            @end
        @end
    @end

    @if(o_fog) layout(location = 7) in vec4 vFog;
    @if(o_grayscale) layout(location = 8) in vec4 vGrayscaleColor;

    @for(i in 0..o_inputs)
        @if(o_alpha)
            layout(location = @{9 + i}) in vec4 vInput@{i + 1};
        @else
            layout(location = @{9 + i}) in vec3 vInput@{i + 1};
        @end
    @end

    // Sampler units match the OpenGL backend: tex 0/1, mask 2/3, blend 4/5.
    @if(o_textures[0]) layout(set = 1, binding = 0) uniform sampler2D uTex0;
    @if(o_textures[1]) layout(set = 1, binding = 1) uniform sampler2D uTex1;

    @if(o_masks[0]) layout(set = 1, binding = 2) uniform sampler2D uTexMask0;
    @if(o_masks[1]) layout(set = 1, binding = 3) uniform sampler2D uTexMask1;

    @if(o_blend[0]) layout(set = 1, binding = 4) uniform sampler2D uTexBlend0;
    @if(o_blend[1]) layout(set = 1, binding = 5) uniform sampler2D uTexBlend1;

    layout(set = 0, binding = 0) uniform FrameUniforms {
        int frame_count;
        float noise_scale;
    } frameU;

    layout(set = 0, binding = 1) uniform DrawUniforms {
        float prim_depth;
        vec3 pad0;
        ivec4 texture_width;
        ivec4 texture_height;
        ivec4 texture_filtering;
    } drawU;

    #define TEX_OFFSET(off) texture(tex, texCoord - off / texSize)
    #define WRAP(x, low, high) mod((x)-(low), (high)-(low)) + (low)

    float random(in vec3 value) {
        float random = dot(sin(value), vec3(12.9898, 78.233, 37.719));
        return fract(sin(random) * 143758.5453);
    }

    vec4 fromLinear(vec4 linearRGB){
        bvec3 cutoff = lessThan(linearRGB.rgb, vec3(0.0031308));
        vec3 higher = vec3(1.055)*pow(linearRGB.rgb, vec3(1.0/2.4)) - vec3(0.055);
        vec3 lower = linearRGB.rgb * vec3(12.92);
        return vec4(mix(higher, lower, cutoff), linearRGB.a);
    }

    vec4 filter3point(in sampler2D tex, in vec2 texCoord, in vec2 texSize) {
        vec2 offset = fract(texCoord*texSize - vec2(0.5));
        offset -= step(1.0, offset.x + offset.y);
        vec4 c0 = TEX_OFFSET(offset);
        vec4 c1 = TEX_OFFSET(vec2(offset.x - sign(offset.x), offset.y));
        vec4 c2 = TEX_OFFSET(vec2(offset.x, offset.y - sign(offset.y)));
        return c0 + abs(offset.x)*(c1-c0) + abs(offset.y)*(c2-c0);
    }

    vec4 hookTexture2D(in int id, sampler2D tex, in vec2 uv, in vec2 texSize) {
    @if(o_three_point_filtering)
        if(drawU.texture_filtering[id] == @{FILTER_THREE_POINT}) {
            return filter3point(tex, uv, texSize);
        }
    @end
        return texture(tex, uv);
    }

    #define TEX_SIZE(tex) vec2(drawU.texture_width[tex], drawU.texture_height[tex])

    void main() {
        @for(i in 0..2)
            @if(o_textures[i])
                @{s = o_clamp[i][0]}
                @{t = o_clamp[i][1]}

                vec2 texSize@{i} = TEX_SIZE(@{i});

                @if(!s && !t)
                    vec2 vTexCoordAdj@{i} = vTexCoord@{i};
                @else
                    @if(s && t)
                        vec2 vTexCoordAdj@{i} = clamp(vTexCoord@{i}, 0.5 / texSize@{i}, vec2(vTexClampS@{i}, vTexClampT@{i}));
                    @elseif(s)
                        vec2 vTexCoordAdj@{i} = vec2(clamp(vTexCoord@{i}.s, 0.5 / texSize@{i}.s, vTexClampS@{i}), vTexCoord@{i}.t);
                    @else
                        vec2 vTexCoordAdj@{i} = vec2(vTexCoord@{i}.s, clamp(vTexCoord@{i}.t, 0.5 / texSize@{i}.t, vTexClampT@{i}));
                    @end
                @end

                vec4 texVal@{i} = hookTexture2D(@{i}, uTex@{i}, vTexCoordAdj@{i}, texSize@{i});

                @if(o_masks[i])
                    vec2 maskSize@{i} = vec2(textureSize(uTexMask@{i}, 0));

                    vec4 maskVal@{i} = hookTexture2D(@{i}, uTexMask@{i}, vTexCoordAdj@{i}, maskSize@{i});

                    @if(o_blend[i])
                        vec4 blendVal@{i} = hookTexture2D(@{i}, uTexBlend@{i}, vTexCoordAdj@{i}, texSize@{i});
                    @else
                        vec4 blendVal@{i} = vec4(0, 0, 0, 0);
                    @end

                    texVal@{i} = mix(texVal@{i}, blendVal@{i}, maskVal@{i}.a);
                @end
            @end
        @end

        @if(o_alpha)
            vec4 texel;
        @else
            vec3 texel;
        @end

        @if(o_2cyc)
            @{f_range = 2}
        @else
            @{f_range = 1}
        @end

        @for(c in 0..f_range)
            @if(c == 1)
                @if(o_alpha)
                    @if(o_c[c][1][2] == SHADER_COMBINED)
                        texel.a = WRAP(texel.a, -1.01, 1.01);
                    @else
                        texel.a = WRAP(texel.a, -0.51, 1.51);
                    @end
                @end

                @if(o_c[c][0][2] == SHADER_COMBINED)
                    texel.rgb = WRAP(texel.rgb, -1.01, 1.01);
                @else
                    texel.rgb = WRAP(texel.rgb, -0.51, 1.51);
                @end
            @end

            @if(!o_color_alpha_same[c] && o_alpha)
                texel = vec4(@{
                append_formula(o_c[c], o_do_single[c][0],
                            o_do_multiply[c][0], o_do_mix[c][0], false, false, true, c == 0)
                }, @{append_formula(o_c[c], o_do_single[c][1],
                            o_do_multiply[c][1], o_do_mix[c][1], true, true, true, c == 0)
                });
            @else
                texel = @{append_formula(o_c[c], o_do_single[c][0],
                            o_do_multiply[c][0], o_do_mix[c][0], o_alpha, false,
                            o_alpha, c == 0)};
            @end
        @end

        texel = WRAP(texel, -0.51, 1.51);
        texel = clamp(texel, 0.0, 1.0);
        // TODO discard if alpha is 0?
        @if(o_fog)
            @if(o_alpha)
                texel = vec4(mix(texel.rgb, vFog.rgb, vFog.a), texel.a);
            @else
                texel = mix(texel, vFog.rgb, vFog.a);
            @end
        @end

        @if(o_texture_edge && o_alpha)
            if (texel.a > 0.19) texel.a = 1.0; else discard;
        @end

        @if(o_alpha && o_noise)
            texel.a *= floor(clamp(random(vec3(floor(gl_FragCoord.xy * frameU.noise_scale), float(frameU.frame_count))) + texel.a, 0.0, 1.0));
        @end

        @if(o_grayscale)
            float intensity = (texel.r + texel.g + texel.b) / 3.0;
            vec3 new_texel = vGrayscaleColor.rgb * intensity;
            texel.rgb = mix(texel.rgb, new_texel, vGrayscaleColor.a);
        @end

        @if(o_alpha)
            @if(o_alpha_threshold)
                if (texel.a < 8.0 / 256.0) discard;
            @end
            @if(o_invisible)
                texel.a = 0.0;
            @end
            vOutColor = texel;
        @else
            vOutColor = vec4(texel, 1.0);
        @end

        @if(srgb_mode)
            vOutColor = fromLinear(vOutColor);
        @end

        @if(o_prim_depth)
            gl_FragDepth = drawU.prim_depth;
        @end
    }
@end
