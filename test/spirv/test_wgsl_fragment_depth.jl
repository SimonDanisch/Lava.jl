using Lava, Test
using GeometryBasics: Vec4f

wgsl_depth_fragment(z::Float32) =
    (Lava.emit_fragment_output((color = Vec4f(1, 0, 0, 1), depth = z)); nothing)
wgsl_plain_fragment() = (Lava.emit_fragment_output((color = Vec4f(1, 0, 0, 1),)); nothing)

# `(color = …, depth = z)` is SPIR-V's FragDepth output, which WGSL spells
# `@builtin(frag_depth)` in the fragment stage's result.
@testset "WGSL fragment depth output" begin
    function source(f, tt)
        features = Lava.TargetFeatures(webgpu = true)
        job = Lava.lava_gfx_job(f, tt; features)
        shader = Lava.lava_compile_gfx_shader(f, tt; stage = :fragment, validate = false, job)
        return Lava.spirv_to_wgsl(reinterpret(UInt32, shader.spirv_bytes))
    end
    wgsl = source(wgsl_depth_fragment, Tuple{Float32})
    member = match(r"@builtin\(frag_depth\) (m\d+): f32,", wgsl)
    @test member !== nothing
    @test occursin("lava_out.$(member[1]) = ", wgsl)
    @test occursin("@location(0)", wgsl)
    @test !occursin("frag_depth", source(wgsl_plain_fragment, Tuple{}))
end
