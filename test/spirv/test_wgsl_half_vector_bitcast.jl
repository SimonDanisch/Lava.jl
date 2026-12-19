using Test, Lava

# A 16-bit integer is a masked u32 in WGSL, so a vector of them has no bitcast to a
# vector of f16 as a whole (four u32 are 16 bytes, four f16 are 8). Each lane is cast
# the way a scalar is: through the low half of a vec2<f16>.
@testset "WGSL bitcast between f16 and 16-bit integer vectors" begin
    source = """
        OpCapability Shader
        OpCapability Float16
        OpCapability Int16
        OpMemoryModel Logical GLSL450
        OpEntryPoint GLCompute %main "main"
        OpExecutionMode %main LocalSize 1 1 1
        %void = OpTypeVoid
        %half = OpTypeFloat 16
        %ushort = OpTypeInt 16 0
        %half4 = OpTypeVector %half 4
        %ushort4 = OpTypeVector %ushort 4
        %half4ptr = OpTypePointer Private %half4
        %ushort4ptr = OpTypePointer Private %ushort4
        %halves = OpVariable %half4ptr Private
        %words = OpVariable %ushort4ptr Private
        %function = OpTypeFunction %void
        %main = OpFunction %void None %function
        %entry = OpLabel
        %h = OpLoad %half4 %halves
        %w = OpBitcast %ushort4 %h
        OpStore %words %w
        %w2 = OpLoad %ushort4 %words
        %h2 = OpBitcast %half4 %w2
        OpStore %halves %h2
        OpReturn
        OpFunctionEnd
        """
    assemble = Lava.SPIRV_Tools_jll.spirv_as()
    bytes = read(pipeline(`$assemble -o - -`; stdin = IOBuffer(source)))
    wgsl = Lava.spirv_to_wgsl(reinterpret(UInt32, bytes))
    lane(c) = "bitcast<u32>\\(vec2<f16>\\(v\\d+\\.$c, 0\\.0h\\)\\)"
    @test occursin(Regex("vec4<u32>\\($(join(lane.(collect("xyzw")), ", "))\\)"), wgsl)
    back(c) = "bitcast<vec2<f16>>\\(v\\d+\\.$c\\)\\.x"
    @test occursin(Regex("vec4<f16>\\($(join(back.(collect("xyzw")), ", "))\\)"), wgsl)
end
