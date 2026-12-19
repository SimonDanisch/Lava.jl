using Test, Lava

# `x != y` in Julia is true when either is NaN: SPIR-V's OpFUnordNotEqual. Chromium
# compiles WGSL's `!=` to the ordered comparison, which is false then, so `NaN != 1`
# took the branch for a base of 1 and `NaN^y` came back as 1. `!(a == b)` is true for
# a NaN with either reading of `==`.
@testset "WGSL unordered not-equal is the negated equality" begin
    source = """
        OpCapability Shader
        OpMemoryModel Logical GLSL450
        OpEntryPoint GLCompute %main "main"
        OpExecutionMode %main LocalSize 1 1 1
        %void = OpTypeVoid
        %bool = OpTypeBool
        %float = OpTypeFloat 32
        %one = OpConstant %float 1
        %two = OpConstant %float 2
        %floatptr = OpTypePointer Private %float
        %value = OpVariable %floatptr Private
        %function = OpTypeFunction %void
        %main = OpFunction %void None %function
        %entry = OpLabel
        %x = OpLoad %float %value
        %differs = OpFUnordNotEqual %bool %x %one
        %chosen = OpSelect %float %differs %two %one
        OpStore %value %chosen
        OpReturn
        OpFunctionEnd
        """
    assemble = Lava.SPIRV_Tools_jll.spirv_as()
    bytes = read(pipeline(`$assemble -o - -`; stdin = IOBuffer(source)))
    wgsl = Lava.spirv_to_wgsl(reinterpret(UInt32, bytes))
    @test occursin(r"!\(v\d+ == 1\.0f\)", wgsl)
    @test !occursin("!= 1.0f", wgsl)
end
