using Test, Lava

# `KernelAbstractions.@print` is a `NonSemantic.DebugPrintf` instruction. A consumer may
# drop a non-semantic instruction, and WGSL has nowhere to print to: the kernel compiles
# without it. The printer refused the whole module.
@testset "WGSL drops non-semantic extended instructions" begin
    source = """
        OpCapability Shader
        OpExtension "SPV_KHR_non_semantic_info"
        %printf = OpExtInstImport "NonSemantic.DebugPrintf"
        OpMemoryModel Logical GLSL450
        OpEntryPoint GLCompute %main "main"
        OpExecutionMode %main LocalSize 1 1 1
        %format = OpString "value %f"
        %void = OpTypeVoid
        %float = OpTypeFloat 32
        %two = OpConstant %float 2
        %floatptr = OpTypePointer Private %float
        %value = OpVariable %floatptr Private
        %function = OpTypeFunction %void
        %main = OpFunction %void None %function
        %entry = OpLabel
        %x = OpLoad %float %value
        %printed = OpExtInst %void %printf 1 %format %x
        %doubled = OpFMul %float %x %two
        OpStore %value %doubled
        OpReturn
        OpFunctionEnd
        """
    assemble = Lava.SPIRV_Tools_jll.spirv_as()
    bytes = read(pipeline(`$assemble -o - -`; stdin = IOBuffer(source)))
    wgsl = Lava.spirv_to_wgsl(reinterpret(UInt32, bytes))
    @test occursin(r"\* 2\.0f", wgsl)
    @test !occursin("value %f", wgsl)
end
