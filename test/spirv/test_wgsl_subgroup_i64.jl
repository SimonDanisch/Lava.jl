using Test, Lava

# A 64-bit integer is `vec2<u32>` in WGSL, and `subgroupAdd` of a vector adds each word
# alone: a sub-group sum whose low words carry came back without the carry. The low word
# is summed in two halves, which cannot overflow, and the words are joined with `i64_add`.
function subgroup_wgsl(instruction)
    source = """
        OpCapability Shader
        OpCapability Int64
        OpCapability GroupNonUniform
        OpCapability GroupNonUniformArithmetic
        OpMemoryModel Logical GLSL450
        OpEntryPoint GLCompute %main "main"
        OpExecutionMode %main LocalSize 64 1 1
        %void = OpTypeVoid
        %uint = OpTypeInt 32 0
        %ulong = OpTypeInt 64 0
        %subgroup = OpConstant %uint 3
        %ulongptr = OpTypePointer Private %ulong
        %value = OpVariable %ulongptr Private
        %function = OpTypeFunction %void
        %main = OpFunction %void None %function
        %entry = OpLabel
        %x = OpLoad %ulong %value
        %result = $instruction %ulong %subgroup Reduce %x
        OpStore %value %result
        OpReturn
        OpFunctionEnd
        """
    assemble = Lava.SPIRV_Tools_jll.spirv_as()
    bytes = read(pipeline(`$assemble --target-env spv1.3 -o - -`; stdin = IOBuffer(source)))
    return Lava.spirv_to_wgsl(reinterpret(UInt32, bytes))
end

@testset "WGSL sub-group operations on 64-bit integers" begin
    sum = subgroup_wgsl("OpGroupNonUniformIAdd")
    @test occursin(r"subgroupAdd\(v\d+\.x & 0xffffu\)", sum)
    @test occursin(r"subgroupAdd\(v\d+\.x >> 16u\)", sum)
    @test occursin(r"subgroupAdd\(v\d+\.y\)", sum)
    @test occursin("i64_add(vec2<u32>(lava_low", sum)
    @test !occursin(r"subgroupAdd\(v\d+\)", sum)

    @test occursin(r"subgroupAnd\(v\d+\)", subgroup_wgsl("OpGroupNonUniformBitwiseAnd"))

    # No WGSL builtin compares or multiplies a pair of words as one integer.
    @test_throws Lava.WGSLError subgroup_wgsl("OpGroupNonUniformUMin")
    @test_throws Lava.WGSLError subgroup_wgsl("OpGroupNonUniformIMul")
end
