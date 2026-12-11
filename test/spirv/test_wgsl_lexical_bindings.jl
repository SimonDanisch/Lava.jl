using Test, Lava

@testset "WGSL lexical result bindings" begin
    body = """
        v1 = 1u;
        if (condition) {
            v2 = v1 + 1u;
            v3 = 0u;
            v6 = 1u;
            v7 = v2 + 1u;
            store(v7);
        } else {
            v3 = v6;
        }
        v4 = aggregate;
        v4.m0 = v2;
        v5 = 1u;
        store(v3 + v5);
    """
    # Preserve the entry-point indentation removed by the Julia string literal.
    lines = ["    " * line for line in split(body, '\n'; keepempty=false)]
    ids = Set(UInt32.(1:7))
    results = Dict(id => Lava.SpvInst(0x0080, UInt32[]) for id in ids)
    results[0x00000004] = Lava.SpvInst(0x0052, UInt32[]) # OpCompositeInsert
    results[0x00000005] = Lava.SpvInst(0x00f5, UInt32[]) # OpPhi
    bindings = Lava.lexical_result_bindings(lines, ids, results)
    @test Set(keys(bindings)) == Set(UInt32[1, 7])

    out = IOBuffer()
    Lava.write_wgsl_body(out, lines, bindings, Dict(id => "u32" for id in ids))
    wgsl = String(take!(out))
    @test occursin("    let v1: u32 = 1u;", wgsl)
    @test occursin("        let v7: u32 = v2 + 1u;", wgsl)
    @test occursin("        v2 = v1 + 1u;", wgsl)
    @test occursin("    v4.m0 = v2;", wgsl)
end

@testset "WGSL loop condition before phi assignments" begin
    source = """
        OpCapability Shader
        OpMemoryModel Logical GLSL450
        OpEntryPoint GLCompute %1 "main"
        OpExecutionMode %1 LocalSize 1 1 1
        %2 = OpTypeVoid
        %3 = OpTypeBool
        %4 = OpTypeFunction %2
        %5 = OpConstantFalse %3
        %6 = OpConstantTrue %3
        %1 = OpFunction %2 None %4
        %7 = OpLabel
        OpBranch %8
        %8 = OpLabel
        %9 = OpPhi %3 %5 %7 %6 %8
        OpLoopMerge %10 %8 None
        OpBranchConditional %9 %10 %8
        %10 = OpLabel
        OpReturn
        OpFunctionEnd
        """
    assemble = Lava.SPIRV_Tools_jll.spirv_as()
    bytes = read(pipeline(`$assemble --preserve-numeric-ids -o - -`; stdin=IOBuffer(source)))
    wgsl = Lava.spirv_to_wgsl(reinterpret(UInt32, bytes))
    @test occursin(r"let loop_again8 = !\(v9\);\s+if \(loop_again8\) \{\s+v9 = true;.*break if !loop_again8;"s, wgsl)
end

@testset "WGSL uniform heap loads respect divergent phi predecessors" begin
    source = """
        OpCapability Shader
        OpMemoryModel Logical GLSL450
        OpEntryPoint GLCompute %main "main" %local %heaps
        OpExecutionMode %main LocalSize 64 1 1
        OpName %heaps "heaps"
        OpDecorate %local BuiltIn LocalInvocationIndex
        OpDecorate %heaps DescriptorSet 0
        OpDecorate %heaps Binding 1
        OpDecorate %words ArrayStride 4
        OpDecorate %block Block
        OpMemberDecorate %block 0 Offset 0
        %void = OpTypeVoid
        %bool = OpTypeBool
        %uint = OpTypeInt 32 0
        %zero = OpConstant %uint 0
        %two = OpConstant %uint 2
        %fence = OpConstant %uint 264
        %true = OpConstantTrue %bool
        %false = OpConstantFalse %bool
        %wordptr = OpTypePointer StorageBuffer %uint
        %localptr = OpTypePointer Input %uint
        %words = OpTypeRuntimeArray %uint
        %block = OpTypeStruct %words
        %heaparray = OpTypeArray %block %two
        %heapptr = OpTypePointer StorageBuffer %heaparray
        %local = OpVariable %localptr Input
        %heaps = OpVariable %heapptr StorageBuffer
        %function = OpTypeFunction %void
        %main = OpFunction %void None %function
        %entry = OpLabel
        %index = OpLoad %uint %local
        %first = OpIEqual %bool %index %zero
        OpSelectionMerge %merge None
        OpBranchConditional %first %left %right
        %left = OpLabel
        OpBranch %merge
        %right = OpLabel
        OpBranch %merge
        %merge = OpLabel
        %chosen = OpPhi %bool %true %left %false %right
        OpSelectionMerge %sync None
        OpBranchConditional %chosen %read %sync
        %read = OpLabel
        %ptr = OpAccessChain %wordptr %heaps %zero %zero %zero
        %value = OpLoad %uint %ptr
        %nonzero = OpINotEqual %bool %value %zero
        OpSelectionMerge %join None
        OpBranchConditional %nonzero %write %join
        %write = OpLabel
        OpStore %ptr %zero
        OpBranch %join
        %join = OpLabel
        OpBranch %sync
        %sync = OpLabel
        OpControlBarrier %two %two %fence
        OpReturn
        OpFunctionEnd
        """
    assemble = Lava.SPIRV_Tools_jll.spirv_as()
    bytes = read(pipeline(`$assemble -o - -`; stdin=IOBuffer(source)))
    wgsl = Lava.spirv_to_wgsl(reinterpret(UInt32, bytes); heaps = 2)
    @test occursin("workgroupBarrier();", wgsl)
    @test !occursin("workgroupUniformLoad(", wgsl)
end
