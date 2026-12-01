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
