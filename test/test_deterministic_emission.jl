using Test, Lava
import Lava.LLVM as LLVM

# The same kernel must compile to the same bytes in every process: content-addressed
# caches and reproducible builds key on them. LLVM objects hash by their address, so a
# `Dict` or `Set` of them iterates in a different order whenever the module sits
# elsewhere in memory, which is every compile. Each compile below parses a new module,
# so an iteration of such a collection that reaches the output shows up as a byte
# difference between the compiles, or as the order the checks pin.
#
# MantleBLAS surfaced it: unchanged GEMM kernels came back from a new session with the
# preamble's access chains to their shared tiles (members `sA` and `sB` of the one
# workgroup Block) and the member index constants in a different order.

function det_shared_kernel(out, n)
    sA = Lava.KI.localmemory(Float32, Val((64,)))
    sB = Lava.KI.localmemory(Float32, Val((64,)))
    sC = Lava.KI.localmemory(Int32, Val((32,)))
    sD = Lava.KI.localmemory(Float32, Val((64,)))
    t = Int(Lava.lava_local_invocation_id_x()) + 1
    gid = Int(Lava.lava_global_invocation_id_x()) + 1
    @inbounds sA[t] = Float32(gid)
    @inbounds sB[t] = 2f0 * Float32(gid)
    @inbounds sD[t] = 0f0
    t <= 32 && (@inbounds sC[t] = Int32(t))
    Lava.lava_workgroup_barrier()
    acc = 0f0
    i = 1
    while i <= n
        @inbounds acc += sA[mod1(t + i, 64)] * sB[mod1(t + 2i, 64)]
        i += 1
    end
    j = 1
    while j <= n
        @inbounds acc += Float32(sC[mod1(t + j, 32)])
        j += 1
    end
    @inbounds sD[t] = acc
    Lava.lava_workgroup_barrier()
    k = 1
    while k <= n
        @inbounds acc += sD[mod1(t + k, 64)]
        k += 1
    end
    @inbounds out[gid] = acc
    return nothing
end

# The member indices of the preamble's access chains into the workgroup Block, in the
# order they are emitted: one index each, where the body's chains have two or more.
function preamble_members(disassembly)
    chain = r"OpAccessChain %_ptr_Workgroup_\w+ %\w+ %uint_(\d+)(?:_\d+)?$"m
    return [parse(Int, m[1]) for m in eachmatch(chain, disassembly)]
end

@testset "deterministic emission" begin
    @testset "workgroup Block members in global order, every compile" begin
        compiles = [Lava.lava_compile_gpu(det_shared_kernel,
                        Tuple{Lava.LavaDeviceArray{Float32,1}, Int32};
                        workgroup_size = (64, 1, 1)).spirv_bytes for _ in 1:6]
        for bytes in compiles
            @test preamble_members(Lava.disassemble_spirv(bytes)) == 0:3
        end
        @test all(==(compiles[1]), compiles)
    end

    # Two branches with two common successors: the merge the continue fixup takes is
    # the first common successor of the true branch, in successor order. A `Set`
    # intersection picked one by address.
    @testset "convergence of two branches is the first common successor" begin
        ir = """
            define void @f(i1 %c, i1 %d, i1 %e) {
            entry:
              br i1 %c, label %a, label %b
            a:
              br i1 %d, label %x, label %y
            b:
              br i1 %e, label %y, label %x
            x:
              ret void
            y:
              ret void
            }
            """
        LLVM.Context() do _
            picks = String[]
            mods = [parse(LLVM.Module, ir) for _ in 1:16]
            for mod in mods
                blocks = Dict(LLVM.name(bb) => bb for bb in LLVM.blocks(LLVM.functions(mod)["f"]))
                push!(picks, LLVM.name(Lava.find_shallow_convergence(blocks["a"], blocks["b"])))
            end
            foreach(LLVM.dispose, mods)
            @test all(==("x"), picks)
        end
    end
end
