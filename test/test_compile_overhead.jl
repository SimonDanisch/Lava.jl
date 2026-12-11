# test_compile_overhead.jl
#
# Pins two fixed per-kernel overheads that were pure waste — no runtime trade,
# no codegen effect — and that are both easy to reintroduce because neither
# announces itself.
#
#  1. `lava_compile_gpu_from_job` calling `string(mod)` and writing a `.ll` and
#     a `.spv` on EVERY compile, ungated, fills `dev/tmp_kernels` (5675 files /
#     275 MB observed) and costs seconds per fat module for the `string(mod)`
#     alone.
#
#  2. `lava_run` waiting on `spirv-opt` / `spirv-val` with a flat
#     `sleep(0.005)`. Those tools exit in ~1.3 ms on a small module, so the
#     poll granularity — not the tool — is the cost: ~10 ms per kernel across
#     the two spawns, the single largest Lava-owned cost for a small kernel.
#
# The timing assertions here are deliberately loose (they assert "not the
# sleep quantisation", not a target number) so they pin the regression without
# going flaky on a loaded machine.

using Test, Lava
using GPUCompiler, LLVM

@testset "compile-time overhead" begin

    kernel_tt = Tuple{Lava.LavaDeviceArray{Float32,1}, Lava.LavaDeviceArray{Float32,1}}

    function overhead_probe(A::Lava.LavaDeviceArray{Float32,1},
                            B::Lava.LavaDeviceArray{Float32,1})
        i = Lava.lava_global_invocation_id_x()
        @inbounds B[i] = A[i] * 2.0f0 + 1.0f0
        return nothing
    end

    @testset "kernel dumping is off by default" begin
        dir = mktempdir()
        kernel = withenv("LAVA_DUMP_KERNELS" => nothing,
                         "LAVA_DEBUG_PASSES" => nothing,
                         "LAVA_SPIRV_DUMP_DIR" => nothing,
                         "LAVA_DUMP_KERNELS_DIR" => dir) do
            @test !Lava.kernel_dump_wanted()
            Lava.lava_compile_gpu(overhead_probe, kernel_tt; workgroup_size = (64, 1, 1))
        end
        # Nothing on disk, and no IR string materialised.
        @test isempty(readdir(dir))
        @test isempty(kernel.ir)
        # The kernel itself is unaffected — this is overhead, not codegen.
        @test !isempty(kernel.spirv_bytes)
    end

    @testset "LAVA_DUMP_KERNELS=1 still dumps" begin
        dir = mktempdir()
        kernel = withenv("LAVA_DUMP_KERNELS" => "1",
                         "LAVA_DUMP_KERNELS_DIR" => dir) do
            @test Lava.kernel_dump_wanted()
            Lava.lava_compile_gpu(overhead_probe, kernel_tt; workgroup_size = (64, 1, 1))
        end
        files = readdir(dir)
        @test count(endswith(".ll"), files) == 1
        @test count(endswith(".spv"), files) == 1
        @test all(filesize(joinpath(dir, f)) > 0 for f in files)
        @test !isempty(kernel.ir)
    end

    @testset "the other debug switches still imply a dump" begin
        withenv("LAVA_DUMP_KERNELS" => nothing, "LAVA_DEBUG_PASSES" => "1",
                "LAVA_SPIRV_DUMP_DIR" => nothing) do
            @test Lava.kernel_dump_wanted()
        end
        withenv("LAVA_DUMP_KERNELS" => nothing, "LAVA_DEBUG_PASSES" => nothing,
                "LAVA_SPIRV_DUMP_DIR" => mktempdir()) do
            @test Lava.kernel_dump_wanted()
        end
    end

    @testset "the profiler can still name a kernel without the IR" begin
        # Gating the IR string initially blinded `kernel_source_name`, which had
        # recovered the name by regexing the IR. The name now comes from
        # `source_name` (the mangled entry symbol), which is small and
        # session-portable, so the profiler works whether or not the IR was
        # materialised.
        kernel = withenv("LAVA_DUMP_KERNELS" => nothing,
                         "LAVA_DEBUG_PASSES" => nothing,
                         "LAVA_SPIRV_DUMP_DIR" => nothing) do
            Lava.lava_compile_gpu(overhead_probe, kernel_tt; workgroup_size = (64, 1, 1))
        end
        @test isempty(kernel.ir)                       # IR really is gated off
        @test !isempty(kernel.source_name)             # …but the name survives
        @test Lava.kernel_source_name(kernel) == "overhead_probe"
        # `entry_name` is the Vulkan entry point and cannot distinguish kernels;
        # that is exactly why `source_name` has to exist.
        @test kernel.entry_name == "main"
    end

    @testset "source-location lookup is memoised, and equivalent" begin
        # `extract_source_location` runs once per emitted instruction and walks
        # the whole `inlined_at` chain, so in inlined code its cost per
        # instruction grew with the inline depth — which grows with the
        # instruction count. That made the SPIR-V emitter QUADRATIC in function
        # size (measured exponent 2.6 against IR bytes).
        #
        # `diloc_outermost` is the same walk expressed recursively so each LINK
        # can be memoised. Caching only the instruction's own DILocation is not
        # enough and is the trap: every instruction has its own leaf node, so
        # that memo never hits. The parents are shared, and caching those is
        # what makes it linear.
        #
        # Two things have to hold, and only the second is about speed:
        #   1. it returns exactly what the original loop returned, and
        #   2. the cache actually gets populated.
        mod_ir = nothing
        locs_cached = Tuple{String, Int}[]
        locs_legacy = Tuple{String, Int}[]
        cache_size = 0

        # Drive a real compile and compare both implementations on every
        # instruction that carries debug info.
        GPUCompiler.JuliaContext() do ctx
            config = Lava.lava_compiler_config(; workgroup_size = (64, 1, 1))
            source = GPUCompiler.methodinstance(typeof(overhead_probe), kernel_tt)
            job = GPUCompiler.CompilerJob(source, config)
            m, meta = GPUCompiler.compile(:llvm, job)
            cache = Dict{LLVM.API.LLVMMetadataRef, Union{Nothing, Tuple{String, Int}}}()
            for fn in m.functions, bb in fn.blocks, inst in bb.instructions
                dbg = Lava.instruction_diloc(inst)
                dbg === nothing && continue
                a = Lava.diloc_outermost(dbg, cache)
                b = Lava.extract_source_location_legacy(dbg)
                a === nothing || push!(locs_cached, a)
                b === nothing || push!(locs_legacy, b)
                @test a == b          # memoised result == original walk
            end
            cache_size = length(cache)
        end

        @test !isempty(locs_cached)   # the comparison actually ran on something
        @test locs_cached == locs_legacy
        @test cache_size > 0          # the memo was populated, not bypassed
    end

    # The children are the tools `lava_run` waits on, which every platform has:
    # `true`, `false` and `sleep` are not commands on Windows. A child that exits at
    # once is `spirv-val --version`, a failing one `spirv-val` on a file that does
    # not exist, and a slow one Julia sleeping.
    spirv_val = Lava.SPIRV_Tools_jll.spirv_val()
    quick = pipeline(`$spirv_val --version`; stdout = devnull)
    julia = `$(Base.julia_cmd()) --startup-file=no`

    @testset "lava_run reports exit status correctly" begin
        ok = Lava.lava_run(quick; label = "test-quick")
        @test process_exited(ok)
        @test ok.exitcode == 0

        missing_file = joinpath(mktempdir(), "missing.spv")
        bad = Lava.lava_run(pipeline(`$spirv_val $missing_file`; stdout = devnull, stderr = devnull);
                            label = "test-failing")
        @test process_exited(bad)
        @test bad.exitcode != 0

        # A child slower than the initial spin must still be waited for, not
        # abandoned — the backoff has to keep polling, not give up.
        slow = Lava.lava_run(`$julia -e "sleep(0.3)"`; label = "test-slow")
        @test process_exited(slow)
        @test slow.exitcode == 0
    end

    @testset "lava_run does not quantise short waits to 5 ms" begin
        # The old flat `sleep(0.005)` made every spawn cost >= ~5 ms regardless
        # of how fast the child was. Measured against Base's own blocking `run`
        # of the same child, so what is asserted is the WAIT, not the spawn: a
        # process start alone is 15-20 ms on Windows (measured 17 ms on LapWin,
        # 2026-10-07), which an absolute 4 ms bound read as this regression.
        base = minimum(@elapsed(run(quick)) for _ in 1:15)
        best = minimum(@elapsed(Lava.lava_run(quick; label = "test-fast")) for _ in 1:15)
        @test best - base < 0.004
    end
end
