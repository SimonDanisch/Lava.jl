# Compiled kernels and shader stages, kept with the code they were compiled from.
#
# GPUCompiler attaches a results struct to each kernel's `CodeInstance`
# (`GPUCompiler.cached_results`), which is how CUDA.jl caches its kernels. An
# edit to a kernel or to anything inlined into it (Revise) invalidates the
# `CodeInstance`, and the next lookup compiles again; an unrelated method
# definition costs nothing. Code compiled while a package precompiles goes into
# its image along with the `CodeInstance`, because Lava's code is relocatable
# (`relocation_lowering`, target.jl): a package's `@compile_workload` leaves its
# kernels compiled for every session after.
#
# Kernels compiled at run time outlive the session too, kept by what they were
# compiled from (`persisted`, below): Mantle guarantees of every backend that a
# kernel compiled once is not compiled again in a later session.
#
# Only SPIR-V lives here. What a device builds from it, a `VkPipeline`, is the
# runtime's, keyed on these objects by identity.

# CompilerCaching versions without the optional persistent-object API still
# support CodeInstance and package-image caching. Do not make kernel execution
# depend on an API that is absent from those versions.
const HAS_OBJECT_CACHE = isdefined(GPUCompiler.CompilerCaching, :ObjCache)
@static if HAS_OBJECT_CACHE
    using GPUCompiler.CompilerCaching: ObjCache
end

"""
    CompileStats

Kernel and shader lookups since the last `reset_compile_stats!`: `hits` found
SPIR-V compiled earlier, in this session, in an earlier one or while a package
precompiled; `misses` compiled it. The names and shape are Metal.jl's
`compile_stats`.
"""
mutable struct CompileStats
    # Atomic: kernels compile on several threads (Mantle compiles a plan's at once).
    @atomic hits::Int
    @atomic misses::Int
    @atomic function_hits::Int
    @atomic function_misses::Int
    @atomic llvm_hits::Int
    @atomic llvm_misses::Int
end

const COMPILE_STATS = CompileStats(0, 0, 0, 0, 0, 0)

"""
    compile_stats() -> (; hits, misses)

How many kernel and shader lookups found compiled SPIR-V, and how many compiled
it, since the last [`reset_compile_stats!`](@ref). A workload that leaves
nothing to compile shows `misses == 0` when run again in a new session.
"""
compile_stats() = (; hits = @atomic(COMPILE_STATS.hits), misses = @atomic(COMPILE_STATS.misses))

"""The helper functions found in the object cache and emitted since `reset_compile_stats!`."""
function_compile_stats() = (; hits = @atomic(COMPILE_STATS.function_hits), misses = @atomic(COMPILE_STATS.function_misses))

"""Optimized LLVM modules found and optimized since `reset_compile_stats!`."""
llvm_compile_stats() = (; hits = @atomic(COMPILE_STATS.llvm_hits), misses = @atomic(COMPILE_STATS.llvm_misses))

"""Reset what [`compile_stats`](@ref) counts."""
function reset_compile_stats!()
    for f in fieldnames(CompileStats)
        setfield!(COMPILE_STATS, f, 0, :sequentially_consistent)
    end
    return nothing
end

"""Whether this process is writing a package image."""
generating_output() = ccall(:jl_generating_output, Cint, ()) == 1

"""
What goes into a package image of a compiled stage: its SPIR-V without the LLVM
IR, which only a debugging session reads and which is the largest field by far.
"""
portable(s::LavaGfxShader) = LavaGfxShader(s.spirv_bytes, s.stage, s.push_info, "")
portable(k::LavaGPUKernel) = LavaGPUKernel(k.spirv_bytes, k.entry_name, k.workgroup_size, k.push_info, "",
                                           k.enable_ray_query, k.source_name)

"""
Before compiling anything in a package's precompilation: infer the job with the
GPU interpreter, which is what enrolls its `CodeInstance`, and so the results
kept with it, in the package image.
"""
enroll!(job) = (generating_output() && precompile(job); nothing)

# ── Compute kernels ──────────────────────────────────────────────────────────

"""
    LavaKernelResults

What GPUCompiler keeps with a compute kernel's `CodeInstance`: its compiled
SPIR-V, or `nothing` before the first compile.
"""
mutable struct LavaKernelResults
    kernel::Union{Nothing,LavaGPUKernel}
    LavaKernelResults() = new(nothing)
end

"""
    lava_kernel_job(f, tt; workgroup_size, enable_ray_query=false, features=TargetFeatures(),
                    readonly=0) -> CompilerJob

The compile job of compute kernel `f` taking arguments of types `tt`, in the
current world. `readonly` has bit `k - 1` set for each argument `k` the kernel only
reads and no argument it writes reaches (`LavaCompilerParams`).
"""
lava_kernel_job(@nospecialize(f), @nospecialize(tt); workgroup_size::NTuple{3,Int},
                enable_ray_query::Bool = false, features::TargetFeatures = TargetFeatures(),
                readonly::Integer = 0) =
    GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(f), tt),
                            lava_compiler_config(; workgroup_size, enable_ray_query, features,
                                                 readonly = UInt64(readonly)))

"""
    compile_or_lookup(job) -> LavaGPUKernel

The compute kernel `job` describes, compiled for the code it has now: kept with
its `CodeInstance` when it was compiled before, compiled otherwise. The compile
runs in the world Lava was loaded in (`invoke_frozen`), so methods defined since
cannot invalidate the compiler's own code.
"""
@noinline function compile_or_lookup(job::LavaCompilerJob)::LavaGPUKernel
    # reflection (`@device_code_*`) sees cached kernels too, without recompiling
    GPUCompiler.run_compile_hook(job)
    res = GPUCompiler.cached_results(LavaKernelResults, job)
    if res !== nothing && res.kernel !== nothing
        @atomic COMPILE_STATS.hits += 1
        return res.kernel
    end
    enroll!(job)
    kernel = invoke_frozen(persisted_kernel, job)::LavaGPUKernel
    # Compiling the job made its `CodeInstance`, so this finds one.
    res = @something res GPUCompiler.cached_results(LavaKernelResults, job)
    res.kernel = kernel
    return kernel
end

# ── Graphics stages ──────────────────────────────────────────────────────────

"""
    GfxShaders

The graphics stages compiled from one function at one point in its history,
by `(stage, config)`, kept with its `CodeInstance`.
"""
mutable struct GfxShaders
    stages::Dict{Any,LavaGfxShader}
    GfxShaders() = new(Dict{Any,LavaGfxShader}())
end

"""
    cached_gfx_shader(f, tt, stage; config=nothing, features=TargetFeatures()) -> LavaGfxShader

Stage `stage` of `f` with arguments of types `tt`, compiled for the code `f` has
now and the target `features`. Keyed on the function and its argument types for
the life of a device, as it was before this, the first SPIR-V of a session was
drawn for the rest of it, whatever the source said by then. Two lookups return
the same object while no method the stage uses was redefined.
"""
function cached_gfx_shader(@nospecialize(f), @nospecialize(tt), stage::Symbol; config = nothing,
                           features::TargetFeatures = TargetFeatures())
    job = lava_gfx_job(f, tt; features)
    key = (stage, config)
    shaders = GPUCompiler.cached_results(GfxShaders, job)
    if shaders !== nothing
        shader = get(shaders.stages, key, nothing)
        if shader !== nothing
            @atomic COMPILE_STATS.hits += 1
            return shader
        end
    end
    enroll!(job)
    shader = persisted_gfx_shader(job; stage, config)
    shaders = @something shaders GPUCompiler.cached_results(GfxShaders, job)
    shaders.stages[key] = generating_output() ? portable(shader) : shader
    return shader
end

# ── Across sessions ──────────────────────────────────────────────────────────
#
# A kernel compiled at run time has a `CodeInstance` of this session only, and no
# other process can check that it is still the code the kernel was compiled from.
# Compute kernels first compare the inferred inputs to LLVM emission (see
# inference_cache.jl). A hit avoids emitting LLVM at all. Unsupported inputs and
# graphics stages still compare the LLVM module GPUCompiler makes (`lava_llvm`):
# the later passes, SPIR-V emission, spirv-opt and spirv-val depend on that module,
# the stage's settings and the compiler. This tier also deduplicates distinct
# Julia source that generates the same LLVM.

"""Bump to drop every stage kept under an earlier layout of what is stored."""
const PERSISTED_SCHEMA = 2

"""
    canonical_ir(mod) -> Vector{UInt8}

The text of `mod` without what differs between two sessions compiling the same code. Julia
numbers the functions and constants it names in the order it compiles them (`julia_f_1234`), and
the numbers reach the symbols, the names of inlined values, the debug info and the names of the
alias scopes inlining makes (`!"julia_f_1234: %sret_return"`). A copy of `mod` without debug info
and value names, its own symbols numbered in module order and the numbers dropped from metadata
strings, prints the same in every session. A scope is `distinct`, so its name tells it from no
other. No debug info reaches the SPIR-V Lava emits; the names that do, the entry's, are those of
the session that compiled the stage, which keeps them with it.
"""
function canonical_ir(mod::LLVM.Module)
    c = copy(mod)
    LLVM.strip_debuginfo!(c)
    i = 0
    for f in LLVM.functions(c)
        LLVM.isdeclaration(f) && continue
        LLVM.name!(f, "f$(i += 1)")
        foreach(a -> LLVM.name!(a, ""), LLVM.parameters(f))
        for b in LLVM.blocks(f)
            LLVM.name!(b, "")
            foreach(ins -> LLVM.name!(ins, ""), LLVM.instructions(b))
        end
    end
    for g in LLVM.globals(c)
        LLVM.isdeclaration(g) || LLVM.name!(g, "g$(i += 1)")
    end
    text = replace(string(c), r"!\"[^\"]*\"" => name -> replace(name, r"_\d+" => ""))
    # Bytes, not the `String`: SHA reads a `String` a thousand times slower.
    text = Vector{UInt8}(text)
    LLVM.dispose(c)
    return text
end

"""
What a stage depends on besides its LLVM module and its settings: Lava's build, Julia's, LLVM's
and SPIRV-Tools' versions, and every switch that changes what the pipeline emits.
"""
compiler_identity() = (string(Base.module_build_id(@__MODULE__)), string(VERSION), string(LLVM.version()),
                       string(pkgversion(SPIRV_Tools_jll)), string(SPIRV_OPT_ENABLED[]), string(LOOP_UNROLL[]),
                       get(ENV, "LAVA_OUTLINE_ENABLED", "0"), get(ENV, "LAVA_OUTLINE_BB_THRESHOLD", "50"),
                       get(ENV, "LAVA_SKIP_PASSES", ""))

function serialized(x)
    io = IOBuffer()
    Serialization.serialize(io, x)
    return take!(io)
end

"""
    persisted(compile, ns, mod, settings...) -> stage

The stage `compile()` makes of the module `mod` with `settings`: kept in namespace `ns` of
CompilerCaching's object cache, under `mod`'s canonical text (`canonical_ir`), the settings and
the compiler (`compiler_identity`), and found there when a session compiled it before. Counted in
`compile_stats` either way. Nothing is kept while a package precompiles, whose image keeps it
instead, nor while kernels are dumped for debugging, which only compiling does.
"""
function persisted(compile, ns::String, mod::LLVM.Module, settings...)
    keep = HAS_OBJECT_CACHE && !generating_output() && !kernel_dump_wanted()
    key = keep ? ObjCache.keyhash(PERSISTED_SCHEMA, canonical_ir(mod),
                                  Vector{UInt8}(join((compiler_identity()..., map(repr, settings)...), '\0'))) :
                 UInt8[]
    found = keep ? ObjCache.get(ns, key) : nothing
    if found !== nothing
        @atomic COMPILE_STATS.hits += 1
        return Serialization.deserialize(IOBuffer(found))
    end
    @atomic COMPILE_STATS.misses += 1
    stage = compile()
    keep && ObjCache.put!(ns, key, serialized(portable(stage)))
    return stage
end

"""Cache the large WGSL sources that are expensive to reconstruct from SPIR-V."""
function persisted_wgsl(print_shader, words, heaps, linear, flip_y, matrix_subgroup_width)
    keep = length(words) >= 8192 && HAS_OBJECT_CACHE && !generating_output() &&
           !kernel_dump_wanted() && ObjCache.enabled()
    keep || return print_shader()
    bytes = Vector{UInt8}(reinterpret(UInt8, words))
    settings = serialized((compiler_identity(), heaps, linear, flip_y, matrix_subgroup_width))
    key = ObjCache.keyhash(PERSISTED_SCHEMA, bytes, settings)
    found = ObjCache.get("Lava/wgsl", key)
    found === nothing || return String(found)
    source = print_shader()
    ObjCache.put!("Lava/wgsl", key, Vector{UInt8}(codeunits(source)))
    return source
end

"""
Held while a kernel is inferred: kernels are inferred one at a time. On the docs build,
kernels with callees in common inferred on several threads at once gave a shading
kernel dynamic dispatches it does not have inferred alone, and the imprecise result
stayed cached for the session. Code generation only reads what inference cached, so it,
LLVM's optimization, Lava's back end and the driver's compile still run alongside
other compiles (Mantle's `compilekernels!`).
"""
const INFERENCE_LOCK = ReentrantLock()

"""
    inferkernel!(job) -> CodeInstance or nothing

`job`'s kernel inferred, its call graph cached, holding [`INFERENCE_LOCK`](@ref).
"""
inferkernel!(job) =
    @lock INFERENCE_LOCK GPUCompiler.drive_inference!(GPUCompiler.get_interpreter(job), job.source)

"""
    persists_inferred_kernels() -> Bool

Whether compute kernels are kept across sessions by their inferred inputs: there is an
object cache, nothing is being precompiled or dumped, and neither code coverage nor
allocation logging instruments the code the kernel was inferred from.
"""
persists_inferred_kernels() =
    HAS_OBJECT_CACHE && !generating_output() && !kernel_dump_wanted() &&
    Base.JLOptions().code_coverage == 0 && Base.JLOptions().malloc_log == 0 && ObjCache.enabled()

"""The compute kernel of `job`, looked up before LLVM emission when its inferred inputs are portable."""
function persisted_kernel(job::LavaCompilerJob)
    keep = persists_inferred_kernels()
    # Inferred first, alone: `GPUCompiler.compile` then finds the whole call graph cached.
    key = keep ? inferred_kernel_key(job) : (inferkernel!(job); nothing)
    if key !== nothing
        found = ObjCache.get("Lava/inferred-kernel", key)
        if found !== nothing
            @atomic COMPILE_STATS.hits += 1
            return Serialization.deserialize(IOBuffer(found))::LavaGPUKernel
        end
    end
    kernel = persisted_kernel_from_llvm(job)
    key === nothing || ObjCache.put!("Lava/inferred-kernel", key, serialized(portable(kernel)))
    return kernel
end

"""The LLVM-keyed lookup, also used when the inferred inputs cannot be fingerprinted."""
function persisted_kernel_from_llvm(job::LavaCompilerJob)
    GPUCompiler.JuliaContext() do ctx
        mod, meta = lava_llvm(job)
        p = job.config.params
        # `readonly` too: its loads are marked after this module was optimized.
        return persisted("Lava/kernel", mod, p.workgroup_size, p.enable_ray_query, p.features, p.readonly) do
            lava_gpu_kernel(mod, meta, job)
        end
    end
end

"""Graphics stage `stage` of `job`, kept from an earlier session or compiled (`persisted`)."""
function persisted_gfx_shader(job::GPUCompiler.CompilerJob; stage::Symbol, config)
    GPUCompiler.JuliaContext() do ctx
        mod, meta = lava_llvm(job)
        features = job.config.params.features
        return persisted("Lava/gfx", mod, stage, config, features) do
            gfx_shader(mod, meta, job; stage, config, validate = true, features)
        end
    end
end
