# Kernel arguments are read in place, where the kernel reads them, and read-only.
#
# As `byval` parameters, inlining the kernel into the entry wrapper copied each argument
# passed by reference into a local, and SROA turned the copy into a load of every field at
# the top of the kernel, each live to its last use: Hikari's shading kernels spilled up to
# 81 scalar registers on RADV. The wrapper drops `byval`, and `mark_readonly_loads!` marks
# the loads from the argument buffer and the argument bytes `!invariant.load`, which
# nothing writes while the kernel runs. Where a struct value is either an argument's field
# or a local, `copy_merged_arguments!` copies the field: SPIR-V has no pointer that is
# either.

using Test, Lava, LLVM
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm

# A kernel that reads an array pointer out of its argument `bag` in a branch only, and
# writes the array.
const IR_ARGUMENT_IN_PLACE = """
define void @kernel(ptr byval({ ptr addrspace(1), ptr addrspace(1) }) %bag, i32 %n) {
entry:
  %go = icmp sgt i32 %n, 0
  br i1 %go, label %use, label %done

use:
  %field = getelementptr inbounds { ptr addrspace(1), ptr addrspace(1) }, ptr %bag, i64 0, i32 1
  %data = load ptr addrspace(1), ptr %field, align 8
  %v = load float, ptr addrspace(1) %data, align 4
  %w = fadd float %v, 1.0
  store float %w, ptr addrspace(1) %data, align 4
  br label %done

done:
  ret void
}
"""

blocktext(f::LLVM.Function, name) = string(only(b for b in LLVM.blocks(f) if LLVM.name(b) == name))

@testset "arguments are read in place, read-only" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, IR_ARGUMENT_IN_PLACE)
        kernel = LLVM.functions(mod)["kernel"]
        push_info = Lava.wrap_entry_for_vulkan!(mod, kernel)
        @test Lava.param_type(kernel, 1, (:byval,)) === nothing
        @test push_info.byval_llvm_sizes[1] == 16    # the size is still the argument's
        LLVM.run!(LLVM.AlwaysInlinerPass(), mod)
        main = LLVM.functions(mod)["main"]
        LLVM.verify(mod)
        text = string(main)
        @test !occursin("alloca", text)
        @test !occursin("memcpy", text)
        # The field is read in the block that uses it, from the argument's bytes (the
        # inliner suffixes the names it clones).
        use = only(b for b in LLVM.blocks(main) if occursin(r"%data\S* = load", string(b)))
        entry = string(first(LLVM.blocks(main)))
        @test !occursin("load ptr addrspace(1)", entry)
        # The address of the bytes: 16 of them, 8-aligned, so LLVM may read them
        # speculatively, as it did the copy.
        address = only(l for l in split(entry, '\n') if occursin("%arg1 = load ptr, ptr addrspace(1)", l))
        @test occursin(r"!dereferenceable !(\d+)", address)
        @test occursin("!align", address) && occursin("!nonnull", address)
        @test occursin(Regex("!" * match(r"!dereferenceable !(\d+)", address)[1] * raw" = !\{i64 16\}"), string(mod))

        slots = [Lava.ArgumentSlot(0, 8, true, false)]
        @test Lava.mark_readonly_loads!(mod, main, slots) == 3   # two slots, one field
        use = string(use)
        @test occursin(r"%data\S* = load ptr addrspace\(1\), ptr %\S+, align 8, !invariant.load", use)
        # The array the argument points to is device memory the kernel writes.
        @test occursin(r"%v\S* = load float, ptr addrspace\(1\) %data\S*, align 4\n", use)
        @test occursin("!invariant.load", only(l for l in split(string(first(LLVM.blocks(main))), '\n')
                                                if occursin("%arg1 = load ptr", l)))
    end
end

@testset "a kernel that writes into an argument is refused" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, replace(IR_ARGUMENT_IN_PLACE,
            "store float %w, ptr addrspace(1) %data, align 4" => "store ptr addrspace(1) null, ptr %field, align 8"))
        kernel = LLVM.functions(mod)["kernel"]
        Lava.wrap_entry_for_vulkan!(mod, kernel)
        LLVM.run!(LLVM.AlwaysInlinerPass(), mod)
        main = LLVM.functions(mod)["main"]
        @test_throws ErrorException Lava.mark_readonly_loads!(mod, main, [Lava.ArgumentSlot(0, 8, true, false)])
    end
end

# A struct value is kept where it is stored: `t` below is a pointer either into the argument
# `h` (`h.empty`, device memory) or to a local a helper returned into (Raycore's
# `hit_primitive`, which crashed RADV in Hikari's shading kernels: the emitter cast the device
# pointer to a private one and merged it with a null private pointer). The field is copied
# into a local where the choice takes it, in the kernel and in a helper that takes `h`.
struct MergeTri
    a::NTuple{3,Float32}
    b::NTuple{3,Float32}
    c::NTuple{3,Float32}
    id::UInt32
end

struct MergeHolder{A}
    tris::A
    empty::MergeTri
end

@noinline merge_scaled(t::MergeTri, s::Float32) = MergeTri(t.a .* s, t.b .* s, t.c .* s, t.id + UInt32(1))
@inline merge_pick(h, i, n) = i > n ? merge_scaled(h.tris[i], 3f0) : merge_scaled(h.tris[i], 2f0)
@inline function merge_value(h, i, n)
    t = i > 2n ? h.empty : merge_pick(h, i, n)
    return isodd(i) ? t.a[1] + t.b[2] : t.c[3]
end
@noinline merge_value_helper(h, i, n) = merge_value(h, i, n)

function merge_kernel!(out, h, n::UInt32)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds out[i] = merge_value(h, i, n)
    return nothing
end

function merge_helper_kernel!(out, h, n::UInt32)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds out[i] = merge_value_helper(h, i, n)
    return nothing
end

# The same choice among locals only. Julia 1.14 keeps these structs in `[10 x i32]` locals,
# and a choice among those stays a private pointer phi, which SPIR-V cannot have either
# (with a null or a cast in it): there the argument's case is as broken as this one, with or
# without arguments read in place.
@inline function local_value(h, i, n)
    t = i > 2n ? merge_scaled(h.tris[i], 4f0) : merge_pick(h, i, n)
    return isodd(i) ? t.a[1] + t.b[2] : t.c[3]
end
function merge_local_kernel!(out, h, n::UInt32)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds out[i] = local_value(h, i, n)
    return nothing
end

const MERGE_TYPES = Tuple{Lava.LavaDeviceArray{Float32,1}, MergeHolder{Lava.LavaDeviceArray{MergeTri,1}}, UInt32}
"Whether disassembly `d` casts to a private pointer or makes a null one."
private_pointer_choice(d) = occursin("OpBitcast %_ptr_Function", d) || occursin("OpConstantNull %_ptr_Function", d)
const LOCAL_CHOICES_BROKEN = private_pointer_choice(first(compile_and_disasm(merge_local_kernel!, MERGE_TYPES)))

@testset "an argument's field merged with a local: $(nameof(f))" for f in (merge_kernel!, merge_helper_kernel!)
    d, _ = compile_and_disasm(f, MERGE_TYPES)
    if LOCAL_CHOICES_BROKEN
        @test_broken !private_pointer_choice(d)
    else
        @test !private_pointer_choice(d)
    end
end

# An argument, and a field of it, passed by reference to helpers that are not inlined
# (Hikari's `pixel_guides` passing the camera's transformation): the caller types the
# address by the argument's struct, the helper its parameter by its own loads, and the call
# casts one PhysicalStorageBuffer pointer to the other (`as_parameter!`). spirv-val rejected
# the call before ("Argument's type does not match Function's parameter type").
struct HelperXf
    m::NTuple{16,Float32}
end
struct HelperCam
    scale::Float32
    xf::HelperXf
end
@noinline helper_apply(xf::HelperXf, v::Float32) = xf.m[1] * v + xf.m[6] - xf.m[16]
@noinline helper_applyall(c::HelperCam, v::Float32) = helper_apply(c.xf, v) * c.scale

function helper_field_kernel!(out, cam::HelperCam)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds out[i] = helper_apply(cam.xf, Float32(i)) * cam.scale
    return nothing
end
function helper_whole_kernel!(out, cam::HelperCam)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds out[i] = helper_applyall(cam, Float32(i))
    return nothing
end

@testset "an argument passed to a helper: $(nameof(f))" for f in (helper_field_kernel!, helper_whole_kernel!)
    d, _ = compile_and_disasm(f, Tuple{Lava.LavaDeviceArray{Float32,1}, HelperCam})   # validates
    @test occursin("OpFunctionCall", d)
end

# One helper, given an argument by one call and a local by another: Lava's `cartesian_at`,
# called with KernelAbstractions' iteration space and with a `CartesianIndices` the kernel
# built (Mantle's computed multi-index reads). The parameter is a private pointer, so the
# call that passes the argument's bytes passes a local copy of them; the emitter met the
# device address as a private one before ("Cannot lower a byte offset off a pointer to i64
# in Function storage").
struct CallSpan
    lo::Int64
    hi::Int64
    step::Int64
    pad::Int64
end
@noinline call_span(r::CallSpan, i::Int64) = r.lo + i * r.step - r.hi + r.pad
function call_merge_kernel!(out, r::CallSpan)
    i = Int64(Lava.lava_global_invocation_id_x()) + 1
    mine = CallSpan(r.lo + i, r.hi, 2r.step, r.pad)
    @inbounds out[i] = Float32(call_span(r, i) + call_span(mine, i))
    return nothing
end

@testset "an argument and a local passed to one helper" begin
    d, _ = compile_and_disasm(call_merge_kernel!, Tuple{Lava.LavaDeviceArray{Float32,1}, CallSpan})   # validates
    @test count("OpFunctionCall", d) == 2
end

# A helper given an array argument in place, as a pointer to the array's struct, indexes
# the array; the caller does not index a `Float32` array. The helper's object decorated
# the data pointer's type `ArrayStride 4`, the caller's declaration of the helper did not,
# and spirv-link refused the two signatures (DNNKernels' `q8reduce_kernel!`, which stays a
# function of its own, called from the entry).
@noinline function stride_helper_sum(a, n::Int32)
    s = 0f0
    for i in Int32(1):n
        @inbounds s += a[i]
    end
    return s
end
function stride_helper_kernel!(out, a, n::Int32)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds out[i] = unsafe_trunc(Int32, stride_helper_sum(a, n))
    return nothing
end

@testset "an argument's array indexed in a helper links against its caller" begin
    d, _ = compile_and_disasm(stride_helper_kernel!,   # links and validates
        Tuple{Lava.LavaDeviceArray{Int32,1}, Lava.LavaDeviceArray{Float32,1}, Int32})
    @test occursin("OpFunctionCall", d)
end
