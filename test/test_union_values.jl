# Values of isbits-union type in kernels: returned from helpers, stored in device memory
# and in workgroup memory. GPUArrays' testsuite runs them (Mantle's `test_gpuarrays.jl`,
# the `unions` and `set` groups); these pin what the compiler has to do for them.

using Test, Lava, LLVM
if !@isdefined(SPIRVTestUtils)
    include("spirv_test_utils.jl")
end
import .SPIRVTestUtils: compile_and_disasm

# Julia returns a union as `{ ptr, i8 }`, a box pointer that is null on the device and
# a selector, and picks the whole pair. With two uses of the choice InstCombine leaves
# it, and the emitter cannot type a struct holding a pointer. (The select, LLVM 20's
# InstCombine folds by itself, Julia 1.13 on; LLVM 18's, Julia 1.12's, does not.)
const UNION_RETURN_IR = """
define i32 @select_return(i1 %c, i32 %x) {
entry:
  %pair = select i1 %c, { ptr, i8 } { ptr null, i8 1 }, { ptr, i8 } { ptr null, i8 2 }
  %box = extractvalue { ptr, i8 } %pair, 0
  %sel = extractvalue { ptr, i8 } %pair, 1
  %boxed = icmp eq ptr %box, null
  %s = zext i8 %sel to i32
  %r = select i1 %boxed, i32 %s, i32 %x
  ret i32 %r
}
define i32 @phi_return(i1 %c, i32 %x) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %join
b:
  br label %join
join:
  %pair = phi { ptr, i8 } [ { ptr null, i8 1 }, %a ], [ { ptr null, i8 2 }, %b ]
  %box = extractvalue { ptr, i8 } %pair, 0
  %sel = extractvalue { ptr, i8 } %pair, 1
  %boxed = icmp eq ptr %box, null
  %s = zext i8 %sel to i32
  %r = select i1 %boxed, i32 %s, i32 %x
  ret i32 %r
}
"""

"Each function's body after InstCombine, with the choices split first or not."
function union_return_bodies(split::Bool)
    LLVM.Context() do _
        mod = parse(LLVM.Module, UNION_RETURN_IR)
        split && Lava.split_aggregate_choices!(mod)
        LLVM.run!(LLVM.InstCombinePass(), mod)
        LLVM.verify(mod)
        Dict(LLVM.name(f) => string(f) for f in LLVM.functions(mod))
    end
end

@testset "a union return's box pointer folds away" begin
    # Negative control: InstCombine alone keeps the pair a phi picks.
    @test occursin("{ ptr, i8 }", union_return_bodies(false)["phi_return"])
    for body in values(union_return_bodies(true))
        @test !occursin("{ ptr, i8 }", body)
        @test !occursin(r"icmp \w+ ptr", body)
    end
end

# The same through helpers the kernel calls: `@noinline` keeps the return a call's
# before Lava inlines the function, as the pair makes it.
@noinline union_mixed(i::UInt32) = isodd(i) ? Int32(i) : Float32(i)
@noinline union_maybe(i::UInt32) = isodd(i) ? missing : Float32(i)

function union_mixed_kernel!(out)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    v = union_mixed(i)
    @inbounds out[i] = v isa Int32 ? Float32(v) * 2f0 : v
    return nothing
end
function union_maybe_kernel!(out)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    v = union_maybe(i)
    @inbounds out[i] = v === missing ? 0f0 : v
    return nothing
end

@testset "a union a helper returns: $(nameof(f))" for f in (union_mixed_kernel!, union_maybe_kernel!)
    d, _ = compile_and_disasm(f, Tuple{Lava.LavaDeviceArray{Float32,1}})   # validates
    @test !occursin("OpConstantNull %_ptr", d)
end

# Device memory as `Array` lays it out: the members' bytes, then a selector per element.
function union_array_kernel!(out, a)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    v = @inbounds a[i]
    @inbounds a[i] = v isa Int32 ? Float32(v) : Int32(1)
    @inbounds out[i] = v isa Int32 ? Float32(v) : v
    return nothing
end

@testset "a union array in device memory" begin
    d, _ = compile_and_disasm(union_array_kernel!,
        Tuple{Lava.LavaDeviceArray{Float32,1}, Lava.UnionDeviceArray{Union{Int32,Float32},1}})   # validates
    # The selector byte, then the member at its own alignment (LLVM merges the `Int32`
    # and the `Float32` load): read with Julia's `unsafe_load`, alignment 1, each was
    # four byte loads.
    @test count(r"OpLoad %uchar ", d) == 1
    @test occursin(r"OpLoad %(float|uint|int) %\w+ Aligned\|NonPrivatePointer 4", d)
    @test occursin(r"OpStore %\w+ %\w+ Aligned\|NonPrivatePointer 4", d)
end

# Workgroup memory keeps each member in an array of its own type, so nothing reads one
# type's bytes as another's. Laid out as device memory, a byte block that the members
# reached through an `OpBitcast` of the Workgroup pointer, NVIDIA's compiler (620.73.04)
# crashed creating the pipeline (AcceleratedKernels' merge sort of union keys).
function union_shared_kernel!(out, a)
    tile = Lava.sharedarray(Union{Missing,Float32}, Val((64,)))
    lid = Lava.lava_local_invocation_id_x() + UInt32(1)
    gid = Lava.lava_global_invocation_id_x() + UInt32(1)
    @inbounds tile[lid] = a[gid]
    Lava.lava_workgroup_barrier()
    v = @inbounds tile[UInt32(65) - lid]
    @inbounds out[gid] = v === missing ? -1f0 : v
    return nothing
end

@testset "a union array in workgroup memory" begin
    d, _ = compile_and_disasm(union_shared_kernel!,
        Tuple{Lava.LavaDeviceArray{Float32,1}, Lava.UnionDeviceArray{Union{Missing,Float32},1}})   # validates
    @test !occursin(r"OpBitcast %_ptr_Workgroup", d)
    # The floats and the selectors, each an array of its own type.
    @test occursin(r"OpTypePointer Workgroup %_arr_float_", d)
    @test occursin(r"OpTypePointer Workgroup %_arr_uchar_", d)
end
