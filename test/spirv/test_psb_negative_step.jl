# Tier 1: a PhysicalStorageBuffer pointer stepped by an element that may be
# negative, or whose byte offset may be above 2^32 - 1, is address arithmetic, not
# `OpPtrAccessChain`.
#
# NVIDIA steps an `OpPtrAccessChain` Element times the stride as an unsigned 32-bit
# byte offset, where SPIR-V's Element is a signed count: on an RTX 3070 Laptop
# (driver 621.47) element 2^32 + 3 read element 3, and a run-time element -1 loses
# the device; on an RTX 4000 Ada (driver 595) a constant -1 read 0.
#
# `flag[i] == 1 ? a[i] : b[i]` over two views (a device array and an offset,
# `getindex` adding the offset) is, after LLVM, a phi of the two element
# addresses `a.data + a.offset + i` and `b.data + b.offset + i`, stepped back by
# the -1 of 1-based indexing:
#
#     %p = phi ptr [ %pa, ... ], [ %pb, ... ]
#     %q = getelementptr double, ptr %p, i64 -1
#
# Emitted as `OpPtrAccessChain %p %ulong_18446744073709551615`, every lane read
# 0 on the Ada. The staged GEMM of MantleBLAS (transposed B, shape constants)
# lost the device the same way through a run-time element: LLVM addressed
# `B[g + k*ldb]` as `p = B + (g + 1)` elements, then the lane's byte offset, then
# `p[64k - 1]`, -1 for the first K block. Both now become `OpConvertPtrToU` +
# `OpIAdd` + `OpConvertUToPtr`, which read correctly.
#
# The values are checked on a device in Mantle's `test_branch_between_views.jl`
# and MantleBLAS's "staged matrix output".

using Test
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: check, compile_and_disasm

"""
The `OpPtrAccessChain`s whose byte offset, the Element read as an unsigned number
times the pointer's ArrayStride, may be above 2^32 - 1. The Element is bounded
through sums, products, `and`s and left shifts by constants down to constants and
zero extensions of 32-bit values; any other value may be anything.
"""
function wide_chains(d::AbstractString)
    defs = Dict(m[1] => (m[2], m[3], split(m[4])) for m in eachmatch(r"(%\w+) = Op(\w+) %(\w+) ?([^\n]*)", d))
    strides = Dict(m[1] => parse(Int, m[2]) for m in eachmatch(r"OpDecorate (%\w+) ArrayStride (\d+)", d))
    function bound(id, depth = 16)
        haskey(defs, id) && depth > 0 || return big(2)^64 - 1
        op, type, args = defs[id]
        op == "Constant" && return mod(parse(BigInt, args[1]), big(2)^64)
        op == "UConvert" && type == "ulong" && return min(bound(args[1], depth - 1), big(2)^32 - 1)
        op == "IAdd" && return bound(args[1], depth - 1) + bound(args[2], depth - 1)
        op == "IMul" && return bound(args[1], depth - 1) * bound(args[2], depth - 1)
        op == "BitwiseAnd" && return min(bound(args[1], depth - 1), bound(args[2], depth - 1))
        op == "ShiftLeftLogical" && get(defs, args[2], ("",))[1] == "Constant" &&
            return bound(args[1], depth - 1) << Int(bound(args[2], depth - 1))
        return big(2)^64 - 1
    end
    return [m.match for m in eachmatch(r"OpPtrAccessChain (%\w+) %\w+ (%\w+)", d)
            if bound(m[2]) * get(strides, m[1], 1) > typemax(UInt32)]
end

"A device array seen from an offset, indexed from 1."
struct OffsetView{A}
    data::A
    offset::Int32
end
@inline Base.getindex(v::OffsetView, i::Integer) = @inbounds v.data[v.offset + i]

function select_between_views!(out, flag, a, b)
    i = Int32(KernelInterface.get_global_id().x)
    @inbounds out[i] = flag[i] == Int32(1) ? a[i] : b[i]
    return nothing
end

"""
The `OpPtrAccessChain`s whose Element is a negative constant (64- or 32-bit,
signed or not).
"""
function negative_element_chains(d::AbstractString)
    negative = Set{String}()
    for m in eachmatch(r"(%\w+) = OpConstant %(\w+) (-?\d+)", d)
        v = parse(BigInt, m[3])
        bits = occursin("long", m[2]) ? 64 : 32
        (v < 0 || v >= big(2)^(bits - 1)) && push!(negative, m[1])
    end
    return [m.match for m in eachmatch(r"OpPtrAccessChain %\w+ %\w+ (%\w+)", d) if m[1] in negative]
end

@testset "a negative constant step off a phi of PSB pointers" begin
    D = Lava.LavaDeviceArray{Float64,1}
    V = OffsetView{D}
    d, _ = compile_and_disasm(select_between_views!, Tuple{D, Lava.LavaDeviceArray{Int32,1}, V, V})
    @test isempty(negative_element_chains(d))
    # The step is still there, as arithmetic on the address.
    check(d, "OpConvertPtrToU")
    @test isempty(wide_chains(d))
end

# `p + off` bytes, then element `k` of that: the shape LLVM left in the staged GEMM.
@inline byte_then_element(p::Ptr{Float32}, off::Int64, k::Int64) = Base.llvmcall("""
    %q = getelementptr i8, ptr %0, i64 %1
    %r = getelementptr float, ptr %q, i64 %2
    %v = load float, ptr %r, align 4
    ret float %v""", Float32, Tuple{Ptr{Float32}, Int64, Int64}, p, off, k)

@inline element_of(p::Ptr{Float32}, k::Int64) = Base.llvmcall("""
    %r = getelementptr float, ptr %0, i64 %1
    %v = load float, ptr %r, align 4
    ret float %v""", Float32, Tuple{Ptr{Float32}, Int64}, p, k)

lane() = (KernelInterface.get_local_id().x - 1) % Int64

function stepped_back_load!(out, x, off::Int64, k::Int64)
    i = lane()
    @inbounds out[i + 1] = byte_then_element(pointer(x, i + 1), off, k)
    return nothing
end

function raw_pointer_load!(out, p::Ptr{Float32}, k::Int64)
    i = lane()
    @inbounds out[i + 1] = element_of(p, k)
    return nothing
end

# The lane index is a zero extension, so it cannot be negative, and masked to a
# byte its byte offset is small.
function stepped_lane_load!(out, x, off::Int64)
    i = lane() & 255
    @inbounds out[i + 1] = byte_then_element(pointer(x), off, i)
    return nothing
end

"The `OpPtrAccessChain`s whose Element is a value loaded from memory, which may have either sign."
function loaded_element_chains(d::AbstractString)
    loaded = Set(m[1] for m in eachmatch(r"(%\w+) = OpLoad ", d))
    return [m.match for m in eachmatch(r"OpPtrAccessChain %\w+ %\w+ (%\w+)", d) if m[1] in loaded]
end

"The `OpPtrAccessChain`s whose Base was made from an integer address."
function chains_off_integer_addresses(d::AbstractString)
    made = Set(m[1] for m in eachmatch(r"(%\w+) = OpConvertUToPtr ", d))
    return [m.match for m in eachmatch(r"OpPtrAccessChain %\w+ (%\w+) %\w+", d) if m[1] in made]
end

@testset "a run-time step off a pointer made by address arithmetic" begin
    D = Lava.LavaDeviceArray{Float32,1}
    d, _ = compile_and_disasm(stepped_back_load!, Tuple{D, D, Int64, Int64})
    @test isempty(loaded_element_chains(d))
    check(d, "OpConvertPtrToU")
    d, _ = compile_and_disasm(raw_pointer_load!, Tuple{D, Ptr{Float32}, Int64})
    @test isempty(loaded_element_chains(d))
    # A step that cannot be negative or reach far keeps its access chain.
    d, _ = compile_and_disasm(stepped_lane_load!, Tuple{D, D, Int64})
    @test !isempty(chains_off_integer_addresses(d))
    @test isempty(wide_chains(d))
end

# NVIDIA wraps the byte offset of an access chain at 2^32, so an array of more than
# 4 GiB is read wrong through any step that reaches past that: a constant, a 64-bit
# index the kernel is passed, the product of two 32-bit ids, and a 32-bit index into
# an array of 4-byte elements (element 2^30 + 4 of a Float32 array read element 4
# on the RTX 3070 Laptop). Those are address arithmetic too, even from an array's own
# base; an index masked to a byte keeps its access chain.

function big_constant_load!(out, x)
    i = lane() & 255
    @inbounds out[i + 1] = x[2^32 + 4]
    return nothing
end

function passed_index_load!(out, x, k::Int64)
    i = lane() & 255
    @inbounds out[i + 1] = x[k]
    return nothing
end

function id_product_load!(out, x)
    i = lane()
    j = Int64(KernelInterface.get_global_id().y)
    @inbounds out[(i & 255) + 1] = x[i * j + 1]
    return nothing
end

function word_index_load!(out, x, k::UInt32)
    i = lane() & 255
    @inbounds out[i + 1] = x[Int64(k) + 1]
    return nothing
end

@testset "a step that may reach past byte 2^32 - 1" begin
    D = Lava.LavaDeviceArray{Float32,1}
    for (f, tt) in ((big_constant_load!, Tuple{D, D}), (passed_index_load!, Tuple{D, D, Int64}),
                    (id_product_load!, Tuple{D, D}), (word_index_load!, Tuple{D, D, UInt32}))
        d, _ = compile_and_disasm(f, tt)
        @test isempty(wide_chains(d))
        check(d, "OpConvertPtrToU")
        # the store to `out[i + 1]`
        check(d, "OpPtrAccessChain")
    end
end
