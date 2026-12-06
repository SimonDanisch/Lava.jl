# Tier 1: a PhysicalStorageBuffer pointer stepped by an element that may be
# negative is address arithmetic, not `OpPtrAccessChain`.
#
# NVIDIA steps an `OpPtrAccessChain` Element as an unsigned 32-bit count, where
# SPIR-V's is signed: on an RTX 3070 Laptop (driver 621.47) element 2^32 + 3
# reads element 3 and a run-time element -1 loses the device; on an RTX 4000 Ada
# (driver 595) a constant -1 read 0.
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
    # Steps from the arrays' own base pointers keep their access chains.
    check(d, "OpPtrAccessChain")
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

# The lane index is a zero extension, so it cannot be negative.
function stepped_lane_load!(out, x, off::Int64)
    i = lane()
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
    # A step that cannot be negative keeps its access chain.
    d, _ = compile_and_disasm(stepped_lane_load!, Tuple{D, D, Int64})
    @test !isempty(chains_off_integer_addresses(d))
end
