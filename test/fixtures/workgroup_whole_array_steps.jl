import KernelInterface as KI

# A store into the tail of a workgroup array, `tile[K - s + t]`, addressed the way
# LLVM writes it once it moves the constant `K` out of the index: one step over the
# whole array, then an index back into it (PPDocLayout's top-k candidates):
#
#     %p = getelementptr [64 x i32], ptr addrspace(3) @tile, i64 1, i64 %j
#
# The optimizer does not reproduce that shape from every kernel, so it is written out.

@inline tail_pointer(p::Core.LLVMPtr{Int32,3}, j::Int64) = Base.llvmcall("""
    %p = getelementptr [64 x i32], ptr addrspace(3) %0, i64 1, i64 %1
    ret ptr addrspace(3) %p
    """, Core.LLVMPtr{Int32,3}, Tuple{Core.LLVMPtr{Int32,3},Int64}, p, j)

@inline store_i32!(p::Core.LLVMPtr{Int32,3}, x::Int32) = Base.llvmcall("""
    store i32 %1, ptr addrspace(3) %0, align 4
    ret void
    """, Cvoid, Tuple{Core.LLVMPtr{Int32,3},Int32}, p, x)

# 64 lanes and a tile of 64: lanes `t <= shift` write `t` to `tile[64 - shift + t]`,
# the others leave 0; the tile is then read back in order.
function workgroup_tail_writes!(out, shift::Int32)
    tile = KI.localmemory(Int32, Val((64,)))
    t = KI.get_local_id().x % Int32
    @inbounds tile[t] = Int32(0)
    KI.barrier()
    # 0-based element `64 + j` is 1-based `64 - shift + t`.
    t <= shift && store_i32!(tail_pointer(pointer(tile), Int64(t - shift - Int32(1))), t)
    KI.barrier()
    @inbounds out[t] = tile[t]
    return nothing
end

"What `workgroup_tail_writes!` leaves."
tail_writes_expected(shift) = Int32[i > 64 - shift ? i - (64 - shift) : 0 for i in 1:64]
