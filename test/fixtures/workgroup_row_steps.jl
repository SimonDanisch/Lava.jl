import KernelInterface as KI

# Rows of a workgroup vector tile, addressed as a pointer to one vector of the row
# plus the row's offset in bytes. Julia 1.13's LLVM writes MantleBLAS's staging store
# that way once LICM hoists the vector index out of the K loop:
#
#     %vector = getelementptr <4 x float>, ptr addrspace(3) @tile, i64 %v
#     %row = getelementptr i8, ptr addrspace(3) %vector, i64 %bytes
#
# LLVM 18 keeps the two in one typed GEP, so the shape is written out here.

const ROW_VECTOR = NTuple{4,VecElement{Float32}}

@inline row_vector(x::Float32) = (VecElement(x), VecElement(x), VecElement(x), VecElement(x))

@inline row_pointer(p::Core.LLVMPtr{ROW_VECTOR,3}, v::Int64, bytes::Int64) = Base.llvmcall("""
    %vector = getelementptr <4 x float>, ptr addrspace(3) %0, i64 %1
    %row = getelementptr i8, ptr addrspace(3) %vector, i64 %2
    ret ptr addrspace(3) %row
    """, Core.LLVMPtr{ROW_VECTOR,3}, Tuple{Core.LLVMPtr{ROW_VECTOR,3},Int64,Int64}, p, v, bytes)

@inline store_row_vector!(p::Core.LLVMPtr{ROW_VECTOR,3}, x::ROW_VECTOR) = Base.llvmcall("""
    store <4 x float> %1, ptr addrspace(3) %0, align 16
    ret void
    """, Cvoid, Tuple{Core.LLVMPtr{ROW_VECTOR,3},ROW_VECTOR}, p, x)

# 64 lanes and 64 rows of `LD` vectors: lane `t` writes vector `t & 3` of rows
# `t >> 2 + 16j` through one hoisted vector pointer, then the tile is read back in order.
# Vectors 4 and up of each row are never written and keep -1.
function workgroup_row_steps!(out, ::Val{LD}) where {LD}
    tile = KI.localmemory(ROW_VECTOR, Val((64LD,)))
    t = (KI.get_local_id().x - 1) % Int32
    @inbounds for i in t:Int32(64):Int32(64LD - 1)
        tile[i + Int32(1)] = row_vector(-1f0)
    end
    KI.barrier()
    v = Int64(t & Int32(3))
    for j in 0:3
        row = Int64(t >> Int32(2)) + 16j
        store_row_vector!(row_pointer(pointer(tile), v, row * 16LD), row_vector(Float32(row * LD + v)))
    end
    KI.barrier()
    @inbounds for i in t:Int32(64):Int32(64LD - 1)
        out[i + Int32(1)] = tile[i + Int32(1)][1].value
    end
    return nothing
end

# The GEMM's staging: two tiles, each lane's four row pointers per tile computed once
# before the K loop, one store through each per K block. Tile `a` walks rows along the
# lanes (a column-major A), tile `b` the vectors of a row (B). The last block's values stay.
function workgroup_staging_rows!(out, nblocks::Int32, ::Val{LD}) where {LD}
    a = KI.localmemory(ROW_VECTOR, Val((64LD,)))
    b = KI.localmemory(ROW_VECTOR, Val((64LD,)))
    t = (KI.get_local_id().x - 1) % Int32
    @inbounds for i in t:Int32(64):Int32(64LD - 1)
        a[i + Int32(1)] = row_vector(-1f0)
        b[i + Int32(1)] = row_vector(-1f0)
    end
    KI.barrier()
    Base.Cartesian.@nexprs 4 rep -> begin
        x_rep = Int64(t) + 64(rep - 1)
        pa_rep = row_pointer(pointer(a), x_rep >> 6, (x_rep & 63) * 16LD)
        pb_rep = row_pointer(pointer(b), x_rep & 3, (x_rep >> 2) * 16LD)
    end
    k = Int32(0)
    while k < nblocks
        Base.Cartesian.@nexprs 4 rep -> begin
            store_row_vector!(pa_rep, row_vector(Float32(1000k + (x_rep & 63) * LD + (x_rep >> 6))))
            store_row_vector!(pb_rep, row_vector(Float32(1000k + 500 + (x_rep >> 2) * LD + (x_rep & 3))))
        end
        KI.barrier()
        k += Int32(1)
    end
    @inbounds for i in t:Int32(64):Int32(64LD - 1)
        out[i + Int32(1)] = a[i + Int32(1)][1].value
        out[64LD + i + Int32(1)] = b[i + Int32(1)][1].value
    end
    return nothing
end

"What `workgroup_row_steps!` (`offset = 0`) and each tile of `workgroup_staging_rows!` leave."
row_steps_expected(LD, offset = 0) =
    Float32[i % LD < 4 ? offset + i : -1 for i in 0:64LD - 1]
