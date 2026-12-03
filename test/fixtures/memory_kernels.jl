import KernelInterface as KI
using StaticArrays: MVector

# A copy with an unaligned head and a tail smaller than one word. The source
# and destination may alias for memmove, so the compiler must read before it writes.
@generated function fixture_copy_bytes(::Val{overlap}, dest::UInt64, src::UInt64) where {overlap}
    op = overlap ? "memmove" : "memcpy"
    count = overlap ? 13 : 11
    ir = """
        declare void @llvm.$op.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
        define void @entry(i64 %dst, i64 %src) {
            %d = inttoptr i64 %dst to ptr addrspace(1)
            %s = inttoptr i64 %src to ptr addrspace(1)
            call void @llvm.$op.p1.p1.i64(ptr addrspace(1) align 1 %d,
                ptr addrspace(1) align 1 %s, i64 $count, i1 false)
            ret void
        }
        """
    return :(Base.llvmcall(($ir, "entry"), Cvoid, Tuple{UInt64,UInt64}, dest, src))
end

function memory_copy_bytes!(dest, src, dest_first, src_first, overlap)
    fixture_copy_bytes(overlap, UInt64(pointer(dest, dest_first)), UInt64(pointer(src, src_first)))
    return nothing
end

@generated function fixture_fill_bytes(::Val{stride}, dest::UInt64, fill::UInt8,
                                        count::UInt64) where {stride}
    ir = """
        declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)
        define void @entry(i64 %dst, i8 %fill, i64 %count) {
            %d = inttoptr i64 %dst to ptr addrspace(1)
            %size = mul i64 %count, $stride
            call void @llvm.memset.p1.i64(ptr addrspace(1) align 1 %d, i8 %fill, i64 %size, i1 false)
            ret void
        }
        """
    return :(Base.llvmcall(($ir, "entry"), Cvoid, Tuple{UInt64,UInt8,UInt64}, dest, fill, count))
end

function memory_fill_bytes!(dest, first, fill, count, stride)
    fixture_fill_bytes(stride, UInt64(pointer(dest, first)), fill, count)
    return nothing
end

function memory_fill_fixed!(dest, first, fill)
    fixture_fill_bytes(Val(1), UInt64(pointer(dest, first)), fill, UInt64(11))
    return nothing
end

# Each lane fills its own array of six-byte records. Runtime row/field selectors
# land at several different subword offsets, including two slots of the same word.
function memory_private_records!(out, input, rows, fields)
    i = Int(KI.get_global_id().x)
    records = MVector{7,NTuple{3,UInt16}}(undef)
    @inbounds for row in 1:7
        records[row] = (input[3row - 2] ⊻ UInt16(i), input[3row - 1], input[3row])
    end
    @inbounds begin
        row = Int(rows[i])
        field = Int(fields[i])
        record = records[row]
        records[row] = (record[1], record[2] + UInt16(i), record[3])
        out[i] = records[row][field]
    end
    return nothing
end

# All lanes observe the previous lane's whole record after the barrier,
# including the wraparound lane.
function memory_workgroup_records!(out, input)
    local_id = Int(KI.get_local_id().x)
    global_id = Int(KI.get_global_id().x)
    tile = KI.localmemory(NTuple{3,UInt32}, Val((8,)))
    @inbounds tile[local_id] = input[global_id]
    KI.barrier()
    previous = local_id == 1 ? 8 : local_id - 1
    @inbounds out[global_id] = tile[previous]
    return nothing
end
