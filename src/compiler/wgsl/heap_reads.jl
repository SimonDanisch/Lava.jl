"""Split a SPIR-V heap word index into its SSA base and a constant offset."""
function heap_word_offset(m::SpvModule, id::UInt32)
    c = get(m.constants, id, nothing)
    c isa SpvScalar && return (UInt32(0), UInt32(c.bits))
    inst = get(m.results, id, nothing)
    inst !== nothing && inst.opcode == 128 || return (id, UInt32(0)) # OpIAdd
    for (base, offset) in ((operand(inst, 3), operand(inst, 4)), (operand(inst, 4), operand(inst, 3)))
        c = get(m.constants, offset, nothing)
        if c isa SpvScalar
            root, delta = heap_word_offset(m, base)
            return (root, delta + UInt32(c.bits))
        end
    end
    return (id, UInt32(0))
end

"""Where this ordinary word load reads, as (heap, SSA word base, constant offset)."""
function heap_read_address(p::WGSLPrinter, inst::SpvInst)
    length(inst.operands) == 3 || return nothing  # Includes no volatile memory operand.
    operand(inst, 2) in p.uniformloads && return nothing
    ptr = get(p.m.results, operand(inst, 3), nothing)
    ptr !== nothing && ptr.opcode in (65, 66) || return nothing
    length(ptr.operands) == 6 && operand(ptr, 3) == p.heaparray || return nothing
    base, offset = heap_word_offset(p.m, operand(ptr, 6))
    return (operand(ptr, 4), base, offset)
end

"""Use one binding selection for consecutive ordinary heap reads in a basic block.

Only address arithmetic can intervene between loads. Stores, barriers and other
instructions close the run. The heap retains its scalar storage type so writes
to adjacent words have the same memory semantics.
"""
function coalesce_heap_reads!(p::WGSLPrinter, fn::SpvFunction)
    p.heaps > 1 && !iszero(p.heaparray) && p.heaparray ∉ p.atomics || return nothing
    ids = UInt32[]
    function finish!()
        width = length(ids)
        if width > 1
            for (lane, id) in enumerate(ids)
                p.heap_read_runs[id] = (first(ids), width, lane - 1)
            end
        end
        empty!(ids)
    end
    for block in fn.blocks
        address = (UInt32(0), UInt32(0), UInt32(0))
        for inst in block.body
            inst.opcode in (65, 66, 128) && continue # Access chain or address add.
            candidate = inst.opcode == 61 ? heap_read_address(p, inst) : nothing
            if candidate === nothing
                finish!()
                continue
            end
            heap, base, offset = address
            if length(ids) == 4 || candidate != (heap, base, offset + UInt32(length(ids)))
                finish!()
            end
            isempty(ids) && (address = candidate)
            push!(ids, operand(inst, 2))
        end
        finish!()
    end
    return nothing
end
