"""
    lower_bounded_stores!(mod::LLVM.Module)

Each `Shaders.bounded_store!` (`device/bounded_memory.jl`), a call
`_lava_bounded_store_*(address, offset, limit, value, align)`, as the selection SPIR-V
needs: its block ends in a branch on `offset < limit` to a block storing `value` at
`address + offset` (a PhysicalStorageBuffer pointer, aligned `align`), and the rest of the
block continues in a third, which both reach; its successors' phis are retargeted to it.
Runs after structurization: each store is a selection of its own, whose merge is the
block that follows, so the structurizer never sees them.
"""
function lower_bounded_stores!(mod::LLVM.Module)
    stores = [f for f in mod.functions if startswith(LLVM.name(f), "_lava_bounded_store_")]
    isempty(stores) && return nothing
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        for f in stores
            for call in [LLVM.user(u) for u in LLVM.uses(f)]
                lower_bounded_store!(builder, call::LLVM.CallInst)
            end
            isempty(LLVM.uses(f)) && LLVM.erase!(f)
        end
    end
    return nothing
end

function lower_bounded_store!(builder::LLVM.IRBuilder, call::LLVM.CallInst)
    address, offset, limit, value, align = LLVM.arguments(call)
    blk = LLVM.parent(call)
    store = LLVM.BasicBlock(LLVM.after(blk), "$(blk.name).bounded.store")
    rest = LLVM.BasicBlock(LLVM.after(store), "$(blk.name).bounded.rest")
    tail = LLVM.Instruction[]
    let next = LLVM.next(call)
        while next !== nothing
            push!(tail, next)
            next = LLVM.next(next)
        end
    end
    for t in tail
        LLVM.move!(t, LLVM.at_end(rest))
    end
    for s in rest.terminator.successors, phi in [i for i in s.instructions if i isa LLVM.PHIInst]
        retarget_incoming!(phi, blk, rest)
    end
    LLVM.position!(builder, LLVM.at_end(store))
    wide = LLVM.width(LLVM.value_type(offset)) < 64 ? LLVM.zext!(builder, offset, LLVM.Int64Type()) : offset
    ptr = LLVM.inttoptr!(builder, LLVM.add!(builder, address, wide), LLVM.PointerType(1))
    st = LLVM.store!(builder, value, ptr)
    LLVM.alignment!(st, convert(Int, align))
    LLVM.br!(builder, rest)
    LLVM.position!(builder, LLVM.at_end(blk))
    LLVM.br!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntULT, offset, limit), store, rest)
    LLVM.erase!(call)
    return nothing
end
