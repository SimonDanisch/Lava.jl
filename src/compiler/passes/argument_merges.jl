# A struct value is kept where it is stored: Julia passes a pointer to it. The kernel reads
# its arguments in place, from the argument buffer in device memory, so a value that is
# either an argument's field or one the kernel computed is a choice, a phi or a select,
# between a pointer into device memory and one into a local. SPIR-V has no pointer that is
# either: the two storage classes are two pointer types, and nothing converts one into the
# other (RADV crashed on the cast Lava emitted). The copy `byval` made of every argument made
# both locals; this pass copies only the object the choice is about, into a local, on the
# path that brings the argument's. Hikari's `hit_primitive`, `accel.empty` or a triangle a
# helper computed, is that object.

"""
    privateobject(v, dl) -> Union{Tuple{LLVM.AllocaInst,Int},Nothing}

The alloca `v` points into and the constant offset there, through GEPs and the first
operand of a phi or select that points into one; `nothing` for a pointer elsewhere or at a
run-time offset.
"""
privateobject(v::LLVM.Value, dl::LLVM.DataLayout) = privateobject(v, dl, Set{LLVM.Value}())
privateobject(::LLVM.Value, dl, seen) = nothing
privateobject(a::LLVM.AllocaInst, dl, seen) = (a, 0)
function privateobject(gep::LLVM.GetElementPtrInst, dl, seen)
    base = privateobject(gep.operands[1], dl, seen)
    base === nothing && return nothing
    offset = constant_gep_offset(gep, dl)
    return offset === nothing ? nothing : (first(base), last(base) + offset)
end
function privateobject(merge::Union{LLVM.PHIInst,LLVM.SelectInst}, dl, seen)
    merge in seen && return nothing
    push!(seen, merge)
    for v in mergedvalues(merge)
        object = privateobject(v, dl, seen)
        object === nothing || return object
    end
    return nothing
end

"""The type of the member of `T` that starts at byte `offset`, the outermost one."""
function typeat(T::LLVM.LLVMType, offset::Int, dl::LLVM.DataLayout)
    offset == 0 && return T
    if T isa LLVM.StructType
        for (i, member) in enumerate(LLVM.elements(T))
            start = Int(LLVM.API.LLVMOffsetOfElement(dl, T, i - 1))
            start <= offset < start + Int(LLVM.API.LLVMABISizeOfType(dl, member)) &&
                return typeat(member, offset - start, dl)
        end
    elseif T isa LLVM.ArrayType
        element = LLVM.element_type(T)
        return typeat(element, offset % Int(LLVM.API.LLVMABISizeOfType(dl, element)), dl)
    end
    error("no member of $T starts at byte $offset")
end

"""
The object a local copy is of: its type and alignment, the allocas go before `entry`, the
kernel's first instruction.
"""
struct LocalCopy
    builder::LLVM.IRBuilder
    entry::LLVM.Instruction
    type::LLVM.LLVMType
    align::Int
end

"""A local copy of the object at `from`, made before `at`."""
function (c::LocalCopy)(from::LLVM.Value, at::LLVM.Instruction)
    LLVM.position!(c.builder, insertion_point(c.entry))
    slot = LLVM.alloca!(c.builder, c.type, "argument_copy")
    slot.alignment = c.align
    LLVM.position!(c.builder, insertion_point(at))
    value = LLVM.load!(c.builder, c.type, from)
    value.alignment = c.align
    LLVM.store!(c.builder, value, slot).alignment = c.align
    return slot
end

# Replace each argument choice of `merge` by a local copy; how many it replaced.
function copyinto!(phi::LLVM.PHIInst, argument, copy::LocalCopy)
    n = 0
    for (i, (v, from)) in enumerate(LLVM.incoming(phi))
        argument(v) || continue
        LLVM.API.LLVMSetOperand(phi, i - 1, copy(v, LLVM.terminator(from)))
        n += 1
    end
    return n
end
function copyinto!(select::LLVM.SelectInst, argument, copy::LocalCopy)
    n = 0
    for i in (2, 3)
        v = select.operands[i]
        argument(v) || continue
        LLVM.operands(select)[i] = copy(v, select)
        n += 1
    end
    return n
end
# The same for operand `i` of a call, the choice a helper's parameter makes among its calls.
function copyinto!(call::LLVM.CallInst, i::Int, argument, copy::LocalCopy)
    v = LLVM.operands(call)[i]
    argument(v) || return 0
    LLVM.operands(call)[i] = copy(v, call)
    return 1
end

"""The calls of `fn`, those that call it rather than pass it."""
calls(fn::LLVM.Function) =
    LLVM.CallInst[LLVM.user(u) for u in LLVM.uses(fn)
                  if LLVM.user(u) isa LLVM.CallInst && LLVM.called_operand(LLVM.user(u)) == fn]

"""The first instruction of the function `inst` is in, where its locals go."""
functionentry(inst::LLVM.Instruction) =
    first(LLVM.instructions(first(LLVM.blocks(LLVM.parent(LLVM.parent(inst))))))

"""
    copy_merged_arguments!(mod, kernel, slots) -> Int

Give every phi or select of `kernel`, and of the helpers it passes arguments to, that
chooses between a pointer into an argument's bytes and one into a local (`privateobject`) a local copy of the argument's object where
it chooses the argument's: at the end of the edge that brings it, before the select. The
object is what the local is, the member at the local's offset. A helper's pointer
parameter is such a choice too, made by its calls: Lava's `cartesian_at` gets
KernelAbstractions' iteration space, an argument, from one call and a `CartesianIndices`
the kernel built from another. Each call that passes the argument's bytes passes a local
copy, made before the call. Returns how many copies it made.
"""
function copy_merged_arguments!(mod::LLVM.Module, kernel::LLVM.Function, slots::Vector{ArgumentSlot})
    push = get(LLVM.globals(mod), "__push_constants", nothing)
    push === nothing && return 0
    dl = LLVM.datalayout(mod)
    o = origins(kernel, push, slots, dl)
    argument(v) = get(o, v, nothing) isa ArgumentBytes
    copies = 0
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        for fn in LLVM.functions(mod)
            isempty(LLVM.blocks(fn)) && continue
            entry = first(LLVM.instructions(first(LLVM.blocks(fn))))
            for bb in LLVM.blocks(fn), merge in collect(LLVM.instructions(bb))
                merge isa Union{LLVM.PHIInst,LLVM.SelectInst} && merge.value_type isa LLVM.PointerType || continue
                any(argument, mergedvalues(merge)) || continue
                object = privateobject(merge, dl)
                object === nothing && continue
                alloca, offset = object
                T = typeat(LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca)), offset, dl)
                copies += copyinto!(merge, argument, LocalCopy(builder, entry, T, Int(LLVM.API.LLVMGetAlignment(alloca))))
            end
        end
        for fn in LLVM.functions(mod)
            isempty(LLVM.blocks(fn)) && continue
            sites = calls(fn)
            isempty(sites) && continue
            for (i, param) in enumerate(LLVM.parameters(fn))
                param.value_type isa LLVM.PointerType || continue
                passed = [LLVM.operands(call)[i] for call in sites]
                any(argument, passed) || continue
                at = findfirst(v -> privateobject(v, dl) !== nothing, passed)
                at === nothing && continue
                alloca, offset = privateobject(passed[at], dl)
                T = typeat(LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca)), offset, dl)
                align = Int(LLVM.API.LLVMGetAlignment(alloca))
                for call in sites
                    copies += copyinto!(call, i, argument, LocalCopy(builder, functionentry(call), T, align))
                end
            end
        end
    end
    return copies
end
