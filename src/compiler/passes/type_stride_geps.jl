# LLVM pass: give a stride address back the type it is accessed with.
#
# From Julia 1.14 on, the address of element `i` behind a `Ptr{Float64}` is
#
#     %p = getelementptr inbounds [8 x i8], ptr %base, i64 %i
#
# where Julia up to 1.13 wrote `getelementptr inbounds double, ptr %base, i64 %i`. The
# array of bytes says how far apart the elements are and nothing else: LLVM is taking
# the types off addresses, Julia's code generator follows, and from LLVM 23 on
# InstCombine rewrites a typed element address it meets the same way.
#
# The passes after this one and the SPIR-V emitter read what an address points to off
# its GEP, and of `[8 x i8]` they make a pointer to bytes. The emitter still loads the
# `double` in one piece (`stride_alignment`), but from an address it computes as an
# integer and converts, where it had an `OpPtrAccessChain` into a pointer to `double`.
# The typed form is the one the emitter's paths for device memory were written for
# and tried on drivers with, so an address gets it back where the function still says
# what its type is.
#
# What the address points to is still written down, in the loads and stores through
# it. They reach the element directly, or a constant number of elements further on,
# which is written in bytes as well:
#
#     %p = getelementptr [4 x i8], ptr %base, i64 %i        ; Julia counts from one:
#     %q = getelementptr i8, ptr %p, i64 -4                 ; one element back
#     %x = load float, ptr %q
#
# Where all of them read and write one type that is as large as the stride, the
# element is of that type, and the GEPs get it back, as Julia up to 1.13 wrote them:
#
#     %p = getelementptr float, ptr %base, i64 %i
#     %q = getelementptr float, ptr %p, i64 -1
#
# Everything else stays a stride, which the emitter addresses by its bytes and takes
# the alignment of from how far apart they are:
#
# - an element that is accessed with more than one type, or in parts: a struct or a
#   tuple, whose fields are reached through byte offsets. Julia up to 1.13 named its
#   type on the address; from 1.14 on the function no longer says what it is.
# - an address that goes anywhere but into loads and stores.
# - memory of the kernel's own, private (an alloca) or shared by the workgroup: its
#   type is that of the allocation, and the passes for it rewrite its accesses.

isbyte(type::LLVM.LLVMType) = type isa LLVM.IntegerType && type.width == 8

"The stride in bytes of `gep` if it is a stride address (one index into an array of bytes), else `nothing`."
function stride_bytes(gep::LLVM.GetElementPtrInst)
    length(LLVM.operands(gep)) == 2 || return nothing
    source = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    source isa LLVM.ArrayType && isbyte(source.element_type) || return nothing
    return Int(source.length)
end

"""
Whether `pointer` is into memory the kernel declares itself: an alloca or a global
(workgroup memory), directly or through GEPs.
"""
function into_own_memory(pointer::LLVM.Value)
    while pointer isa LLVM.GetElementPtrInst
        pointer = first(LLVM.operands(pointer))
    end
    return pointer isa LLVM.AllocaInst || pointer isa LLVM.GlobalVariable || pointer isa LLVM.ConstantExpr
end

"The constant number of bytes `gep` steps from `address`, if that is all it does, else `nothing`."
function byte_step(gep::LLVM.GetElementPtrInst, address::LLVM.Value)
    operands = LLVM.operands(gep)
    length(operands) == 2 && operands[1] == address || return nothing
    isbyte(LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))) || return nothing
    operands[2] isa LLVM.ConstantInt || return nothing
    return convert(Int, operands[2])
end

"""
    accessed_type(address) -> LLVM.LLVMType or nothing

The type that every use of `address` loads or stores through it; `nothing` if there is
no use, the uses do not agree on one, or one of them does something else with the
address.
"""
function accessed_type(address::LLVM.Value)
    accessed = nothing
    for use in LLVM.uses(address)
        user = LLVM.user(use)
        type = if user isa LLVM.LoadInst
            LLVM.value_type(user)
        elseif user isa LLVM.StoreInst && LLVM.operands(user)[1] != address
            # stored through, not stored somewhere as a value
            LLVM.value_type(LLVM.operands(user)[1])
        else
            return nothing
        end
        accessed === nothing || accessed == type || return nothing
        accessed = type
    end
    return accessed
end

"""
    element_accesses(address) -> (type, steps) or nothing

How the element at the stride address `address` is accessed: the one type that is
loaded and stored, at the element's start or a constant number of bytes from it, and
those byte steps as `gep => bytes`. `nothing` if the accesses do not agree on a type
or the address is used in any other way.
"""
function element_accesses(address::LLVM.GetElementPtrInst)
    accessed = nothing
    steps = Pair{LLVM.GetElementPtrInst, Int}[]
    for use in LLVM.uses(address)
        user = LLVM.user(use)
        type = if user isa LLVM.GetElementPtrInst
            bytes = byte_step(user, address)
            bytes === nothing && return nothing
            push!(steps, user => bytes)
            accessed_type(user)
        elseif user isa LLVM.LoadInst
            LLVM.value_type(user)
        elseif user isa LLVM.StoreInst && LLVM.operands(user)[1] != address
            LLVM.value_type(LLVM.operands(user)[1])
        else
            return nothing
        end
        type === nothing && return nothing
        accessed === nothing || accessed == type || return nothing
        accessed = type
    end
    accessed === nothing && return nothing
    return accessed, steps
end

"`gep` with the source element type `type` and the indices `indices`, in its place."
function retyped!(builder::LLVM.IRBuilder, gep::LLVM.GetElementPtrInst, type::LLVM.LLVMType,
                  base::LLVM.Value, indices::Vector{LLVM.Value})
    name = LLVM.name(gep)
    LLVM.name!(gep, "")
    # the builder takes the debug location of the instruction it stands before
    LLVM.position!(builder, LLVM.before(gep))
    typed = LLVM.gep!(builder, type, base, indices, name)
    LLVM.API.LLVMSetIsInBounds(typed, LLVM.API.LLVMIsInBounds(gep))
    LLVM.replace_uses!(gep, typed)
    LLVM.erase!(gep)
    return typed
end

"""
    type_stride_gep!(builder, gep, layout) -> Bool

Give the stride address `gep` and the byte steps from it the type its element is
accessed with, if there is one (see the top of this file). Returns whether it did.
"""
function type_stride_gep!(builder::LLVM.IRBuilder, gep::LLVM.GetElementPtrInst, layout::LLVM.DataLayout)
    stride = stride_bytes(gep)
    base, index = LLVM.operands(gep)
    into_own_memory(base) && return false
    accesses = element_accesses(gep)
    accesses === nothing && return false
    accessed, steps = accesses
    Int(LLVM.abi_size(layout, accessed)) == stride || return false
    all(step -> step.second % stride == 0, steps) || return false
    index_type = LLVM.value_type(index)
    typed = retyped!(builder, gep, accessed, base, LLVM.Value[index])
    for (step, bytes) in steps
        retyped!(builder, step, accessed, typed, LLVM.Value[LLVM.ConstantInt(index_type, bytes ÷ stride)])
    end
    return true
end

"""
    type_stride_geps!(mod::LLVM.Module) -> Bool

Retype every stride address of `mod` whose element is accessed with one type of the
stride's size (see the top of this file). Returns whether anything changed.
"""
function type_stride_geps!(mod::LLVM.Module)
    layout = LLVM.datalayout(mod)
    changed = false
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        for f in LLVM.functions(mod), bb in LLVM.blocks(f)
            # Collected first: retyping replaces the stride and the steps from it. A
            # step is a GEP of bytes, never a stride, so no collected one disappears.
            strides = [inst for inst in LLVM.instructions(bb)
                       if inst isa LLVM.GetElementPtrInst && stride_bytes(inst) !== nothing]
            for gep in strides
                changed |= type_stride_gep!(builder, gep, layout)
            end
        end
    end
    return changed
end
