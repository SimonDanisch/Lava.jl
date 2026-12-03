# LLVM pass: Lift byte-offset GEPs on struct/array allocas to typed GEPs.
#
# Ported from Abacus compilation.jl (lift_byte_geps_on_allocas!, byte_offset_to_gep_indices!).
# This is the most complex LLVM pass in the pipeline (~300+ lines).
#
# Problem:
#   After SROA partially decomposes struct allocas, it rewrites accesses as:
#       %p = getelementptr i8, ptr %alloca, i64 <byte_offset>
#   The SPIR-V emitter (and llc) needs typed GEPs to recover struct member info
#   for OpAccessChain generation. Byte-offset GEPs have no type information.
#
# Solution:
#   Convert to typed GEPs using the alloca's known type:
#       %p = getelementptr %struct_type, ptr %alloca, 0, <member_path...>
#
# Four sub-patterns are handled:
#   1. Byte-offset GEPs on struct allocas (main pattern)
#   2. Element-typed flat GEPs on array allocas (gep float, ptr [3xfloat], idx)
#   3. Direct store/load to array alloca (missing gep [3xfloat], ptr, 0, 0)
#   4. Flat GEP chains on alloca-derived typed GEPs (merge chain into single GEP)
#
# This pass runs TWICE in the pipeline:
#   - After initial SROA+InstCombine (to recover types before structurization)
#   - After StructurizeCFG+InstCombine (to fix any new byte-GEPs from reg2mem)

"""
    compute_zero_index_path(ty::LLVM.LLVMType) -> Vector{Int} or nothing

Navigate through nested struct/array types following index 0 at each level until
reaching a scalar (non-composite) type. Returns the index path (excluding the
leading 0 for the base pointer).

Example: for `{ { [1 x [1 x [1 x i64]]], ... } }` returns [0, 0, 0, 0, 0]
"""
function compute_zero_index_path(ty::LLVM.LLVMType)
    path = Int[]
    current = ty
    while current isa LLVM.StructType || current isa LLVM.ArrayType
        push!(path, 0)
        if current isa LLVM.StructType
            elems = current.elements
            isempty(elems) && return nothing
            current = first(elems)
        elseif current isa LLVM.ArrayType
            current.length == 0 && return nothing
            current = current.element_type
        end
    end
    return path
end

"""
    zero_leaf_type(ty) -> LLVM.LLVMType

The scalar at the end of `ty`'s zero-index path (see [`compute_zero_index_path`](@ref)):
what a load or store at offset 0 of a `ty` reads or writes, unless it is type-punned.
"""
function zero_leaf_type(ty::LLVM.LLVMType)
    while ty isa LLVM.StructType || ty isa LLVM.ArrayType
        ty = ty isa LLVM.StructType ? first(ty.elements) : ty.element_type
    end
    return ty
end

"""
    byte_offset_to_gep_indices(type, offset, dl, stop_at_aggregate) -> Vector{Int} or nothing

Map a byte offset within a struct/array type to a sequence of GEP indices.

If `stop_at_aggregate` is true, stop navigating when the remaining offset is 0
and the current type is an aggregate (struct/array). This is needed when the GEP
result is used as the base of another typed GEP (e.g., variable-indexed array access).

If `stop_at_aggregate` is false, navigate all the way to the scalar leaf field.
"""
function byte_offset_to_gep_indices(type::LLVM.LLVMType, offset::Int,
                                      dl::LLVM.DataLayout, stop_at_aggregate::Bool)
    indices = Int[]
    resolve_offset!(indices, type, offset, dl, stop_at_aggregate) && return indices
    return nothing
end

function resolve_offset!(indices::Vector{Int}, type::LLVM.LLVMType, offset::Int,
                           dl::LLVM.DataLayout, stop_at_aggregate::Bool)
    # At aggregate boundary with offset=0: stop if we want aggregate-level navigation
    if offset == 0 && stop_at_aggregate
        return true
    end
    # At scalar leaf with offset=0: always stop
    if offset == 0 && !(type isa LLVM.StructType) && !(type isa LLVM.ArrayType)
        return true
    end

    if type isa LLVM.StructType
        n = LLVM.API.LLVMCountStructElementTypes(type)
        for i in 0:(n-1)
            member_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, type, i))
            member_type = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(type, i))
            member_size = Int(LLVM.storage_size(dl, member_type))
            if offset >= member_offset && offset < member_offset + member_size
                push!(indices, i)
                return resolve_offset!(indices, member_type,
                                        offset - member_offset, dl, stop_at_aggregate)
            end
        end
        return false  # offset lands in padding

    elseif type isa LLVM.ArrayType
        elem_type = type.element_type
        elem_size = Int(LLVM.storage_size(dl, elem_type))
        elem_size == 0 && return false
        n = type.length
        idx = div(offset, elem_size)
        idx < n || return false
        push!(indices, idx)
        return resolve_offset!(indices, elem_type, offset - idx * elem_size, dl,
                                stop_at_aggregate)

    else
        return offset == 0
    end
end

"""
    strided_offset(v) -> (index, stride, constant) or nothing

`v` written as `stride * index + constant` with a constant stride, from `mul`, `shl` and constant `add` /
`or disjoint` steps; `nothing` if it is not of that form.
"""
function strided_offset(v::LLVM.Value)
    v isa LLVM.Instruction || return nothing
    op = LLVM.opcode(v)
    ops = v.operands
    length(ops) == 2 || return nothing
    a, b = ops[1], ops[2]
    if op == LLVM.API.LLVMMul
        b isa LLVM.ConstantInt && return (a, convert(Int, b), 0)
        a isa LLVM.ConstantInt && return (b, convert(Int, a), 0)
    elseif op == LLVM.API.LLVMShl
        b isa LLVM.ConstantInt && return (a, 1 << convert(Int, b), 0)
    elseif op == LLVM.API.LLVMAdd || (op == LLVM.API.LLVMOr && LLVM.API.LLVMGetIsDisjoint(v) != 0)
        a isa LLVM.ConstantInt && ((a, b) = (b, a))
        b isa LLVM.ConstantInt || return nothing
        s = strided_offset(a)
        s === nothing && return nothing
        return (s[1], s[2], s[3] + convert(Int, b))
    end
    return nothing
end

"""
    stride_arrays(ty, stride, dl) -> [(path, base_offset, array_type)]

The arrays inside `ty` (through structs and single-element wrappers) whose elements are `stride` bytes apart.
"""
function stride_arrays(ty::LLVM.LLVMType, stride::Int, dl::LLVM.DataLayout)
    found = Tuple{Vector{Int},Int,LLVM.ArrayType}[]
    walk(t, base, path) =
        if t isa LLVM.StructType
            for (i, mt) in enumerate(t.elements)
                walk(mt, base + Int(LLVM.API.LLVMOffsetOfElement(dl, t, i - 1)), [path; i - 1])
            end
        elseif t isa LLVM.ArrayType
            es = Int(LLVM.storage_size(dl, t.element_type))
            if t.length > 1 && es == stride
                push!(found, (path, base, t))
            elseif t.length == 1
                walk(t.element_type, base, [path; 0])
            end
        end
    walk(ty, 0, Int[])
    return found
end

"""
    lift_strided_byte_geps!(mod)

Pattern 1 with a RUNTIME offset: `gep i8, ptr %alloca, (stride * %i + C)` where the alloca holds exactly one
array whose elements are `stride` bytes apart (a tuple of boxes captured in a closure, read in a loop LLVM kept
rolled). Rewritten as `gep %T, ptr %alloca, 0, <path to the array>, %i + fld(C - B, stride), <leaf path of
mod(C - B, stride)>`, B the array's offset. Left alone (as before) when the array is ambiguous or a user is
not a plain load/store of the leaf's size. Without this the untyped byte GEP reached SPIR-V and every element
read as element 0 (WaterLily's measure! saw only the first of a fence's slats, s162).
"""
const LIFT_STRIDED_GEPS = Ref(true)   # off only to compare a test run without this pass

function lift_strided_byte_geps!(mod::LLVM.Module)
    LIFT_STRIDED_GEPS[] || return mod
    dl = mod.datalayout
    for f in mod.functions
        isempty(f.blocks) && continue
        work = Tuple{LLVM.Instruction,LLVM.Instruction,LLVM.LLVMType,Vector{Int},Any,Vector{Int}}[]
        for inst in first(f.blocks).instructions
            inst isa LLVM.AllocaInst || continue
            at = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(inst))
            (at isa LLVM.StructType || at isa LLVM.ArrayType) || continue
            for use in inst.uses
                g = use.user
                g isa LLVM.GetElementPtrInst || continue
                LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(g)) == LLVM.Int8Type() || continue
                ops = g.operands
                (length(ops) == 2 && ops[1] == inst && !(ops[2] isa LLVM.ConstantInt)) || continue
                so = strided_offset(ops[2])
                so === nothing && continue
                idx, stride, C = so
                stride > 0 || continue
                cands = stride_arrays(at, stride, dl)
                length(cands) == 1 || continue
                path, B, arr = only(cands)
                q, r = fld(C - B, stride), Base.mod(C - B, stride)   # `mod` here is the module
                inner = byte_offset_to_gep_indices(arr.element_type, r, dl, false)
                inner === nothing && continue
                leaf = arr.element_type
                for k in inner
                    leaf = leaf isa LLVM.StructType ? LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(leaf, k)) :
                           leaf.element_type
                end
                # numbers only: a pointer slot read at a runtime index has its own pointee recovery
                # (test_dynamic_tuple_index.jl), which a typed chain here would contradict
                (leaf isa LLVM.FloatingPointType || leaf isa LLVM.IntegerType || leaf isa LLVM.VectorType) || continue
                lsize = Int(LLVM.storage_size(dl, leaf))
                ok = true
                for u in g.uses
                    usr = u.user
                    if usr isa LLVM.LoadInst
                        ok &= Int(LLVM.storage_size(dl, usr.value_type)) == lsize
                    elseif usr isa LLVM.StoreInst
                        ok &= usr.operands[2] == g && Int(LLVM.storage_size(dl, usr.operands[1].value_type)) == lsize
                    else
                        ok = false
                    end
                end
                ok || continue
                push!(work, (inst, g, at, path, (idx, q), inner))
            end
        end
        for (alloca, g, at, path, (idx, q), inner) in work
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(g))
                i = q == 0 ? idx : LLVM.add!(builder, idx, LLVM.ConstantInt(idx.value_type, q), "strided_idx")
                i32 = LLVM.Int32Type()
                vals = LLVM.Value[LLVM.ConstantInt(i32, 0)]
                append!(vals, [LLVM.ConstantInt(i32, p) for p in path])
                push!(vals, i)
                append!(vals, [LLVM.ConstantInt(i32, k) for k in inner])
                ng = LLVM.gep!(builder, at, alloca, vals, "typed_gep_strided")
                LLVM.API.LLVMSetIsInBounds(ng, LLVM.API.LLVMIsInBounds(g))
                LLVM.replace_uses!(g, ng)
            end
            LLVM.erase!(g)
        end
    end
    return mod
end

"""Position IRBuilder right after `inst`, handling the case where inst is in
the entry block (allocas). This ensures GEPs placed here dominate all uses."""
function position_after!(builder::LLVM.IRBuilder, inst::LLVM.Instruction)
    next = LLVM.API.LLVMGetNextInstruction(inst)
    if next != C_NULL
        LLVM.position!(builder, insertion_point(LLVM.Instruction(next)))
    else
        # inst is last in block — position at end
        bb = inst.parent
        LLVM.position!(builder, insertion_point(bb))
    end
end

"""
    split_wide_access!(access, alloca, array_type) -> Bool

Split a load or store that covers several integer elements of an array alloca, such as
`store i64 %v, ptr %a` on `%a = alloca [2 x i32]`, into one access per element, and say
whether it did. LLVM merges a pair of `UInt32` fields into one `i64` like this, e.g. for a
`Raycore.SetKey` that a `phi` picks. The alloca retyping pass splits these too, but it
leaves alone an alloca that is also passed to a call, and indexing such an alloca in `i64`
gives a pointer whose type differs from the stored object's, which SPIR-V rejects.

Floating-point elements are split the same way, each part bitcast to and from the
element: a `ComplexF32` argument lands in a `[2 x float]` alloca as one `i64` store.
"""
function split_wide_access!(access::LLVM.Instruction, alloca::LLVM.Instruction, array_type::LLVM.ArrayType)
    elem = array_type.element_type
    (elem isa LLVM.IntegerType || elem isa LLVM.FloatingPointType) || return false
    wide = access isa LLVM.StoreInst ? access.operands[1].value_type : access.value_type
    wide isa LLVM.IntegerType || return false
    bits = scalar_bit_width(elem)
    bits === nothing && return false
    (wide.width > bits && wide.width % bits == 0) || return false
    parts = wide.width ÷ bits
    parts <= array_type.length || return false
    i64 = LLVM.Int64Type()
    part_ty = LLVM.IntType(bits)
    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(access))
        slot(p) = LLVM.gep!(builder, array_type, alloca,
                            LLVM.Value[LLVM.ConstantInt(i64, 0), LLVM.ConstantInt(i64, p)], "wide_part")
        as_elem(v) = elem == part_ty ? v : LLVM.bitcast!(builder, v, elem)
        as_part(v) = elem == part_ty ? v : LLVM.bitcast!(builder, v, part_ty)
        if access isa LLVM.StoreInst
            v = access.operands[1]
            for p in 0:(parts - 1)
                shifted = p == 0 ? v : LLVM.lshr!(builder, v, LLVM.ConstantInt(wide, p * bits))
                LLVM.store!(builder, as_elem(LLVM.trunc!(builder, shifted, part_ty)), slot(p))
            end
        else
            combined = nothing
            for p in 0:(parts - 1)
                part = LLVM.zext!(builder, as_part(LLVM.load!(builder, elem, slot(p))), wide)
                part = p == 0 ? part : LLVM.shl!(builder, part, LLVM.ConstantInt(wide, p * bits))
                combined = combined === nothing ? part : LLVM.or!(builder, combined, part)
            end
            LLVM.replace_uses!(access, combined)
        end
    end
    return true
end

"""
    lift_byte_geps_on_allocas!(mod::LLVM.Module)

Convert byte-offset GEPs on struct/array allocas to properly typed struct GEPs.

After SROA partially decomposes struct allocas, it rewrites accesses as:
    %p = getelementptr i8, ptr %alloca, <byte_offset>
This pass converts them to:
    %p = getelementptr %alloca_type, ptr %alloca, 0, <member_path...>
giving the SPIR-V emitter the type information it needs for OpAccessChain.

Handles four sub-patterns:
1. Byte-offset GEPs on struct allocas (the main pattern)
2. Element-typed flat GEPs on array allocas
3. Direct store/load of element type to array alloca
4. Flat GEP chains on alloca-derived typed GEPs (merged iteratively)
"""
#     split_wide_access!(access, alloca, array_type) -> Bool
#
function lift_byte_geps_on_allocas!(mod::LLVM.Module)
    dl = mod.datalayout
    lift_strided_byte_geps!(mod)

    for f in mod.functions
        isempty(f.blocks) && continue

        # Collect all allocas with aggregate types (struct or array)
        allocas = Pair{LLVM.Instruction, LLVM.LLVMType}[]
        for inst in first(f.blocks).instructions
            inst isa LLVM.AllocaInst || continue
            at = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(inst))
            (at isa LLVM.StructType || at isa LLVM.ArrayType) || continue
            push!(allocas, inst => at)
        end
        isempty(allocas) && continue

        to_erase = LLVM.Instruction[]

        for (alloca_inst, alloca_type) in allocas
            # ------------------------------------------------------------------
            # Pattern 1: Byte-offset GEPs that use this alloca as base.
            #   %p = getelementptr [inbounds] i8, ptr %alloca, i64 <const>
            # ------------------------------------------------------------------
            for use in alloca_inst.uses
                user = use.user
                user isa LLVM.GetElementPtrInst || continue

                # Check if this is a byte-offset GEP (source element type = i8)
                src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
                src_ty == LLVM.Int8Type() || continue

                # Get the byte offset (must be a constant)
                ops = user.operands
                length(ops) == 2 || continue  # expecting: ptr, offset
                offset_val = ops[2]
                offset_val isa LLVM.ConstantInt || continue
                byte_offset = convert(Int, offset_val)

                # Classify users: typed-GEP users need aggregate depth,
                # load/store users need leaf depth.
                has_typed_gep_users = false
                has_leaf_users = false
                for u in user.uses
                    usr = u.user
                    if usr isa LLVM.GetElementPtrInst
                        u_src = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(usr))
                        if u_src != LLVM.Int8Type()
                            has_typed_gep_users = true
                        else
                            has_leaf_users = true
                        end
                    else
                        has_leaf_users = true
                    end
                end

                is_inbounds = LLVM.API.LLVMIsInBounds(user)

                # Helper to build a typed GEP from index path
                function build_typed_gep(builder, indices, name)
                    idx_vals = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), 0)]
                    for idx in indices
                        push!(idx_vals, LLVM.ConstantInt(LLVM.Int32Type(), idx))
                    end
                    gep = LLVM.gep!(builder, alloca_type, alloca_inst, idx_vals, name)
                    LLVM.API.LLVMSetIsInBounds(gep, is_inbounds)
                    return gep
                end

                if has_typed_gep_users && has_leaf_users
                    # DUAL-USE: the same byte-offset GEP is used by both:
                    # 1. Typed GEPs (e.g., variable-indexed array access)
                    # 2. Loads/stores (need scalar leaf pointer)
                    #
                    # For typed-GEP users: MERGE the aggregate path + user's
                    # indices into a single GEP from the alloca. This avoids
                    # an intermediate aggregate pointer that the SPIR-V emitter
                    # can't type-match with the downstream GEP's source type.
                    agg_indices = byte_offset_to_gep_indices(alloca_type, byte_offset, dl, true)
                    leaf_indices = byte_offset_to_gep_indices(alloca_type, byte_offset, dl, false)
                    (agg_indices === nothing || leaf_indices === nothing) && continue

                    # Collect typed-GEP users FIRST -- modifying operands
                    # invalidates the use iterator.
                    typed_gep_users = LLVM.Instruction[]
                    for u in user.uses
                        usr = u.user
                        if usr isa LLVM.GetElementPtrInst
                            u_src = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(usr))
                            if u_src != LLVM.Int8Type()
                                push!(typed_gep_users, usr)
                            end
                        end
                    end

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        # For each typed-GEP user, create a merged GEP that
                        # goes directly from the alloca through the aggregate
                        # path and then the user's own indices.
                        for usr in typed_gep_users
                            LLVM.position!(builder, insertion_point(usr))
                            usr_ops = usr.operands
                            # Build merged index path: [0, agg_path..., user_indices...]
                            merged_vals = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), 0)]
                            for idx in agg_indices
                                push!(merged_vals, LLVM.ConstantInt(LLVM.Int32Type(), idx))
                            end
                            # Append the user GEP's indices (skip operand 0 = base pointer)
                            for oi in 2:length(usr_ops)
                                push!(merged_vals, usr_ops[oi])
                            end
                            merged_gep = LLVM.gep!(builder, alloca_type, alloca_inst,
                                                    merged_vals, "typed_gep_merged")
                            LLVM.API.LLVMSetIsInBounds(merged_gep, is_inbounds)
                            LLVM.replace_uses!(usr, merged_gep)
                            push!(to_erase, usr)
                        end

                        # Redirect all remaining uses (loads/stores) to leaf GEP
                        LLVM.position!(builder, insertion_point(user))
                        leaf_gep = build_typed_gep(builder, leaf_indices, "typed_gep_leaf")
                        LLVM.replace_uses!(user, leaf_gep)
                    end
                else
                    # Single-use case: pick the appropriate depth
                    stop_at_agg = has_typed_gep_users
                    indices = byte_offset_to_gep_indices(alloca_type, byte_offset, dl,
                                                           stop_at_agg)
                    indices === nothing && continue

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(user))
                        new_gep = build_typed_gep(builder, indices, "typed_gep")
                        LLVM.replace_uses!(user, new_gep)
                    end
                end
                push!(to_erase, user)
            end

            # ------------------------------------------------------------------
            # Pattern 2: Element-typed flat GEPs on array allocas.
            #   LLVM generates: gep float, ptr %[3xfloat]_alloca, i64 %idx
            #   SPIR-V needs:   gep [3 x float], ptr %alloca, i64 0, %idx
            # ------------------------------------------------------------------
            if alloca_type isa LLVM.ArrayType
                elem_type = alloca_type.element_type
                for use in alloca_inst.uses
                    user = use.user
                    user isa LLVM.GetElementPtrInst || continue
                    user in to_erase && continue

                    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
                    # Match: source type is the array's element type (not i8, not the array type)
                    src_ty == elem_type || continue
                    src_ty == alloca_type && continue  # already correct

                    ops = user.operands
                    length(ops) == 2 || continue  # gep elem, ptr, idx

                    is_inbounds = LLVM.API.LLVMIsInBounds(user)
                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(user))
                        idx_vals = LLVM.Value[
                            LLVM.ConstantInt(LLVM.Int64Type(), 0),
                            ops[2]  # the original index (may be variable)
                        ]
                        new_gep = LLVM.gep!(builder, alloca_type, alloca_inst,
                                            idx_vals, "typed_arr_gep")
                        LLVM.API.LLVMSetIsInBounds(new_gep, is_inbounds)
                        LLVM.replace_uses!(user, new_gep)
                    end
                    push!(to_erase, user)
                end

                # ------------------------------------------------------------------
                # Pattern 3: Direct store/load of element type to array alloca.
                #   LLVM optimizes `gep i8, ptr %alloca, 0` away, leaving:
                #       store float %val, ptr %byval_arg  (where alloca is [3 x float])
                #   Fix: insert gep [3 x float], ptr %alloca, 0, 0 before each such use.
                # ------------------------------------------------------------------
                direct_users = LLVM.Instruction[]
                for use in alloca_inst.uses
                    usr = use.user
                    usr in to_erase && continue
                    if usr isa LLVM.StoreInst || usr isa LLVM.LoadInst
                        if split_wide_access!(usr, alloca_inst, alloca_type)
                            push!(to_erase, usr)
                        else
                            push!(direct_users, usr)
                        end
                    end
                end
                if !isempty(direct_users)
                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        # Insert GEP right after alloca to dominate all uses
                        position_after!(builder, alloca_inst)
                        idx_vals = LLVM.Value[
                            LLVM.ConstantInt(LLVM.Int64Type(), 0),
                            LLVM.ConstantInt(LLVM.Int64Type(), 0),
                        ]
                        elem0_gep = LLVM.gep!(builder, alloca_type, alloca_inst,
                                               idx_vals, "arr_elem0")
                        # A GEP indexed in the ACCESSED type, for the users whose
                        # type is not the array's element type. `arr_elem0` says
                        # "element zero of `[N x E]`", which is the right pointer
                        # only when the access IS an `E`; handing it a narrower
                        # access describes a sub-element write as though it
                        # covered the whole slot. That store then carries a
                        # three-operand GEP, and every pass that lowers a
                        # mismatched access matches a two-operand one, so it
                        # reached the emitter untouched and the module failed
                        # validation with the pointer and object types
                        # disagreeing. Indexing in the access type instead gives
                        # exactly the form `convert_typepunned_geps_to_byte_geps!`
                        # takes, which is where a narrow access belongs.
                        # An element that is itself a struct or an array, accessed
                        # as its first scalar (a `ptr` read out of an array of device
                        # arrays, `{ ptr, [1 x i64] }` each), is that scalar's
                        # zero-index path, as Pattern 3b below gives a composite
                        # alloca; a GEP indexed in the access type would claim a
                        # pointer to it where the indexing yields the composite.
                        leaf_path = (elem_type isa LLVM.StructType || elem_type isa LLVM.ArrayType) ?
                                    compute_zero_index_path(elem_type) : nothing
                        typed_elem0 = IdDict{LLVM.LLVMType,LLVM.Value}()
                        function elem0_for(access_ty)
                            access_ty == elem_type && return elem0_gep
                            get!(typed_elem0, access_ty) do
                                if leaf_path !== nothing && zero_leaf_type(elem_type) == access_ty
                                    idx = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), 0), LLVM.ConstantInt(LLVM.Int32Type(), 0)]
                                    append!(idx, [LLVM.ConstantInt(LLVM.Int32Type(), k) for k in leaf_path])
                                    LLVM.gep!(builder, alloca_type, alloca_inst, idx, "arr_elem0_leaf")
                                else
                                    LLVM.gep!(builder, access_ty, alloca_inst,
                                              LLVM.Value[LLVM.ConstantInt(LLVM.Int64Type(), 0)],
                                              "arr_elem0_typed")
                                end
                            end
                        end
                        # Redirect all direct load/store uses from alloca to elem0_gep
                        for usr in direct_users
                            if usr isa LLVM.StoreInst
                                # store val, ptr %alloca -> store val, ptr %elem0_gep
                                # The pointer is operand 2 (value=op1, ptr=op2)
                                LLVM.API.LLVMSetOperand(usr, 1,
                                    elem0_for(usr.operands[1].value_type))
                            elseif usr isa LLVM.LoadInst
                                LLVM.API.LLVMSetOperand(usr, 0,
                                    elem0_for(usr.value_type))
                            end
                        end
                    end
                end
            end

            # ------------------------------------------------------------------
            # Pattern 3b: Direct load/store of scalar type to composite alloca
            #   (generalized — handles struct/array allocas, not just arrays).
            #   LLVM collapses GEPs for offset-0 accesses, leaving:
            #       load i64, ptr %alloca  (where alloca is { { [1x[1x[1xi64]]], ... } })
            #   Fix: insert gep chain navigating to the first scalar field.
            # ------------------------------------------------------------------
            if alloca_type isa LLVM.StructType || alloca_type isa LLVM.ArrayType
                mismatched_users = LLVM.Instruction[]
                for use in alloca_inst.uses
                    usr = use.user
                    usr in to_erase && continue
                    if usr isa LLVM.LoadInst
                        loaded_ty = usr.value_type
                        if loaded_ty != alloca_type
                            push!(mismatched_users, usr)
                        end
                    elseif usr isa LLVM.StoreInst
                        stored_val = usr.operands[1]
                        stored_ty = stored_val.value_type
                        # Only fix if store is TO the alloca (ptr is operand 2)
                        if stored_ty != alloca_type && usr.operands[2] === alloca_inst
                            push!(mismatched_users, usr)
                        end
                    end
                end

                if !isempty(mismatched_users)
                    # Compute zero-index path from alloca_type to scalar leaf
                    leaf_path = compute_zero_index_path(alloca_type)
                    if leaf_path !== nothing
                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            # Place GEP right after the alloca so it dominates ALL uses
                            # (users may be in different basic blocks)
                            position_after!(builder, alloca_inst)
                            idx_vals = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), 0)]
                            for idx in leaf_path
                                push!(idx_vals, LLVM.ConstantInt(LLVM.Int32Type(), idx))
                            end
                            scalar_gep = LLVM.gep!(builder, alloca_type, alloca_inst,
                                                     idx_vals, "scalar_field")
                            for usr in mismatched_users
                                if usr isa LLVM.StoreInst
                                    LLVM.API.LLVMSetOperand(usr, 1, scalar_gep)
                                elseif usr isa LLVM.LoadInst
                                    LLVM.API.LLVMSetOperand(usr, 0, scalar_gep)
                                end
                            end
                        end
                    end
                end
            end
        end

        for inst in to_erase
            LLVM.erase!(inst)
        end

        # ------------------------------------------------------------------
        # Pattern 5: Type-mismatched loads/stores on GEP results.
        #   A typed GEP may land on a composite sub-type, but the load/store
        #   uses a scalar type. Insert additional zero-index GEPs to drill down.
        #   Example:
        #     %p = gep %struct, ptr %alloca, 0, 1  -> points to { [1x[1xi64]] }
        #     load i64, ptr %p                      -> needs gep to i64 leaf
        # ------------------------------------------------------------------
        for (alloca_inst, alloca_type) in allocas
            for use in alloca_inst.uses
                gep_user = use.user
                gep_user isa LLVM.GetElementPtrInst || continue

                # Compute what type this GEP result points to
                src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep_user))
                result_ty = compute_gep_result_type(src_ty, gep_user)
                result_ty === nothing && continue
                (result_ty isa LLVM.StructType || result_ty isa LLVM.ArrayType) || continue

                # Check for mismatched load/store users
                mismatched = LLVM.Instruction[]
                for u in gep_user.uses
                    usr = u.user
                    if usr isa LLVM.LoadInst
                        loaded_ty = usr.value_type
                        loaded_ty != result_ty && push!(mismatched, usr)
                    elseif usr isa LLVM.StoreInst
                        stored_val = usr.operands[1]
                        stored_ty = stored_val.value_type
                        if stored_ty != result_ty && usr.operands[2] === gep_user
                            push!(mismatched, usr)
                        end
                    end
                end
                isempty(mismatched) && continue

                leaf_path = compute_zero_index_path(result_ty)
                leaf_path === nothing && continue

                LLVM.@dispose builder=LLVM.IRBuilder() begin
                    # Place GEP right after the base GEP to dominate all users
                    position_after!(builder, gep_user)
                    idx_vals = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), 0)]
                    for idx in leaf_path
                        push!(idx_vals, LLVM.ConstantInt(LLVM.Int32Type(), idx))
                    end
                    scalar_gep = LLVM.gep!(builder, result_ty, gep_user,
                                             idx_vals, "gep_scalar_field")
                    for usr in mismatched
                        if usr isa LLVM.StoreInst
                            LLVM.API.LLVMSetOperand(usr, 1, scalar_gep)
                        elseif usr isa LLVM.LoadInst
                            LLVM.API.LLVMSetOperand(usr, 0, scalar_gep)
                        end
                    end
                end
            end
        end

        # ------------------------------------------------------------------
        # Pattern 4: Flat GEP chains on alloca-derived typed GEPs.
        #   %a = gep [N x T], ptr %alloca, <indices...>, %array_idx
        #   %b = gep T, ptr %a, %offset, <member_indices...>
        # Merge into:
        #   gep [N x T], ptr %alloca, <indices...>, (%array_idx + %offset), <member_indices...>
        #
        # The last index of the base GEP must index into an ArrayType.
        # Runs iteratively until fixpoint (fixing one chain may expose another).
        # ------------------------------------------------------------------
        changed = true
        while changed
            changed = false
            alloca_set = Set{LLVM.Instruction}(first(p) for p in allocas)
            for bb in f.blocks
                chain_to_fix = Tuple{LLVM.GetElementPtrInst, LLVM.GetElementPtrInst}[]
                for inst in bb.instructions
                    inst isa LLVM.GetElementPtrInst || continue
                    ops = inst.operands
                    length(ops) >= 3 || continue  # need: ptr, first_idx, member_idx...
                    base = ops[1]
                    base isa LLVM.GetElementPtrInst || continue
                    # Check that the base GEP targets one of our allocas
                    base_ops = base.operands
                    base_ptr = base_ops[1]
                    base_ptr in alloca_set || continue
                    # Walk base GEP indices through the type hierarchy to find
                    # what type the LAST index indexes into. Must be an ArrayType.
                    base_src = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(base))
                    n_base_idx = length(base_ops) - 1  # number of index operands
                    n_base_idx >= 2 || continue  # need at least ptr-level + one real index
                    # Walk indices (skip first = ptr-level index)
                    cur_type = base_src
                    last_indexed_type = nothing
                    valid = true
                    for idx_i in 2:n_base_idx
                        last_indexed_type = cur_type
                        if cur_type isa LLVM.StructType
                            idx_op = base_ops[idx_i + 1]  # +1 because ops[1] is ptr
                            idx_op isa LLVM.ConstantInt || (valid = false; break)
                            member = convert(Int, idx_op)
                            cur_type = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(cur_type, member))
                        elseif cur_type isa LLVM.ArrayType
                            cur_type = cur_type.element_type
                        else
                            valid = false; break
                        end
                    end
                    valid || continue
                    # The last level indexed must be an array
                    last_indexed_type isa LLVM.ArrayType || continue
                    # The chain GEP's source type should match the array element type
                    chain_src = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                    chain_src == cur_type || continue
                    push!(chain_to_fix, (inst, base))
                end

                if !isempty(chain_to_fix)
                    changed = true
                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        for (gep, base_gep) in chain_to_fix
                            LLVM.position!(builder, insertion_point(gep))
                            gep_ops = gep.operands
                            base_ops = base_gep.operands
                            # base_gep indices: [..., %last_idx]
                            # gep indices: [%offset, member_indices...]
                            # merged: [..., %last_idx + %offset, member_indices...]
                            base_last_idx = base_ops[length(base_ops)]
                            chain_first_idx = gep_ops[2]  # the pointer arithmetic offset
                            # Type-match for add
                            idx_ty = base_last_idx.value_type
                            off_ty = chain_first_idx.value_type
                            if off_ty != idx_ty
                                chain_first_idx = LLVM.sext!(builder, chain_first_idx, idx_ty, "chain_off_ext")
                            end
                            adj_idx = LLVM.add!(builder, base_last_idx, chain_first_idx, "arr_chain_adj")
                            # Build new GEP from alloca with merged indices
                            src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(base_gep))
                            new_indices = LLVM.Value[]
                            for i in 2:(length(base_ops)-1)
                                push!(new_indices, base_ops[i])
                            end
                            push!(new_indices, adj_idx)
                            for i in 3:length(gep_ops)  # skip ptr and first_idx
                                push!(new_indices, gep_ops[i])
                            end
                            new_gep = LLVM.gep!(builder, src_ty, base_ops[1], new_indices,
                                               "alloca_chain_fix")
                            is_ib = LLVM.API.LLVMIsInBounds(gep) | LLVM.API.LLVMIsInBounds(base_gep)
                            LLVM.API.LLVMSetIsInBounds(new_gep, is_ib)
                            LLVM.replace_uses!(gep, new_gep)
                            LLVM.erase!(gep)
                        end
                    end
                end
            end
        end
    end
end

# ── Combine chained single-index GEPs ──
#
# Pattern: gep T, (gep T, p, i), j → gep T, p, add(i, j)
#
# LLVM's optimizer sometimes leaves two consecutive GEPs with the same source
# type and single index. In SPIR-V, each becomes an OpPtrAccessChain. Some
# drivers (AMD RADV) produce wrong results with chained OpPtrAccessChain on
# PhysicalStorageBuffer struct pointers. Combining them into a single GEP
# produces a single OpPtrAccessChain that works correctly.

"Whether nothing uses `v` any more."
unused(v::LLVM.Value) = iterate(v.uses) === nothing

"""
    indexed_type(gep) -> LLVM.LLVMType or nothing

The type `gep` points at: its source element type, stepped through every index after
the first (which only moves the pointer).
"""
function indexed_type(gep::LLVM.GetElementPtrInst)
    ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    for idx in gep.operands[3:end]
        if ty isa LLVM.ArrayType || ty isa LLVM.VectorType
            ty = ty.element_type
        elseif ty isa LLVM.StructType
            idx isa LLVM.ConstantInt || return nothing
            ty = ty.elements[convert(Int, idx) + 1]
        else
            return nothing
        end
    end
    return ty
end

"""
    element_step(gep, base, dl) -> (element type, index, member path) or nothing

A byte-offset step `gep i8, ptr %base, C` off a pointer `%base` to a `T`, as a step of
`fld(C, sizeof(T))` elements and the indices of the member of that element the remaining
bytes start (`member_path`; none for a multiple of the size). LLVM 19 on writes every
constant offset in bytes, so `gep float, (gep float, %p, %i), -1` reaches this pass as
`gep i8, (gep float, %p, %i), -4`, and a field of the element before `%i` as
`gep i8, (gep T, %p, %i), -sizeof(T) + offset`: AcceleratedKernels' block scan reads
`totals[ai + 1]` of 28-byte `Optional{Bounds3}`s at -24, -20, … off element `ai + 1`.
"""
function element_step(gep::LLVM.GetElementPtrInst, base::LLVM.GetElementPtrInst,
                      dl::LLVM.DataLayout)
    LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep)) == LLVM.Int8Type() || return nothing
    offset = gep.operands[2]
    offset isa LLVM.ConstantInt || return nothing
    elem = indexed_type(base)
    (elem === nothing || elem == LLVM.Int8Type()) && return nothing
    size = Int(LLVM.abi_size(dl, elem))
    size > 0 || return nothing
    bytes = convert(Int, offset)
    steps = fld(bytes, size)
    path = member_path(elem, bytes - steps * size, dl)
    path === nothing && return nothing
    last_idx = base.operands[end]
    return elem, LLVM.ConstantInt(last_idx.value_type, steps, true), path
end

"""
    member_path(ty, offset, dl) -> Vector{LLVM.ConstantInt} or nothing

The GEP indices from a `ty` to the member that starts `offset` bytes into it, outermost
first: empty for 0, nothing when `offset` falls inside a scalar or in padding.
"""
function member_path(ty::LLVM.LLVMType, offset::Int, dl::LLVM.DataLayout)
    path = LLVM.ConstantInt[]
    while offset != 0
        if ty isa LLVM.StructType
            members = ty.elements
            i = findlast(k -> Int(LLVM.API.LLVMOffsetOfElement(dl, ty, k)) <= offset, 0:length(members)-1) - 1
            offset -= Int(LLVM.API.LLVMOffsetOfElement(dl, ty, i))
            ty = members[i + 1]
            offset < Int(LLVM.abi_size(dl, ty)) || return nothing
            push!(path, LLVM.ConstantInt(LLVM.Int32Type(), i))
        elseif ty isa LLVM.ArrayType
            size = Int(LLVM.abi_size(dl, ty.element_type))
            i = offset ÷ size
            offset -= i * size
            ty = ty.element_type
            push!(path, LLVM.ConstantInt(LLVM.Int64Type(), i))
        else
            return nothing
        end
    end
    return path
end

function combine_chained_geps!(mod::LLVM.Module)
    dl = mod.datalayout
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                # Snapshot the block: a combine erases the current GEP and its
                # `base` (a dominating def — always already visited), so iterating
                # a snapshot stays valid while we fold EVERY combinable GEP in one
                # sweep. The old code `break`d after the first fold per block and
                # let `while changed` rescan the whole function, which is O(n²) on
                # a large shader (folds one GEP per full-function pass).
                for inst in collect(bb.instructions)
                    inst isa LLVM.GetElementPtrInst || continue
                    ops = inst.operands
                    length(ops) != 2 && continue  # Single-index outer GEP only

                    base = ops[1]
                    if base isa LLVM.ConstantExpr
                        fold_constant_base_gep!(inst, base, dl) && (changed = true)
                        continue
                    end
                    base isa LLVM.GetElementPtrInst || continue
                    base_ops = base.operands

                    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                    base_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(base))
                    idx_outer = ops[2]
                    # (after the combined index: the member a byte step lands on)
                    path = LLVM.ConstantInt[]
                    step = element_step(inst, base, dl)
                    step === nothing || ((src_ty, idx_outer, path) = step)

                    # Every user of the base gets a GEP of its own, and the base goes
                    # once the last is folded. Folding only a base's single user left
                    # `gep float, (gep [9 x float], %a, 0, %i), -3` standing beside its
                    # siblings at -2 and -1 (a matrix's column read with a run-time
                    # index): logical SPIR-V has no arithmetic on an element pointer,
                    # the offsets were lost and all three loads read element `%i`.

                    if length(base_ops) == 2
                        # Case 1: both are single-index GEPs with same source type
                        src_ty == base_src_ty || continue
                        idx_inner = base_ops[2]
                        idx_outer.value_type == idx_inner.value_type || continue

                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            combined_idx = LLVM.add!(builder, idx_inner, idx_outer, "gep_combined_idx")
                            new_gep = LLVM.gep!(builder, src_ty, base_ops[1], LLVM.Value[combined_idx; path],
                                                "gep_combined")
                            LLVM.replace_uses!(inst, new_gep)
                            LLVM.erase!(inst)
                            unused(base) && LLVM.erase!(base)
                        end
                        changed = true
                    else
                        # Case 2: outer is single-index, base is multi-index.
                        # Pattern: gep T, (gep Struct, ptr, 0, ..., i64 %arr_idx), i64 %offset
                        # The base GEP's last index accesses an array element of type T.
                        # Fold by adding offset to the last index.
                        last_idx = base_ops[end]
                        # Last index must be dynamic (not a constant struct member index)
                        # and same integer type as the outer index
                        idx_outer.value_type == last_idx.value_type || continue
                        # Verify the base GEP's last index accesses an array of src_ty
                        base_last_index_is_array_of(base, src_ty) || continue

                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            combined_idx = LLVM.add!(builder, last_idx, idx_outer, "gep_combined_idx")
                            # Rebuild base GEP with modified last index
                            indices = LLVM.Value[base_ops[i] for i in 2:length(base_ops)-1]
                            push!(indices, combined_idx)
                            append!(indices, path)
                            new_gep = LLVM.gep!(builder, base_src_ty, base_ops[1], indices, "gep_combined")
                            LLVM.API.LLVMSetIsInBounds(new_gep, LLVM.API.LLVMIsInBounds(base))
                            LLVM.replace_uses!(inst, new_gep)
                            LLVM.erase!(inst)
                            unused(base) && LLVM.erase!(base)
                        end
                        changed = true
                    end
                end
            end
        end
    end
end

"""
    fold_constant_base_gep!(gep, base, dl) -> Bool

`gep T, (gep [N x T], @g, c0, c1), %x`  →  `gep [N x T], @g, 0, (c0*N + c1) + %x`.

Julia's one-based indexing into a global array (`@localmem`, a constant table)
folds to the left form with `c0 = -1, c1 = N - 1`: element -1, just before the
array. Emitted as written, that is an `OpPtrAccessChain` by -1 off element 0, a
pointer outside the array it came from, and then one by `%x` back into it. RADV
computes the address in bytes and gets it right; NVIDIA and AMD's Windows driver
do not: AcceleratedKernels' block scan, whose tile and totals are neighbouring
members of one workgroup block, read `_Lane`s with the flag byte in the value.
One index into the array, in bounds at run time, reads the same everywhere.
"""
function fold_constant_base_gep!(gep::LLVM.GetElementPtrInst, base::LLVM.ConstantExpr,
                                 dl::LLVM.DataLayout)
    base.opcode == LLVM.API.LLVMGetElementPtr || return false
    ops = base.operands
    arr_ty = base.source_element_type
    if length(ops) == 3 && arr_ty isa LLVM.ArrayType
        c0, c1 = ops[2], ops[3]
        (c0 isa LLVM.ConstantInt && c1 isa LLVM.ConstantInt) || return false
        k = convert(Int, c0) * arr_ty.length + convert(Int, c1)
    elseif length(ops) == 2 && arr_ty == LLVM.IntType(8) && ops[1] isa LLVM.GlobalVariable
        # Newer LLVM represents the same address as an offset in bytes.
        arr_ty = LLVM.global_value_type(ops[1])
        arr_ty isa LLVM.ArrayType || return false
        offset = ops[2]
        offset isa LLVM.ConstantInt || return false
        stride = Int(LLVM.abi_size(dl, arr_ty.element_type))
        iszero(stride) && return false
        k, rest = divrem(convert(Int, offset), stride)
        iszero(rest) || return false
    else
        return false
    end
    arr_ty.element_type == LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep)) || return false
    x = gep.operands[2]
    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(gep))
        idx = LLVM.add!(builder, x, LLVM.ConstantInt(x.value_type, k, true), "gep_global_idx")
        new_gep = LLVM.gep!(builder, arr_ty, ops[1], [LLVM.ConstantInt(x.value_type, 0), idx],
                            "gep_global")
        LLVM.replace_uses!(gep, new_gep)
        LLVM.erase!(gep)
    end
    return true
end

"""
Check if a multi-index GEP's last index accesses an array whose element type matches `elem_ty`.
E.g., `gep { { ptr, [2 x i64] } }, ptr %p, i64 0, i32 0, i32 1, i64 %idx`
The last index `%idx` indexes into `[2 x i64]`, so this returns true if `elem_ty == i64`.
"""
function base_last_index_is_array_of(gep::LLVM.GetElementPtrInst, elem_ty::LLVM.LLVMType)
    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    ops = gep.operands
    n_indices = length(ops) - 1
    n_indices < 2 && return false

    # Walk through the type hierarchy following the indices (except first and last).
    # ops[2] is the first GEP index (pointer array offset) — doesn't change the type.
    # ops[3..end-1] are struct/array drilling indices.
    # ops[end] is the last index (the one we want to fold).
    current_ty = src_ty
    for i in 3:(length(ops) - 1)  # Skip base ptr (ops[1]), first idx (ops[2]), and last idx
        if current_ty isa LLVM.StructType
            idx = ops[i]
            idx isa LLVM.ConstantInt || return false
            member_idx = convert(Int, idx)
            elems = collect(current_ty.elements)
            member_idx < length(elems) || return false
            current_ty = elems[member_idx + 1]
        elseif current_ty isa LLVM.ArrayType
            current_ty = current_ty.element_type
        else
            return false
        end
    end

    # current_ty should now be an array type whose element matches elem_ty
    return current_ty isa LLVM.ArrayType && current_ty.element_type == elem_ty
end
