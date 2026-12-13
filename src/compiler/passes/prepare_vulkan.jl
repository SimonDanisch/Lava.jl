# LLVM pass: Prepare module for Vulkan SPIR-V emission.
#
# Ported from Abacus compilation.jl (prepare_module_for_vulkan! and sub-passes).
# This is the final LLVM-level pass before the custom SPIR-V emitter runs.
#
# Sub-passes:
# 1. Strip lifetime intrinsics + set internal linkage + fix PSB alignment
# 2. fix_shared_geps! -- fix GEPs on addrspace(3) shared memory globals
# 3. flatten_bda_array_geps! -- replace composite-typed GEPs in addrspace(1) with ptr arithmetic
# 4. lower_psb_memops! -- lower memset/memcpy on PSB pointers to explicit stores/loads
# 5. decompose_composite_psb_accesses! -- decompose struct load/store on PSB to scalar ops
# 6. warn_constant_globals! -- warn about invalid constant globals in addrspace(1)
#
# NOTE: We do NOT include _hoist_push_constant_loads! from Abacus -- that was
# an llc workaround for ConstantExpr GEP mishandling. The custom emitter handles
# push constant access directly.

# ============================================================================
# Utility functions
# ============================================================================

"""
    llvm_type_size(t) -> Int

The size in bytes of `t` laid out packed: no padding between fields or after the
last, an integer in whole bytes, a pointer 8 (a 64-bit device address). An
error for a type without a size.

This is the layout Lava's own packing uses (the kernel argument buffer, the
packed-alloca passes); the device's data layout is `LLVM.abi_size`.
"""
function llvm_type_size(t::LLVM.LLVMType)
    if t isa LLVM.IntegerType
        return div(t.width + 7, 8)
    elseif t isa LLVM.HalfType
        return 2
    elseif t isa LLVM.FloatType
        return 4
    elseif t isa LLVM.DoubleType
        return 8
    elseif t isa LLVM.PointerType
        return 8
    elseif t isa LLVM.ArrayType || t isa LLVM.VectorType
        # Vectors too: without them a `<2 x half>` read as the 8 bytes of the `i64`
        # it is packed into, and the typepunned-GEP conversion (gated on the access
        # being strictly smaller) left the access for an emitter that had no lowering.
        return t.length * llvm_type_size(t.element_type)
    elseif t isa LLVM.StructType
        return sum(llvm_type_size, t.elements; init = 0)
    end
    error("llvm_type_size: $t has no size")
end

"""Return the size in bytes of the largest scalar component in a type.

Used to compute minimum alignment for Vulkan PhysicalStorageBuffer accesses
(VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314).
"""
function scalar_size(t::LLVM.LLVMType)
    if t isa LLVM.IntegerType
        return div(t.width + 7, 8)
    elseif t == LLVM.FloatType()
        return 4
    elseif t == LLVM.DoubleType()
        return 8
    elseif t == LLVM.HalfType()
        return 2
    elseif t isa LLVM.StructType
        sz = 0
        for m in t.elements
            sz = max(sz, scalar_size(m))
        end
        return sz
    elseif t isa LLVM.ArrayType || t isa LLVM.VectorType
        return scalar_size(t.element_type)
    elseif t isa LLVM.PointerType
        return 8
    else
        return 4
    end
end

# ============================================================================
# Composite PSB load/store helpers
# ============================================================================

"""
    load_composite_from_psb(builder, base_int, type, byte_offset, dl)

Recursively load a composite type from PhysicalStorageBuffer (addrspace 1).
For leaf scalar types: inttoptr(base + offset) -> load.
For struct/array types: recursively load members and reconstruct via insertvalue.
"""
function load_composite_from_psb(builder, base_int, type::LLVM.LLVMType,
                                   byte_offset::Int, dl::LLVM.DataLayout)
    T_i64 = LLVM.Int64Type()
    T_ptr_as1 = LLVM.PointerType(LLVM.Int8Type(), 1)

    if type isa LLVM.StructType
        result = LLVM.UndefValue(type)
        n = LLVM.API.LLVMCountStructElementTypes(type)
        for i in 0:(n-1)
            member_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, type, i))
            member_type = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(type, i))
            member_val = load_composite_from_psb(builder, base_int, member_type,
                                                   byte_offset + member_offset, dl)
            result = LLVM.insert_value!(builder, result, member_val, i)
        end
        return result
    elseif type isa LLVM.ArrayType
        result = LLVM.UndefValue(type)
        elem_type = type.element_type
        elem_size = Int(LLVM.storage_size(dl, elem_type))
        for i in 0:(type.length-1)
            elem_val = load_composite_from_psb(builder, base_int, elem_type,
                                                 byte_offset + i * elem_size, dl)
            result = LLVM.insert_value!(builder, result, elem_val, i)
        end
        return result
    else
        # Leaf scalar: inttoptr(base + offset) -> load
        if byte_offset == 0
            field_addr = base_int
        else
            field_addr = LLVM.add!(builder, base_int,
                LLVM.ConstantInt(T_i64, byte_offset))
        end
        field_ptr = LLVM.inttoptr!(builder, field_addr, T_ptr_as1)
        val = LLVM.load!(builder, type, field_ptr)
        type_align = llvm_type_size(type)
        offset_align = byte_offset == 0 ? type_align : (1 << trailing_zeros(byte_offset))
        val.alignment = min(type_align, offset_align)
        return val
    end
end

"""
    store_composite_to_psb(builder, val, base_int, type, byte_offset, dl)

Recursively store a composite type to PhysicalStorageBuffer (addrspace 1).
For leaf scalar types: extractvalue -> inttoptr(base + offset) -> store.
For struct/array types: recursively extract and store members.
"""
function store_composite_to_psb(builder, val, base_int, type::LLVM.LLVMType,
                                  byte_offset::Int, dl::LLVM.DataLayout)
    T_i64 = LLVM.Int64Type()
    T_ptr_as1 = LLVM.PointerType(LLVM.Int8Type(), 1)

    if type isa LLVM.StructType
        n = LLVM.API.LLVMCountStructElementTypes(type)
        for i in 0:(n-1)
            member_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, type, i))
            member_type = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(type, i))
            member_val = LLVM.extract_value!(builder, val, i)
            store_composite_to_psb(builder, member_val, base_int, member_type,
                                     byte_offset + member_offset, dl)
        end
    elseif type isa LLVM.ArrayType
        elem_type = type.element_type
        elem_size = Int(LLVM.storage_size(dl, elem_type))
        for i in 0:(type.length-1)
            elem_val = LLVM.extract_value!(builder, val, i)
            store_composite_to_psb(builder, elem_val, base_int, elem_type,
                                     byte_offset + i * elem_size, dl)
        end
    else
        # Leaf scalar: inttoptr(base + offset) -> store
        if byte_offset == 0
            field_addr = base_int
        else
            field_addr = LLVM.add!(builder, base_int,
                LLVM.ConstantInt(T_i64, byte_offset))
        end
        field_ptr = LLVM.inttoptr!(builder, field_addr, T_ptr_as1)
        st = LLVM.store!(builder, val, field_ptr)
        # Alignment = minimum of type's natural alignment and what the byte offset guarantees.
        # For a Bool (i8) at offset 153, natural align is 1, offset guarantees 1.
        # For a Float32 at offset 8, natural align is 4, offset guarantees 8 -> use 4.
        type_align = llvm_type_size(type)  # natural alignment = size for scalar types
        offset_align = byte_offset == 0 ? type_align : (1 << trailing_zeros(byte_offset))
        st.alignment = min(type_align, offset_align)
    end
end

# ============================================================================
# Sub-pass: Lower PSB memops
# ============================================================================

"""
    lower_psb_memops!(mod::LLVM.Module)

Lower `llvm.memset` and `llvm.memcpy` intrinsics on `ptr addrspace(1)` to
explicit store/load loops. SPIR-V doesn't support these intrinsics on
PhysicalStorageBuffer pointers.

Memset is lowered to i32 stores (4-byte aligned) + i8 tail stores.
Memcpy is lowered to i32 load/store pairs + i8 tail.
Only handles constant-length operations (common for struct initialization).
"""
function lower_psb_memops!(mod::LLVM.Module)
    T_i8 = LLVM.Int8Type()
    T_i32 = LLVM.Int32Type()
    T_i64 = LLVM.Int64Type()
    T_ptr_as1 = LLVM.PointerType(T_i8, 1)

    for f in mod.functions
        for bb in f.blocks
            to_erase = LLVM.Instruction[]
            for inst in bb.instructions
                inst isa LLVM.CallInst || continue
                callee = inst.called_operand
                callee isa LLVM.Function || continue
                cname = callee.name

                if startswith(cname, "llvm.memset.p0")
                    # llvm.memset.p0.iN(ptr dst, i8 val, iN len, i1 volatile)
                    # Lower to explicit GEP + store (no ptrtoint on addrspace 0)
                    ops = inst.operands
                    dst_ptr = ops[1]
                    fill_val = ops[2]  # i8
                    len_val = ops[3]

                    len_val isa LLVM.ConstantInt || continue
                    nbytes = convert(Int, len_val)

                    LLVM.IRBuilder() do builder
                        LLVM.position!(builder, insertion_point(inst))

                        # Build fill word: replicate i8 val to i32
                        val8 = fill_val
                        val32 = LLVM.zext!(builder, val8, T_i32)
                        v1 = LLVM.shl!(builder, val32, LLVM.ConstantInt(T_i32, 8))
                        val32 = LLVM.or!(builder, val32, v1)
                        v2 = LLVM.shl!(builder, val32, LLVM.ConstantInt(T_i32, 16))
                        val32 = LLVM.or!(builder, val32, v2)

                        # Use GEP i8 + bitcast approach for addrspace 0
                        n_words = nbytes ÷ 4
                        for i in 0:(n_words-1)
                            off = i * 4
                            ptr = if off == 0
                                dst_ptr
                            else
                                LLVM.gep!(builder, T_i8, dst_ptr, [LLVM.ConstantInt(T_i64, off)])
                            end
                            st = LLVM.store!(builder, val32, ptr)
                            st.alignment = 4
                        end

                        # Handle tail bytes
                        for i in (n_words*4):(nbytes-1)
                            ptr = LLVM.gep!(builder, T_i8, dst_ptr, [LLVM.ConstantInt(T_i64, i)])
                            st = LLVM.store!(builder, val8, ptr)
                            st.alignment = 1
                        end
                    end
                    push!(to_erase, inst)

                elseif startswith(cname, "llvm.memset.p1")
                    # llvm.memset.p1.iN(ptr as(1) dst, i8 val, iN len, i1 volatile)
                    ops = inst.operands
                    dst_ptr = ops[1]
                    fill_val = ops[2]  # i8
                    len_val = ops[3]

                    # Only handle constant-length memsets
                    len_val isa LLVM.ConstantInt || continue
                    nbytes = convert(Int, len_val)

                    LLVM.IRBuilder() do builder
                        LLVM.position!(builder, insertion_point(inst))
                        base_int = LLVM.ptrtoint!(builder, dst_ptr, T_i64, "memset.base")

                        # Build fill word: replicate i8 val to i32
                        val8 = fill_val
                        val32 = LLVM.zext!(builder, val8, T_i32)
                        v1 = LLVM.shl!(builder, val32, LLVM.ConstantInt(T_i32, 8))
                        val32 = LLVM.or!(builder, val32, v1)
                        v2 = LLVM.shl!(builder, val32, LLVM.ConstantInt(T_i32, 16))
                        val32 = LLVM.or!(builder, val32, v2)

                        # Store i32s for the bulk
                        n_words = nbytes ÷ 4
                        for i in 0:(n_words-1)
                            off = i * 4
                            addr = if off == 0
                                base_int
                            else
                                LLVM.add!(builder, base_int, LLVM.ConstantInt(T_i64, off))
                            end
                            ptr = LLVM.inttoptr!(builder, addr, T_ptr_as1)
                            st = LLVM.store!(builder, val32, ptr)
                            st.alignment = 4
                        end

                        # Handle tail bytes
                        for i in (n_words*4):(nbytes-1)
                            addr = LLVM.add!(builder, base_int, LLVM.ConstantInt(T_i64, i))
                            ptr = LLVM.inttoptr!(builder, addr, T_ptr_as1)
                            st = LLVM.store!(builder, val8, ptr)
                            st.alignment = 1
                        end
                    end
                    push!(to_erase, inst)

                elseif startswith(cname, "llvm.memcpy.p1") ||
                       startswith(cname, "llvm.memcpy.p0.p1") ||
                       startswith(cname, "llvm.memcpy.p1.p0")
                    # Lower memcpy involving addrspace(1)
                    ops = inst.operands
                    dst_ptr = ops[1]
                    src_ptr = ops[2]
                    len_val = ops[3]

                    len_val isa LLVM.ConstantInt || continue
                    nbytes = convert(Int, len_val)

                    LLVM.IRBuilder() do builder
                        LLVM.position!(builder, insertion_point(inst))
                        dst_int = LLVM.ptrtoint!(builder, dst_ptr, T_i64, "memcpy.dst")
                        src_int = LLVM.ptrtoint!(builder, src_ptr, T_i64, "memcpy.src")

                        dst_as = dst_ptr.value_type.addrspace
                        src_as = src_ptr.value_type.addrspace
                        T_dst_ptr = LLVM.PointerType(T_i8, dst_as)
                        T_src_ptr = LLVM.PointerType(T_i8, src_as)

                        # Copy i32 words
                        n_words = nbytes ÷ 4
                        for i in 0:(n_words-1)
                            off = i * 4
                            s_addr = off == 0 ? src_int : LLVM.add!(builder, src_int, LLVM.ConstantInt(T_i64, off))
                            s_ptr = LLVM.inttoptr!(builder, s_addr, T_src_ptr)
                            val = LLVM.load!(builder, T_i32, s_ptr)
                            val.alignment = 4

                            d_addr = off == 0 ? dst_int : LLVM.add!(builder, dst_int, LLVM.ConstantInt(T_i64, off))
                            d_ptr = LLVM.inttoptr!(builder, d_addr, T_dst_ptr)
                            st = LLVM.store!(builder, val, d_ptr)
                            st.alignment = 4
                        end

                        # Copy tail bytes
                        for i in (n_words*4):(nbytes-1)
                            s_addr = LLVM.add!(builder, src_int, LLVM.ConstantInt(T_i64, i))
                            s_ptr = LLVM.inttoptr!(builder, s_addr, T_src_ptr)
                            val = LLVM.load!(builder, T_i8, s_ptr)
                            val.alignment = 1

                            d_addr = LLVM.add!(builder, dst_int, LLVM.ConstantInt(T_i64, i))
                            d_ptr = LLVM.inttoptr!(builder, d_addr, T_dst_ptr)
                            st = LLVM.store!(builder, val, d_ptr)
                            st.alignment = 1
                        end
                    end
                    push!(to_erase, inst)
                end
            end
            for inst in to_erase
                LLVM.erase!(inst)
            end
        end
    end

    # Clean up now-unused memset/memcpy declarations
    for f in collect(mod.functions)
        fname = f.name
        if (startswith(fname, "llvm.memset.p0") || startswith(fname, "llvm.memset.p1") ||
            startswith(fname, "llvm.memcpy.p1") ||
            startswith(fname, "llvm.memcpy.p0.p1") || startswith(fname, "llvm.memcpy.p1.p0"))
            if isempty(f.blocks) && isempty(f.uses)
                LLVM.erase!(f)
            end
        end
    end
end

# ============================================================================
# Sub-pass: Decompose composite PSB accesses
# ============================================================================

"""
    decompose_composite_psb_accesses!(mod::LLVM.Module, dl::LLVM.DataLayout)

Decompose composite (struct/array) loads/stores on `ptr addrspace(1)` into
individual scalar loads/stores with `inttoptr(base + offset)`.

The SPIR-V emitter needs scalar-level access for PhysicalStorageBuffer pointers.
Composite loads like `load %large_struct, ptr addrspace(1)` must be decomposed
into individual scalar loads, reconstructed via insertvalue. Similarly for stores.
"""
function decompose_composite_psb_accesses!(mod::LLVM.Module, dl::LLVM.DataLayout)
    T_i64 = LLVM.Int64Type()

    for f in mod.functions
        isempty(f.blocks) && continue

        to_erase = LLVM.Instruction[]

        for bb in f.blocks
            for inst in bb.instructions
                # Handle composite loads from addrspace(1)
                if inst isa LLVM.LoadInst
                    loaded_type = inst.value_type
                    (loaded_type isa LLVM.StructType || loaded_type isa LLVM.ArrayType) || continue

                    ptr = inst.operands[1]
                    ptr_ty = ptr.value_type
                    ptr_ty isa LLVM.PointerType || continue
                    ptr_ty.addrspace == 1 || continue

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        base_int = LLVM.ptrtoint!(builder, ptr, T_i64, "psb_base")
                        result = load_composite_from_psb(builder, base_int,
                                                           loaded_type, 0, dl)
                        LLVM.replace_uses!(inst, result)
                    end
                    push!(to_erase, inst)

                # Handle composite stores to addrspace(1)
                elseif inst isa LLVM.StoreInst
                    ops = inst.operands
                    val = ops[1]
                    ptr = ops[2]
                    stored_type = val.value_type
                    (stored_type isa LLVM.StructType || stored_type isa LLVM.ArrayType) || continue

                    ptr_ty = ptr.value_type
                    ptr_ty isa LLVM.PointerType || continue
                    ptr_ty.addrspace == 1 || continue

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        base_int = LLVM.ptrtoint!(builder, ptr, T_i64, "psb_st_base")
                        store_composite_to_psb(builder, val, base_int,
                                                 stored_type, 0, dl)
                    end
                    push!(to_erase, inst)
                end
            end
        end

        for inst in to_erase
            LLVM.erase!(inst)
        end
    end
end

# ============================================================================
# Sub-pass: Split vector accesses on scalar Workgroup memory
# ============================================================================

# The scalar a workgroup pointer addresses: the leaf of the global's array type, or
# of the type a typed GEP reaches. A byte GEP says nothing about the memory and a
# vector GEP is one of the accesses being split, so both look through to their base.
# `nothing` for memory declared as vectors or structs, and for a pointer that cannot
# be traced (a phi, a select).
function wg_scalar_type(ptr::LLVM.Value)
    ty = if ptr isa LLVM.GlobalVariable
        ptr.global_value_type
    elseif ptr isa LLVM.GetElementPtrInst ||
           (ptr isa LLVM.ConstantExpr && LLVM.API.LLVMGetConstOpcode(ptr) == LLVM.API.LLVMGetElementPtr)
        source_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
        if length(ptr.operands) == 2 &&
           (source_ty isa LLVM.VectorType || (source_ty isa LLVM.IntegerType && source_ty.width == 8))
            return wg_scalar_type(ptr.operands[1])
        end
        resolve_wg_ptr_type(ptr)
    else
        nothing
    end
    while ty isa LLVM.ArrayType
        ty = ty.element_type
    end
    return ty isa LLVM.IntegerType || ty isa LLVM.FloatingPointType ? ty : nothing
end

# The scalar to split a `vec` access through `ptr` into, when the memory holds scalars
# exactly as wide as its components.
function wg_split_scalar(ptr::LLVM.Value, vec::LLVM.VectorType, dl::LLVM.DataLayout)
    ptr_ty = ptr.value_type
    ptr_ty isa LLVM.PointerType && ptr_ty.addrspace == 3 || return nothing
    comp = vec.element_type
    comp isa LLVM.IntegerType || comp isa LLVM.FloatingPointType || return nothing
    s = wg_scalar_type(ptr)
    s === nothing && return nothing
    LLVM.abi_size(dl, s) == LLVM.abi_size(dl, comp) || return nothing
    return s
end

"""
    split_vector_workgroup_accesses!(mod::LLVM.Module, dl::LLVM.DataLayout)

Split a vector access to workgroup memory that holds scalars into one access per
component. A kernel that stages Float32s may read them back four at a time
(`reinterpret(NTuple{4,VecElement{Float32}}, sh)`): `gep <4 x float>` and
`load <4 x float>` on a `[N x float]` global. A logical SPIR-V pointer cannot be
retyped, so that access chain has no valid form. The GEP becomes a scalar GEP at `n`
times the index, and each component is loaded or stored on its own, which the
emitter folds into `OpAccessChain` on the array. Memory declared as vectors keeps
its vector accesses.
"""
function split_vector_workgroup_accesses!(mod::LLVM.Module, dl::LLVM.DataLayout)
    T_i32 = LLVM.Int32Type()
    T_i64 = LLVM.Int64Type()

    for f in mod.functions
        isempty(f.blocks) && continue
        to_erase = LLVM.Instruction[]

        # GEPs first, so every access below addresses a scalar GEP.
        for bb in f.blocks, inst in bb.instructions
            inst isa LLVM.GetElementPtrInst || continue
            inst.value_type.addrspace == 3 || continue
            ops = inst.operands
            length(ops) == 2 || continue
            source_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
            # LLVM may encode the vector stride as a byte array.
            vec = if source_ty isa LLVM.ArrayType && source_ty.element_type == LLVM.Int8Type()
                infer_type_from_gep_users(inst)
            else
                source_ty
            end
            vec isa LLVM.VectorType || continue
            base, idx = ops[1], ops[2]
            s = wg_split_scalar(base, vec, dl)
            s === nothing && continue
            n, remainder = divrem(LLVM.abi_size(dl, source_ty), LLVM.abi_size(dl, s))
            iszero(remainder) || continue
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(inst))
                scaled = LLVM.mul!(builder, idx, LLVM.ConstantInt(idx.value_type, Int(n)), "wg_vec_idx")
                LLVM.replace_uses!(inst, LLVM.inbounds_gep!(builder, s, base, [scaled], "wg_vec_gep"))
            end
            push!(to_erase, inst)
        end
        foreach(LLVM.erase!, to_erase)
        empty!(to_erase)

        for bb in f.blocks, inst in bb.instructions
            if inst isa LLVM.LoadInst
                vec, ptr = inst.value_type, inst.operands[1]
            elseif inst isa LLVM.StoreInst
                vec, ptr = inst.operands[1].value_type, inst.operands[2]
            else
                continue
            end
            vec isa LLVM.VectorType || continue
            s = wg_split_scalar(ptr, vec, dl)
            s === nothing && continue
            comp = vec.element_type
            sz = Int(LLVM.abi_size(dl, s))
            align = Int(inst.alignment)
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(inst))
                result = LLVM.UndefValue(vec)
                for c in 0:vec.length-1
                    p = c == 0 ? ptr :
                        LLVM.inbounds_gep!(builder, s, ptr, [LLVM.ConstantInt(T_i64, c)], "wg_vec_comp")
                    lane = LLVM.ConstantInt(T_i32, c)
                    if inst isa LLVM.LoadInst
                        x = LLVM.load!(builder, s, p)
                        x.alignment = min(gcd(align, c * sz), sz)
                        s == comp || (x = LLVM.bitcast!(builder, x, comp))
                        result = LLVM.insert_element!(builder, result, x, lane)
                    else
                        x = LLVM.extract_element!(builder, inst.operands[1], lane)
                        s == comp || (x = LLVM.bitcast!(builder, x, s))
                        st = LLVM.store!(builder, x, p)
                        st.alignment = min(gcd(align, c * sz), sz)
                    end
                end
                inst isa LLVM.LoadInst && LLVM.replace_uses!(inst, result)
            end
            push!(to_erase, inst)
        end
        foreach(LLVM.erase!, to_erase)
    end
end

# ============================================================================
# Sub-pass: Decompose composite Workgroup (shared memory) accesses
# ============================================================================

"""
    decompose_composite_workgroup_accesses!(mod::LLVM.Module, dl::LLVM.DataLayout)

Decompose composite (struct/array) loads and stores on addrspace(3) (Workgroup/shared
memory) into per-field scalar operations. SPIR-V shared memory is flattened to scalar
arrays, so composite accesses must be broken down.

Also handles type-punned loads from allocas: `load i64, ptr %alloca_of_struct`
where LLVM's memcpy optimization reads raw bytes from a struct alloca.
These are replaced by loading the first scalar field and zero-extending.
"""
function decompose_composite_workgroup_accesses!(mod::LLVM.Module, dl::LLVM.DataLayout)
    T_i8 = LLVM.Int8Type()
    T_i64 = LLVM.Int64Type()

    for f in mod.functions
        isempty(f.blocks) && continue

        to_erase = LLVM.Instruction[]

        for bb in f.blocks
            for inst in bb.instructions
                # Handle composite loads from addrspace(3)
                if inst isa LLVM.LoadInst
                    loaded_type = inst.value_type
                    (loaded_type isa LLVM.StructType || loaded_type isa LLVM.ArrayType) || continue

                    ptr = inst.operands[1]
                    ptr_ty = ptr.value_type
                    ptr_ty isa LLVM.PointerType || continue
                    ptr_ty.addrspace == 3 || continue

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        result = load_composite_from_wg(builder, ptr, loaded_type, 0, dl)
                        LLVM.replace_uses!(inst, result)
                    end
                    push!(to_erase, inst)

                # Handle composite stores to addrspace(3)
                elseif inst isa LLVM.StoreInst
                    ops = inst.operands
                    val = ops[1]
                    ptr = ops[2]
                    stored_type = val.value_type
                    (stored_type isa LLVM.StructType || stored_type isa LLVM.ArrayType) || continue

                    ptr_ty = ptr.value_type
                    ptr_ty isa LLVM.PointerType || continue
                    ptr_ty.addrspace == 3 || continue

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        store_composite_to_wg(builder, val, ptr, stored_type, 0, dl)
                    end
                    push!(to_erase, inst)
                end
            end
        end

        for inst in to_erase
            LLVM.erase!(inst)
        end
    end
end

# Use byte-offset GEPs (getelementptr i8) to avoid ConstantExpr issues with globals
function load_composite_from_wg(builder, base_ptr, type::LLVM.LLVMType,
                                  byte_offset::Int, dl::LLVM.DataLayout)
    T_i8 = LLVM.Int8Type()
    T_i64 = LLVM.Int64Type()

    if type isa LLVM.StructType
        result = LLVM.UndefValue(type)
        n = LLVM.API.LLVMCountStructElementTypes(type)
        for i in 0:(n-1)
            member_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, type, i))
            member_type = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(type, i))
            member_val = load_composite_from_wg(builder, base_ptr, member_type,
                                                  byte_offset + member_offset, dl)
            result = LLVM.insert_value!(builder, result, member_val, i)
        end
        return result
    elseif type isa LLVM.ArrayType
        result = LLVM.UndefValue(type)
        elem_type = type.element_type
        elem_size = Int(LLVM.storage_size(dl, elem_type))
        for i in 0:(type.length-1)
            elem_val = load_composite_from_wg(builder, base_ptr, elem_type,
                                                byte_offset + i * elem_size, dl)
            result = LLVM.insert_value!(builder, result, elem_val, i)
        end
        return result
    else
        # Leaf scalar: GEP i8 to byte offset, then load
        field_ptr = if byte_offset == 0
            base_ptr
        else
            LLVM.gep!(builder, T_i8, base_ptr,
                       [LLVM.ConstantInt(T_i64, byte_offset)], "wg_field_ptr")
        end
        val = LLVM.load!(builder, type, field_ptr)
        val.alignment = max(1, llvm_type_size(type))
        return val
    end
end

function store_composite_to_wg(builder, val, base_ptr, type::LLVM.LLVMType,
                                 byte_offset::Int, dl::LLVM.DataLayout)
    T_i8 = LLVM.Int8Type()
    T_i64 = LLVM.Int64Type()

    if type isa LLVM.StructType
        n = LLVM.API.LLVMCountStructElementTypes(type)
        for i in 0:(n-1)
            member_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, type, i))
            member_type = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(type, i))
            member_val = LLVM.extract_value!(builder, val, i)
            store_composite_to_wg(builder, member_val, base_ptr, member_type,
                                    byte_offset + member_offset, dl)
        end
    elseif type isa LLVM.ArrayType
        elem_type = type.element_type
        elem_size = Int(LLVM.storage_size(dl, elem_type))
        for i in 0:(type.length-1)
            elem_val = LLVM.extract_value!(builder, val, i)
            store_composite_to_wg(builder, elem_val, base_ptr, elem_type,
                                    byte_offset + i * elem_size, dl)
        end
    else
        # Leaf scalar: GEP i8 to byte offset, then store
        field_ptr = if byte_offset == 0
            base_ptr
        else
            LLVM.gep!(builder, T_i8, base_ptr,
                       [LLVM.ConstantInt(T_i64, byte_offset)], "wg_field_ptr")
        end
        st = LLVM.store!(builder, val, field_ptr)
        st.alignment = max(1, llvm_type_size(type))
    end
end

# ============================================================================
# Sub-pass: Decompose workgroup typepun copies
# ============================================================================

# Resolve the type that a pointer in addrspace(3) actually points to,
# walking through ConstantExpr GEPs, GEP instructions, and global variables.
# In LLVM GEP, the first index is pointer arithmetic (doesn't change type),
# and only subsequent indices drill into the type hierarchy.
function resolve_wg_ptr_type(ptr::LLVM.Value)
    if ptr isa LLVM.GlobalVariable
        return ptr.global_value_type
    elseif ptr isa LLVM.ConstantExpr
        opcode = LLVM.API.LLVMGetConstOpcode(ptr)
        if opcode == LLVM.API.LLVMGetElementPtr
            source_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
            n_ops = Int(LLVM.API.LLVMGetNumOperands(ptr))
            current_ty = source_ty
            # Skip operand 0 (base pointer) and operand 1 (first index = pointer arithmetic)
            for i in 2:(n_ops - 1)
                idx_val = LLVM.Value(LLVM.API.LLVMGetOperand(ptr, i))
                if current_ty isa LLVM.ArrayType
                    current_ty = current_ty.element_type
                elseif current_ty isa LLVM.StructType
                    if idx_val isa LLVM.ConstantInt
                        idx = convert(Int, idx_val)
                        members = current_ty.elements
                        current_ty = members[idx + 1]
                    else
                        return nothing
                    end
                else
                    return nothing
                end
            end
            return current_ty
        end
    elseif ptr isa LLVM.GetElementPtrInst
        source_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
        ops = ptr.operands
        current_ty = source_ty
        # Skip operand 1 (base pointer) and operand 2 (first index = pointer arithmetic)
        for i in 3:length(ops)
            idx_val = ops[i]
            if current_ty isa LLVM.ArrayType
                current_ty = current_ty.element_type
            elseif current_ty isa LLVM.StructType
                if idx_val isa LLVM.ConstantInt
                    idx = convert(Int, idx_val)
                    members = current_ty.elements
                    current_ty = members[idx + 1]
                else
                    return nothing
                end
            else
                return nothing
            end
        end
        return current_ty
    end
    return nothing
end

# Get the struct type from a type, unwrapping arrays.
function unwrap_to_struct(ty::LLVM.LLVMType)
    current = ty
    while current isa LLVM.ArrayType
        current = current.element_type
    end
    return current isa LLVM.StructType ? current : nothing
end

"""
    lift_byte_geps_on_globals!(mod::LLVM.Module, dl::LLVM.DataLayout)

Convert byte-offset ConstantExpr GEPs on workgroup and push-constant globals to typed
member GEPs.

LLVM writes a constant offset into a global as `getelementptr i8, ptr addrspace(3)
@shared, i64 <offset>`, and from LLVM 19 on every constant-offset GEP is folded to that
form, the push-constant block's second word included. The SPIR-V emitter does not handle
byte-offset ConstantExpr GEPs on these variables: it falls back to the base pointer and
loses the offset.

This pass replaces such ConstantExpr operands of loads and stores with typed GEP
instructions that access the member at that offset, so the emitter can generate
OpAccessChain.
"""
function lift_byte_geps_on_globals!(mod::LLVM.Module, dl::LLVM.DataLayout)
    T_i32 = LLVM.Int32Type()

    for f in mod.functions
        isempty(f.blocks) && continue

        for bb in f.blocks
            for inst in bb.instructions
                # Handle loads and stores
                if inst isa LLVM.LoadInst
                    ptr = inst.operands[1]
                    ptr isa LLVM.ConstantExpr || continue
                    new_ptr = lift_global_byte_gep(ptr, dl, inst, T_i32)
                    new_ptr === nothing && continue
                    inst.operands[1] = new_ptr
                elseif inst isa LLVM.StoreInst
                    ptr = inst.operands[2]
                    ptr isa LLVM.ConstantExpr || continue
                    new_ptr = lift_global_byte_gep(ptr, dl, inst, T_i32)
                    new_ptr === nothing && continue
                    inst.operands[2] = new_ptr
                end
            end
        end
    end
end

"""
    lift_global_byte_gep(cexpr, dl, insert_before, T_i32) -> LLVM.Value or nothing

If `cexpr` is a byte-offset ConstantExpr GEP (source type i8) on a workgroup
(addrspace 3) or push-constant (addrspace 2) global, create a typed GEP instruction
that accesses the member at that offset and return it.
"""
function lift_global_byte_gep(cexpr::LLVM.ConstantExpr, dl::LLVM.DataLayout,
                            insert_before::LLVM.Instruction, T_i32::LLVM.IntegerType)
    opcode = LLVM.API.LLVMGetConstOpcode(cexpr)
    opcode == LLVM.API.LLVMGetElementPtr || return nothing

    # Check source element type is i8 (byte GEP)
    source_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(cexpr))
    source_ty isa LLVM.IntegerType || return nothing
    source_ty.width == 8 || return nothing

    # Get base pointer
    n_ops = Int(LLVM.API.LLVMGetNumOperands(cexpr))
    n_ops == 2 || return nothing  # i8 GEP: base_ptr + one index
    base_ptr = LLVM.Value(LLVM.API.LLVMGetOperand(cexpr, 0))

    # Workgroup or push-constant storage: a global whose value type is the declared type.
    ptr_ty = base_ptr.value_type
    ptr_ty isa LLVM.PointerType || return nothing
    ptr_ty.addrspace in (2, 3) || return nothing

    # Get constant byte offset
    idx_val = LLVM.Value(LLVM.API.LLVMGetOperand(cexpr, 1))
    idx_val isa LLVM.ConstantInt || return nothing
    byte_offset = convert(Int, idx_val)
    byte_offset > 0 || return nothing  # offset 0 is just the base

    # Resolve the type of the base pointer (global variable)
    base_type = resolve_wg_ptr_type(base_ptr)
    base_type === nothing && return nothing

    # Walk through array/struct types to find the field at this byte offset
    indices = Int32[]
    current_type = base_type
    remaining_offset = byte_offset

    while remaining_offset > 0 || current_type isa LLVM.ArrayType || current_type isa LLVM.StructType
        if current_type isa LLVM.ArrayType
            elem_ty = current_type.element_type
            elem_size = Int(LLVM.abi_size(dl, elem_ty))
            elem_size > 0 || break
            elem_idx = div(remaining_offset, elem_size)
            push!(indices, Int32(elem_idx))
            remaining_offset -= elem_idx * elem_size
            current_type = elem_ty
        elseif current_type isa LLVM.StructType
            n_fields = Int(LLVM.API.LLVMCountStructElementTypes(current_type))
            found = false
            for fi in 0:(n_fields - 1)
                field_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, current_type, fi))
                field_ty = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(current_type, fi))
                field_size = Int(LLVM.abi_size(dl, field_ty))
                if field_offset <= remaining_offset < field_offset + field_size
                    push!(indices, Int32(fi))
                    remaining_offset -= field_offset
                    current_type = field_ty
                    found = true
                    break
                end
            end
            found || break
        else
            break
        end
        remaining_offset == 0 && break
    end

    remaining_offset == 0 || return nothing
    isempty(indices) && return nothing

    # Build typed GEP instruction
    # LLVM GEP first index is always pointer arithmetic (doesn't drill into the type),
    # so prepend a 0 index before the type-walk indices.
    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(insert_before))
        gep_indices = LLVM.Value[LLVM.ConstantInt(T_i32, 0)]  # pointer arithmetic
        append!(gep_indices, [LLVM.ConstantInt(T_i32, idx) for idx in indices])
        return LLVM.gep!(builder, base_type, base_ptr, gep_indices, "wg_field_gep")
    end
end

function workgroup_copy_pointee(ptr::LLVM.Value, dl::LLVM.DataLayout)
    if ptr isa LLVM.GetElementPtrInst && length(ptr.operands) == 2
        source = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
        base = workgroup_copy_pointee(ptr.operands[1], dl)
        if base isa LLVM.ArrayType
            stride = Int(LLVM.abi_size(dl, base.element_type))
            # LLVM may replace a typed element GEP with either byte offsets or
            # a step through byte arrays of the same size as the element.
            if source isa LLVM.ArrayType && source.element_type == LLVM.Int8Type() && source.length == stride
                return base.element_type
            elseif source == LLVM.Int8Type() && stride > 0 && divisible(ptr.operands[2], stride)
                return base.element_type
            end
        elseif base isa LLVM.StructType && source == LLVM.Int8Type()
            stride = Int(LLVM.abi_size(dl, base))
            stride > 0 && divisible(ptr.operands[2], stride) && return base
        end
    end
    return resolve_wg_ptr_type(ptr)
end

"""
    decompose_workgroup_typepun_copies!(mod::LLVM.Module, dl::LLVM.DataLayout)

LLVM may optimize struct copies in shared memory (e.g., `shared[1] = shared[2]`)
into raw integer block copies:
  %val = load i64, ptr addrspace(3) <struct_ptr>
  store i64 %val, ptr addrspace(3) <struct_ptr>

SPIR-V requires typed access — can't load i64 from a struct pointer.
This pass detects such workgroup-to-workgroup typepun copy pairs and replaces
them with per-field typed copies.
"""
function decompose_workgroup_typepun_copies!(mod::LLVM.Module, dl::LLVM.DataLayout)
    for f in mod.functions
        isempty(f.blocks) && continue

        to_erase = LLVM.Instruction[]

        for bb in f.blocks
            for inst in bb.instructions
                inst isa LLVM.LoadInst && !LLVM.volatile(inst) && !LLVM.isatomic(inst) || continue
                load_ty = inst.value_type
                load_ty isa LLVM.IntegerType || continue

                ptr = inst.operands[1]
                ptr_ty = ptr.value_type
                ptr_ty isa LLVM.PointerType || continue
                ptr_ty.addrspace == 3 || continue

                # Resolve what the pointer actually points to
                pointed_ty = workgroup_copy_pointee(ptr, dl)
                pointed_ty === nothing && continue

                # Get the struct type (unwrap arrays)
                struct_ty = unwrap_to_struct(pointed_ty)
                struct_ty === nothing && continue

                load_size = div(load_ty.width, 8)
                0 < load_size <= LLVM.abi_size(dl, struct_ty) || continue

                # Find all store uses in addrspace(3)
                wg_stores = LLVM.StoreInst[]
                all_uses_are_wg_stores = true
                for use in inst.uses
                    user = use.user
                    if user isa LLVM.StoreInst && user.operands[1] == inst && !LLVM.volatile(user) && !LLVM.isatomic(user)
                        store_ptr = user.operands[2]
                        store_ptr_ty = store_ptr.value_type
                        if store_ptr_ty isa LLVM.PointerType && store_ptr_ty.addrspace == 3
                            push!(wg_stores, user)
                        else
                            all_uses_are_wg_stores = false
                        end
                    else
                        all_uses_are_wg_stores = false
                    end
                end

                # Only handle when all uses are WG stores
                all_uses_are_wg_stores || continue
                isempty(wg_stores) && continue

                all(store -> workgroup_copy_pointee(store.operands[2], dl) == pointed_ty, wg_stores) || continue
                fields = flatten_type_with_offsets(struct_ty; dl)
                splits_field = any(fields) do (_, ty, offset)
                    offset < load_size < offset + Int(LLVM.storage_size(dl, ty))
                end
                splits_field && continue
                filter!(field -> field[3] < load_size, fields)
                isempty(fields) && continue

                LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(inst))
                    field_copies = map(fields) do (path, field_ty, offset)
                        indices = LLVM.Value[LLVM.ConstantInt(LLVM.Int32Type(), 0)]
                        append!(indices, (LLVM.ConstantInt(LLVM.Int32Type(), i) for i in path))
                        src = LLVM.gep!(builder, struct_ty, ptr, indices, "wg_copy_src")
                        value = LLVM.load!(builder, field_ty, src, "wg_copy_val")
                        value.alignment = max(1, gcd(inst.alignment, offset))
                        return indices, value, offset
                    end
                    for store in wg_stores
                        LLVM.position!(builder, insertion_point(store))
                        for (indices, value, offset) in field_copies
                            dst = LLVM.gep!(builder, struct_ty, store.operands[2], indices, "wg_copy_dst")
                            st = LLVM.store!(builder, value, dst)
                            st.alignment = max(1, gcd(store.alignment, offset))
                        end
                        push!(to_erase, store)
                    end
                end
                push!(to_erase, inst)  # erase the original load
            end
        end

        for inst in to_erase
            LLVM.erase!(inst)
        end
    end
end

# ============================================================================
# Sub-pass: Decompose type-punned alloca loads
# ============================================================================

"""
    decompose_typepun_alloca_loads!(mod::LLVM.Module, dl::LLVM.DataLayout)

LLVM's memcpy optimization may generate `load i64, ptr %alloca_of_struct` to copy
raw bytes from a padded struct alloca. SPIR-V requires strict type matching.
Replace with: load first field → zero-extend to target integer type.
"""
function decompose_typepun_alloca_loads!(mod::LLVM.Module, dl::LLVM.DataLayout)
    for f in mod.functions
        isempty(f.blocks) && continue

        to_erase = LLVM.Instruction[]

        for bb in f.blocks
            for inst in bb.instructions
                inst isa LLVM.LoadInst || continue
                load_ty = inst.value_type
                load_ty isa LLVM.IntegerType || continue

                ptr = inst.operands[1]
                # Only handle direct alloca loads (not GEP-derived pointers)
                ptr isa LLVM.AllocaInst || continue
                alloca = ptr

                alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
                alloca_ty == load_ty && continue
                !(alloca_ty isa LLVM.StructType || alloca_ty isa LLVM.ArrayType) && continue

                # Check: load size < alloca size (partial/prefix read)
                alloca_size = Int(LLVM.storage_size(dl, alloca_ty))
                load_size = div(load_ty.width, 8)
                load_size >= alloca_size && continue  # handled by fix_alloca_type_mismatched_loads!

                # Check if this typepun load feeds into a workgroup store.
                # If so, decompose the entire copy pair into per-field struct copies
                # instead of the single-byte decomposition.
                wg_store = find_wg_store_user(inst)
                if wg_store !== nothing
                    decompose_memcpy_to_wg_fields!(alloca, alloca_ty, wg_store, to_erase, dl)
                    continue
                end

                # Non-workgroup case: load all scalar fields within load_size
                # and combine with shift+or (handles multi-component types like Complex)
                fields = flatten_type_to_scalars(alloca_ty)
                isempty(fields) && continue

                # Filter to fields that fit within load_size bytes
                all_ok = true
                for (_, fty) in fields
                    fsz = llvm_type_size(fty)
                    if !(fsz in (1, 2, 4, 8))
                        all_ok = false
                        break
                    end
                end
                all_ok || continue

                LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(inst))
                    combined = nothing
                    bit_offset = 0

                    for (gep_indices, field_ty) in fields
                        field_size = llvm_type_size(field_ty)
                        field_bits = field_size * 8

                        # Stop when we've covered all bits in the load
                        bit_offset + field_bits > load_size * 8 && break

                        # GEP to field
                        idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                        for idx in gep_indices
                            push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                        end
                        field_ptr = LLVM.gep!(builder, alloca_ty, ptr, idx_values, "typepun_gep")
                        field_val = LLVM.load!(builder, field_ty, field_ptr, "typepun_load")

                        # Bitcast to integer if needed
                        int_val = if field_ty isa LLVM.IntegerType
                            field_val
                        else
                            LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                        end

                        # Zero-extend to target width
                        wide_val = if field_bits == load_ty.width
                            int_val
                        else
                            LLVM.zext!(builder, int_val, load_ty, "typepun_zext")
                        end

                        # Shift left by bit_offset
                        if bit_offset > 0
                            shift = LLVM.ConstantInt(load_ty, bit_offset)
                            wide_val = LLVM.shl!(builder, wide_val, shift, "typepun_shl")
                        end

                        # OR into combined value
                        combined = if combined === nothing
                            wide_val
                        else
                            LLVM.or!(builder, combined, wide_val, "typepun_or")
                        end

                        bit_offset += field_bits
                    end

                    if combined !== nothing
                        LLVM.replace_uses!(inst, combined)
                        push!(to_erase, inst)
                    end
                end
            end
        end

        for inst in to_erase
            LLVM.erase!(inst)
        end
    end
end

"""Find a workgroup store that is the sole user of a loaded value."""
function find_wg_store_user(load_inst::LLVM.LoadInst)
    for use in load_inst.uses
        user = use.user
        if user isa LLVM.StoreInst
            store_ptr = user.operands[2]
            ptr_ty = store_ptr.value_type
            if ptr_ty isa LLVM.PointerType && ptr_ty.addrspace == 3
                return user
            end
        end
    end
    return nothing
end

"""
Decompose a memcpy-style struct copy (load i64 from alloca, store i64 to workgroup)
into per-field typed copies. This handles the LLVM memcpy optimization that converts
struct copies into raw integer block copies.

Given:
  %raw = load i64, ptr %alloca_of_{i8, i64}
  store i64 %raw, ptr addrspace(3) %wg_struct_ptr
  %gep = gep i8, ptr %alloca, i64 8
  %raw2 = load i64, ptr %gep
  %wg_gep = gep i8, ptr addrspace(3) %wg_struct_ptr, i64 8
  store i64 %raw2, ptr addrspace(3) %wg_gep

Produces per-field copies:
  %f0_ptr = gep {i8, i64}, ptr %alloca, 0, 0, 0  (unwrap nested struct)
  %f0 = load i8, ptr %f0_ptr
  store i8 %f0, ptr addrspace(3) %wg_struct_ptr  (emitter resolves to member 0)
  %f1_ptr = gep {i8, i64}, ptr %alloca, 0, 0, 1  (unwrap nested struct)
  %f1 = load i64, ptr %f1_ptr
  ... (composite workgroup decomposition pass handles the i64 store)
"""
function decompose_memcpy_to_wg_fields!(alloca::LLVM.AllocaInst, alloca_ty::LLVM.LLVMType,
                                          wg_store::LLVM.StoreInst,
                                          to_erase::Vector{LLVM.Instruction},
                                          dl::LLVM.DataLayout)
    load_inst = wg_store.operands[1]
    wg_ptr = wg_store.operands[2]

    # Get the inner struct type (unwrap one level of nesting if needed)
    inner_ty = alloca_ty
    if inner_ty isa LLVM.StructType
        elems = inner_ty.elements
        if length(elems) == 1 && first(elems) isa LLVM.StructType
            inner_ty = first(elems)
        end
    end

    inner_ty isa LLVM.StructType || return
    member_types = inner_ty.elements

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(wg_store))

        # Build a struct value by loading each field from the alloca
        gep_prefix = alloca_ty == inner_ty ?
            LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)] :
            LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0), LLVM.ConstantInt(LLVM.IntType(32), 0)]

        struct_val = LLVM.UndefValue(inner_ty)
        for (i, mt) in enumerate(member_types)
            idx = LLVM.ConstantInt(LLVM.IntType(32), i - 1)
            field_gep = LLVM.gep!(builder, alloca_ty, alloca, vcat(gep_prefix, [idx]), "field_src_$i")
            field_val = LLVM.load!(builder, mt, field_gep, "field_val_$i")
            struct_val = LLVM.insert_value!(builder, struct_val, field_val, i - 1)
        end

        # Store the struct to workgroup memory (let decompose_composite_workgroup_accesses! handle it)
        LLVM.store!(builder, struct_val, wg_ptr)
    end

    # Also find and decompose the SECOND half of the memcpy (the i64 field copy)
    # Pattern: gep i8, ptr addrspace(3) %wg_ptr, i64 8 → store i64 %field1
    # These are handled by decompose_composite_workgroup_accesses! after we
    # replace the first store with a struct store above.
    # Find the second store that copies the remaining bytes
    load_bb = load_inst.parent
    for inst in load_bb.instructions
        inst isa LLVM.StoreInst || continue
        inst == wg_store && continue
        store_val = inst.operands[1]
        store_ptr = inst.operands[2]
        ptr_ty = store_ptr.value_type
        ptr_ty isa LLVM.PointerType || continue
        ptr_ty.addrspace == 3 || continue

        # Check if this is a store to the SAME shared memory struct (via byte GEP)
        if store_ptr isa LLVM.GetElementPtrInst
            gep_base = store_ptr.operands[1]
            if gep_base == wg_ptr
                # This is the second-half store — remove it since we already
                # included all fields in the struct store above
                push!(to_erase, inst)
                # Also remove the load feeding this store if it only has this one user
                if store_val isa LLVM.LoadInst && has_single_use(store_val)
                    push!(to_erase, store_val)
                end
                # Remove the GEP if single-use
                if has_single_use(store_ptr)
                    push!(to_erase, store_ptr)
                end
            end
        end
    end

    # Remove the original typepun load and store
    push!(to_erase, wg_store)
    if has_single_use(load_inst) || count_uses(load_inst) == 0
        push!(to_erase, load_inst)
    end
end

function has_single_use(val::LLVM.Value)
    count = 0
    for _ in val.uses
        count += 1
        count > 1 && return false
    end
    return count == 1
end

function count_uses(val::LLVM.Value)
    count = 0
    for _ in val.uses
        count += 1
    end
    return count
end

# ============================================================================
# Sub-pass: Workgroup element addresses written in bytes
# ============================================================================

"""
    type_workgroup_byte_constants!(mod::LLVM.Module)

Write each constant `gep i8, @g, c` on a workgroup array `@g` of type `[N x T]` as the
element or member address it is: `gep [N x T], @g, c0, c1, path...`, element
`k = fld(c, sizeof(T))` with `c0 * N + c1 = k` and `0 <= c1 < N`, and `path` the member the
remaining bytes start (`member_path`; left in bytes when they start none). LLVM 19 and
later (Julia 1.13) write every constant GEP in bytes, so the element just before the array
that one-based indexing starts from (`k = -1`) and constant indices reach the workgroup
passes and the emitter as byte offsets, where they handle the form LLVM 18 writes.
AcceleratedKernels' block scan over 28-byte `Optional{Bounds3}`s read `totals[N]` and its
fields at 1764, 1768, … bytes. Runs after the last InstCombine, which writes them in bytes
again.
"""
function type_workgroup_byte_constants!(mod::LLVM.Module)
    dl = mod.datalayout
    T_i8 = LLVM.Int8Type()
    T_i64 = LLVM.Int64Type()
    for gv in collect(mod.globals)
        ptr_ty = gv.value_type
        (ptr_ty isa LLVM.PointerType && ptr_ty.addrspace == 3) || continue
        arr_ty = gv.global_value_type
        arr_ty isa LLVM.ArrayType || continue
        size = Int(LLVM.abi_size(dl, arr_ty.element_type))
        size > 0 || continue
        for use in collect(gv.uses)
            ce = use.user
            ce isa LLVM.ConstantExpr || continue
            LLVM.API.LLVMGetConstOpcode(ce) == LLVM.API.LLVMGetElementPtr || continue
            LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ce)) == T_i8 || continue
            ops = ce.operands
            (length(ops) == 2 && ops[2] isa LLVM.ConstantInt) || continue
            bytes = convert(Int, ops[2])
            k = fld(bytes, size)
            path = member_path(arr_ty.element_type, bytes - k * size, dl)
            path === nothing && continue
            c0 = fld(k, arr_ty.length)
            indices = LLVM.Constant[LLVM.ConstantInt(T_i64, c0), LLVM.ConstantInt(T_i64, k - c0 * arr_ty.length)]
            append!(indices, path)
            typed = LLVM.const_gep(arr_ty, gv, indices; inbounds = Bool(LLVM.API.LLVMIsInBounds(ce)))
            LLVM.replace_uses!(ce, typed)
        end
    end
    return mod
end

# ============================================================================
# Sub-pass: Flatten nested workgroup array globals
# ============================================================================

"""
    flatten_nested_workgroup_arrays!(mod::LLVM.Module)

Replace addrspace(3) globals with nested array types (e.g. `[32 x [2 x float]]`)
by flat scalar arrays (`[64 x float]`). SPIR-V Workgroup variables without explicit
layout (VK_KHR_workgroup_memory_explicit_layout) cannot have nested array types —
NVIDIA drivers miscompute the stride, causing only part of the array to be accessible.

Creates a new flat global and rewrites GEP instructions to use flat indices.
ConstantExpr GEPs (from reduce_group!-style constant-index accesses) are handled
by replacing the global pointer and letting fix_shared_geps! clean them up.
"""
# Fix ConstantExpr GEPs on addrspace(3) globals with negative inner indices.
# Julia's 1-based indexing creates `gep [N x T], ptr @shared, 0, -1` as a base pointer
# adjustment. After flattening nested arrays, this becomes `gep [M x scalar], ptr @flat, 0, -K`.
# SPIR-V OpAccessChain treats indices as unsigned, so -K wraps to ~4 billion -- invalid.
# This pass finds such CEs, computes their byte offset, and replaces each instruction user
# with a flat GEP that folds the negative offset into the dynamic index.
function fixup_negative_wg_constexprs!(mod::LLVM.Module)
    T_i64 = LLVM.Int64Type()

    for gv in collect(mod.globals)
        ptr_ty = gv.value_type
        ptr_ty isa LLVM.PointerType || continue
        ptr_ty.addrspace == 3 || continue
        pointee_ty = gv.global_value_type
        pointee_ty isa LLVM.ArrayType || continue

        # Only fix flat scalar/vector arrays (from flatten_nested_workgroup_arrays!).
        # Struct element arrays keep their negative CEs: the emitter records one as
        # an array-element origin that the GEPs off it fold into.
        elem_ty = pointee_ty.element_type
        (elem_ty isa LLVM.StructType || elem_ty isa LLVM.ArrayType) && continue

        # Collect ConstantExpr users with negative indices
        for use in collect(gv.uses)
            user = use.user
            user isa LLVM.ConstantExpr || continue
            LLVM.API.LLVMGetConstOpcode(user) == LLVM.API.LLVMGetElementPtr || continue

            # Check if any index is negative
            ce_ops = user.operands
            has_negative = false
            for i in 2:length(ce_ops)
                if ce_ops[i] isa LLVM.ConstantInt && convert(Int64, ce_ops[i]) < 0
                    has_negative = true
                    break
                end
            end
            has_negative || continue

            # Compute the byte offset of this CE
            ce_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
            dl = mod.datalayout
            byte_offset = 0
            cur_ty = ce_src_ty
            for i in 2:length(ce_ops)
                idx = ce_ops[i]
                idx isa LLVM.ConstantInt || continue
                val = convert(Int64, idx)
                elem_size = Int64(LLVM.storage_size(dl, cur_ty))
                byte_offset += val * elem_size
                if cur_ty isa Union{LLVM.ArrayType,LLVM.VectorType}
                    cur_ty = cur_ty.element_type
                end
            end

            # Replace each instruction user
            for inst_use in collect(user.uses)
                inst = inst_use.user
                inst isa LLVM.Instruction || continue

                if inst isa LLVM.GetElementPtrInst
                    # GEP on CE: fold CE byte offset into the GEP's indexing
                    ops = inst.operands
                    gep_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                    gep_elem_size = Int64(LLVM.storage_size(dl, gep_src_ty))

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        zero = LLVM.ConstantInt(T_i64, 0)
                        # Keep offsets in scalar components when the allocation holds vectors.
                        # Dividing a half-sized GEP stride by sizeof(<4 x half>)
                        # previously made its dynamic index zero.
                        scalar_ty = elem_ty isa LLVM.VectorType ? elem_ty.element_type : elem_ty
                        scalar_size = Int64(LLVM.storage_size(dl, scalar_ty))
                        component_gep = elem_ty isa LLVM.VectorType
                        gep_leaf = gep_src_ty
                        while gep_leaf isa Union{LLVM.ArrayType,LLVM.VectorType}
                            gep_leaf = gep_leaf.element_type
                        end
                        if Int64(LLVM.storage_size(dl, gep_leaf)) % scalar_size != 0 || byte_offset % scalar_size != 0
                            scalar_ty = LLVM.Int8Type()
                            scalar_size = 1
                            component_gep = true
                        end

                        # Compute total byte offset: CE offset + GEP dynamic offset
                        # Then convert to flat scalar index
                        if length(ops) == 2 && gep_elem_size > 0
                            # Simple: gep T, ptr %ce, i64 %idx
                            # Total bytes = byte_offset + idx * gep_elem_size
                            # Flat index = total_bytes / scalar_size
                            idx = ops[2]
                            if idx.value_type != T_i64
                                idx = LLVM.sext!(builder, idx, T_i64, "wg_negce_idx64")
                            end
                            if gep_elem_size != scalar_size
                                scale = LLVM.ConstantInt(T_i64, gep_elem_size ÷ scalar_size)
                                idx = LLVM.mul!(builder, idx, scale, "wg_negce_scale")
                            end
                            ce_flat = LLVM.ConstantInt(T_i64, byte_offset ÷ scalar_size)
                            flat_idx = LLVM.add!(builder, idx, ce_flat, "wg_negce_adj")
                        elseif length(ops) >= 3
                            # gep T, ptr %ce, i64 0, i64 %idx (or more)
                            # Compute dynamic flat index from all GEP indices
                            flat_idx = LLVM.ConstantInt(T_i64, byte_offset ÷ scalar_size)
                            gep_cur = gep_src_ty
                            for i in 2:length(ops)
                                idx = ops[i]
                                if idx.value_type != T_i64
                                    idx = LLVM.sext!(builder, idx, T_i64, "wg_negce_idx64")
                                end
                                stride = Int64(LLVM.storage_size(dl, gep_cur)) ÷ scalar_size
                                if stride != 1
                                    idx = LLVM.mul!(builder, idx, LLVM.ConstantInt(T_i64, stride), "wg_negce_s")
                                end
                                flat_idx = LLVM.add!(builder, flat_idx, idx, "wg_negce_acc")
                                if gep_cur isa Union{LLVM.ArrayType,LLVM.VectorType}
                                    gep_cur = gep_cur.element_type
                                end
                            end
                        else
                            continue
                        end

                        new_gep = component_gep ?
                            LLVM.gep!(builder, scalar_ty, gv, LLVM.Value[flat_idx], "wg_negce_gep") :
                            LLVM.gep!(builder, pointee_ty, gv, LLVM.Value[zero, flat_idx], "wg_negce_gep")
                        LLVM.replace_uses!(inst, new_gep)
                    end
                    LLVM.erase!(inst)

                elseif inst isa LLVM.LoadInst
                    # Load from negative CE: compute flat index and load from there
                    scalar_ty = pointee_ty.element_type
                    scalar_size = Int64(LLVM.storage_size(dl, scalar_ty))
                    flat_idx_val = byte_offset ÷ scalar_size

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        zero = LLVM.ConstantInt(T_i64, 0)
                        off = LLVM.ConstantInt(T_i64, flat_idx_val)
                        ptr = LLVM.gep!(builder, pointee_ty, gv,
                                       LLVM.Value[zero, off], "wg_negce_ptr")
                        new_load = LLVM.load!(builder, inst.value_type, ptr, "wg_negce_load")
                        new_load.alignment = max(1, Int(inst.alignment))
                        LLVM.replace_uses!(inst, new_load)
                    end
                    LLVM.erase!(inst)

                elseif inst isa LLVM.StoreInst
                    scalar_ty = pointee_ty.element_type
                    scalar_size = Int64(LLVM.storage_size(dl, scalar_ty))
                    flat_idx_val = byte_offset ÷ scalar_size

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        zero = LLVM.ConstantInt(T_i64, 0)
                        off = LLVM.ConstantInt(T_i64, flat_idx_val)
                        ptr = LLVM.gep!(builder, pointee_ty, gv,
                                       LLVM.Value[zero, off], "wg_negce_ptr")
                        val = inst.operands[1]
                        new_store = LLVM.store!(builder, val, ptr)
                        new_store.alignment = max(1, Int(inst.alignment))
                    end
                    LLVM.erase!(inst)
                end
            end
        end
    end
end

function flatten_nested_workgroup_arrays!(mod::LLVM.Module)
    T_i64 = LLVM.Int64Type()

    for gv in collect(mod.globals)
        pointee_ty = gv.global_value_type
        ptr_ty = gv.value_type
        ptr_ty isa LLVM.PointerType || continue
        ptr_ty.addrspace == 3 || continue
        pointee_ty isa LLVM.ArrayType || continue

        # Check if this is a nested array (element is also an array)
        leaf_ty = pointee_ty.element_type
        leaf_ty isa LLVM.ArrayType || continue  # only fix nested arrays -- structs handled elsewhere

        # Skip flattening for simple 2-level nesting (e.g. [N x [2 x i32]] from Julia structs).
        # The flattening creates negative-index ConstantExprs from Julia's 1-based pointer
        # adjustment that are invalid in SPIR-V. Only flatten deeper nesting (3+ levels)
        # which doesn't occur with Julia struct types.
        inner_leaf = leaf_ty.element_type
        if !(inner_leaf isa LLVM.ArrayType)
            continue
        end

        # Compute leaf scalar type and total count
        total_count = pointee_ty.length
        cur = leaf_ty
        while cur isa LLVM.ArrayType
            total_count *= cur.length
            cur = cur.element_type
        end
        scalar_ty = cur  # e.g. float
        inner_count = total_count ÷ pointee_ty.length

        # Create new flat global: [total_count x scalar_ty]
        flat_arr_ty = LLVM.ArrayType(scalar_ty, total_count)
        old_name = gv.name
        new_gv = LLVM.GlobalVariable(mod, flat_arr_ty, old_name * "_flat", 3)
        new_gv.linkage = LLVM.API.LLVMExternalLinkage
        new_gv.unnamed_addr = LLVM.UnnamedAddr.Global

        # Rewrite all uses of the old global to use the flat global
        rewrite_all_wg_uses_to_flat!(gv, new_gv, flat_arr_ty, inner_count, T_i64)

        # Handle remaining uses: ConstantExprs with negative indices (Julia 1-based
        # adjustment) that survived rewrite_all_wg_uses_to_flat!.
        # RAUW would blindly replace @shared with @flat, creating invalid negative-index
        # ConstantExprs (SPIR-V can't handle negative OpAccessChain indices).
        # Instead, explicitly handle each remaining CE by inlining the flat offset.
        remaining_ces = LLVM.Value[]
        for use in gv.uses
            user = use.user
            user isa LLVM.ConstantExpr && push!(remaining_ces, user)
        end
        for ce in remaining_ces
            eliminate_remaining_wg_constexpr!(ce, gv, new_gv, flat_arr_ty, T_i64)
        end
        # Only RAUW if there are still remaining uses (shouldn't happen after above)
        if !isempty(collect(gv.uses))
            LLVM.replace_uses!(gv, new_gv)
        end
        LLVM.erase!(gv)
    end
end

"""Rewrite all users of a workgroup global to use flat array indexing."""
function rewrite_all_wg_uses_to_flat!(old_gv, new_gv, flat_arr_ty, inner_count, T_i64)
    # Iteratively process uses until none remain.
    # ConstantExpr users persist as LLVM constants even after their instruction-level
    # users are removed — track them to avoid infinite loops.
    processed_ces = Set{UInt}()

    for _iter in 1:100  # safety bound
        uses = Tuple{LLVM.Value, Symbol}[]
        for use in old_gv.uses
            user = use.user
            if user isa LLVM.GetElementPtrInst
                push!(uses, (user, :gep))
            elseif user isa LLVM.ConstantExpr
                ce_id = UInt(user.ref)
                ce_id in processed_ces && continue
                push!(uses, (user, :constexpr))
            elseif user isa LLVM.LoadInst
                push!(uses, (user, :load))
            elseif user isa LLVM.StoreInst
                push!(uses, (user, :store))
            end
        end
        isempty(uses) && break

        for (user, kind) in uses
            if kind == :gep
                rewrite_one_wg_gep!(user, old_gv, new_gv, flat_arr_ty, inner_count, T_i64)
            elseif kind == :constexpr
                eliminate_wg_constexpr!(user, old_gv, new_gv, flat_arr_ty, inner_count, T_i64)
                push!(processed_ces, UInt(user.ref))
            elseif kind == :load
                # Bare load from global: load from [0]
                LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(user))
                    zero = LLVM.ConstantInt(T_i64, 0)
                    ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                                   LLVM.Value[zero, zero], "wg_flat_ptr")
                    loaded_ty = user.value_type
                    new_load = LLVM.load!(builder, loaded_ty, ptr, "wg_flat_load")
                    new_load.alignment = max(1, Int(user.alignment))
                    LLVM.replace_uses!(user, new_load)
                end
                LLVM.erase!(user)
            elseif kind == :store
                # Bare store to global: store to [0]
                LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(user))
                    zero = LLVM.ConstantInt(T_i64, 0)
                    ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                                   LLVM.Value[zero, zero], "wg_flat_ptr")
                    val = user.operands[1]
                    new_store = LLVM.store!(builder, val, ptr)
                    new_store.alignment = max(1, Int(user.alignment))
                end
                LLVM.erase!(user)
            end
        end
    end
end

"""Total number of scalar elements in an LLVM type (recursing through arrays)."""
function total_scalar_count(ty::LLVM.LLVMType)
    ty isa LLVM.ArrayType || return 1
    return ty.length * total_scalar_count(ty.element_type)
end

# Convert the source type's byte stride to indices in the flattened scalar
# array. LLVM can spell a typed stride as a byte or a byte-array GEP.
function workgroup_index_step!(builder, idx, ty, scalar_ty, dl)
    index_ty = idx.value_type
    size = Int(LLVM.abi_size(dl, ty))
    scalar_size = Int(LLVM.abi_size(dl, scalar_ty))
    stride, rest = divrem(size, scalar_size)
    if iszero(rest)
        return stride == 1 ? idx : LLVM.mul!(builder, idx, LLVM.ConstantInt(index_ty, stride))
    end
    if idx isa LLVM.ConstantInt
        step, rest = divrem(convert(Int, idx) * size, scalar_size)
        iszero(rest) || error("unaligned byte offset in flattened workgroup array")
        return LLVM.ConstantInt(index_ty, step, true)
    end
    bytes = size == 1 ? idx : LLVM.mul!(builder, idx, LLVM.ConstantInt(index_ty, size))
    return LLVM.exactsdiv!(builder, bytes, LLVM.ConstantInt(index_ty, scalar_size))
end

"""Rewrite one GetElementPtrInst on a workgroup global to use flat indexing.

Uses `LLVMGetGEPSourceElementType` to determine the stride for each index level:
- First GEP index advances by the source type's stride in flattened scalars
- Each subsequent index descends one array level (stride = total scalars in element type)

If the GEP doesn't fully resolve to scalar level (e.g., only indexes the outer dimension
of `[N x [6 x float]]`), chained GEP users are recursively folded into a single flat index.
"""
function rewrite_one_wg_gep!(gep::LLVM.GetElementPtrInst, old_gv, new_gv,
                                flat_arr_ty, inner_count, T_i64)
    dl = LLVM.datalayout(LLVM.parent(new_gv))
    ops = gep.operands
    length(ops) >= 2 || return  # need at least base + 1 index

    # Get the GEP source element type
    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(gep))
        zero = LLVM.ConstantInt(T_i64, 0)
        flat_idx = zero  # accumulate flat scalar index

        cur_ty = src_ty  # type at current level
        for i in 2:length(ops)
            idx = ops[i]
            if idx.value_type != T_i64
                idx = LLVM.sext!(builder, idx, T_i64, "wg_flat_idx64")
            end

            scaled = workgroup_index_step!(builder, idx, cur_ty, flat_arr_ty.element_type, dl)
            flat_idx = LLVM.add!(builder, flat_idx, scaled, "wg_flat_acc")

            # Descend into the element type for the next index
            if cur_ty isa LLVM.ArrayType
                cur_ty = cur_ty.element_type
            end
        end

        if !(cur_ty isa LLVM.ArrayType)
            # Fully resolved to scalar — simple replacement
            new_gep = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, flat_idx], "wg_flat_gep")
            LLVM.replace_uses!(gep, new_gep)
            LLVM.erase!(gep)
            # After replacing uses, new_gep may have chained GEP users with stale
            # non-scalar source types (e.g., `gep [2 x i32], ptr %new_gep, i64 N`).
            # This happens when Julia splits an index expression into two GEPs and the
            # flattening only rewrote the first one. Rewrite such users to flat indexing.
            fixup_chained_flat_gep_users!(new_gep, new_gv, flat_arr_ty, flat_idx, T_i64)
        else
            # GEP didn't reach scalar level — fold chained users into flat index
            rewrite_partial_wg_gep_users!(gep, new_gv, flat_arr_ty, flat_idx, cur_ty, T_i64)
        end
    end
end

"""Rewrite users of a partially-resolved workgroup GEP by folding their indices into the flat index.

Called when a GEP on a flattened workgroup global doesn't descend to scalar level
(e.g., `gep [N x [6 x float]], @shared, 0, %outer` reaches `[6 x float]`, not `float`).
Chained GEP users have their indices folded into the base flat_idx to produce fully-resolved
scalar GEPs on the new flat global.
"""
function rewrite_partial_wg_gep_users!(gep, new_gv, flat_arr_ty, base_flat_idx,
                                          remaining_ty, T_i64)
    dl = LLVM.datalayout(LLVM.parent(new_gv))
    zero = LLVM.ConstantInt(T_i64, 0)

    # Collect users before mutation
    users = LLVM.Value[]
    for use in gep.uses
        push!(users, use.user)
    end

    for user in users
        if user isa LLVM.GetElementPtrInst
            # Fold this chained GEP's indices into base_flat_idx
            chained_ops = user.operands
            chained_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))

            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(user))
                flat_idx = base_flat_idx
                cur_ty = chained_src_ty

                for i in 2:length(chained_ops)
                    idx = chained_ops[i]
                    if idx.value_type != T_i64
                        idx = LLVM.sext!(builder, idx, T_i64, "wg_chain_idx64")
                    end
                    scaled = workgroup_index_step!(builder, idx, cur_ty, flat_arr_ty.element_type, dl)
                    flat_idx = LLVM.add!(builder, flat_idx, scaled, "wg_chain_acc")
                    if cur_ty isa LLVM.ArrayType
                        cur_ty = cur_ty.element_type
                    end
                end

                if !(cur_ty isa LLVM.ArrayType)
                    # Fully resolved — create scalar GEP
                    new_gep_val = LLVM.gep!(builder, flat_arr_ty, new_gv,
                                       LLVM.Value[zero, flat_idx], "wg_flat_chain_gep")
                    LLVM.replace_uses!(user, new_gep_val)
                    LLVM.erase!(user)
                else
                    # Still not fully resolved — recurse
                    rewrite_partial_wg_gep_users!(user, new_gv, flat_arr_ty,
                                                     flat_idx, cur_ty, T_i64)
                end
            end
        elseif user isa LLVM.LoadInst
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(user))
                ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, base_flat_idx], "wg_flat_ptr")
                new_load = LLVM.load!(builder, user.value_type, ptr, "wg_flat_load")
                new_load.alignment = max(1, Int(user.alignment))
                LLVM.replace_uses!(user, new_load)
            end
            LLVM.erase!(user)
        elseif user isa LLVM.StoreInst
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(user))
                ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, base_flat_idx], "wg_flat_ptr")
                val = user.operands[1]
                new_store = LLVM.store!(builder, val, ptr)
                new_store.alignment = max(1, Int(user.alignment))
            end
            LLVM.erase!(user)
        end
    end

    # Erase old GEP if no remaining uses
    if isempty(collect(gep.uses))
        LLVM.erase!(gep)
    end
end

"""Fix chained GEPs on a fully-resolved flat workgroup pointer.

After flattening `[N x [K x T]]` to `[N*K x T]` and resolving a GEP to scalar level,
the result pointer may still be used by GEPs with stale `[K x T]` source types.
E.g., `gep [2 x i32], ptr %flat_scalar, i64 64` should become `flat_idx + 64 * 2`.
Rewrites such users to proper flat index arithmetic.
"""
function fixup_chained_flat_gep_users!(base_gep, new_gv, flat_arr_ty, base_flat_idx, T_i64)
    dl = LLVM.datalayout(LLVM.parent(new_gv))
    zero = LLVM.ConstantInt(T_i64, 0)

    for use in collect(base_gep.uses)
        user = use.user
        user isa LLVM.GetElementPtrInst || continue
        chained_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
        # Only fix GEPs with non-scalar source types (the stale inner array type)
        (chained_src_ty isa LLVM.ArrayType || chained_src_ty isa LLVM.StructType) || continue

        chained_ops = user.operands
        local new_gep_val
        local final_flat_idx
        LLVM.@dispose builder=LLVM.IRBuilder() begin
            LLVM.position!(builder, insertion_point(user))
            flat_idx = base_flat_idx
            cur_ty = chained_src_ty

            for i in 2:length(chained_ops)
                idx = chained_ops[i]
                if idx.value_type != T_i64
                    idx = LLVM.sext!(builder, idx, T_i64, "wg_flat_fix_idx64")
                end
                scaled = workgroup_index_step!(builder, idx, cur_ty, flat_arr_ty.element_type, dl)
                flat_idx = LLVM.add!(builder, flat_idx, scaled, "wg_flat_fix_acc")
                if cur_ty isa LLVM.ArrayType
                    cur_ty = cur_ty.element_type
                end
            end

            new_gep_val = LLVM.gep!(builder, flat_arr_ty, new_gv,
                                   LLVM.Value[zero, flat_idx], "wg_flat_fix_gep")
            final_flat_idx = flat_idx
            LLVM.replace_uses!(user, new_gep_val)
        end
        LLVM.erase!(user)
        # Recursively fix further chained GEPs on the new result
        fixup_chained_flat_gep_users!(new_gep_val, new_gv, flat_arr_ty, final_flat_idx, T_i64)
    end
end

"""Handle a ConstantExpr GEP on the OLD workgroup global that survived rewrite_all_wg_uses_to_flat!.

Computes the flat scalar offset from the CE's constant indices (which use the old nested-array
type), then replaces all instruction users with flat GEPs on the new global that incorporate
the offset into the dynamic index. This avoids creating ConstantExprs with negative indices
(from Julia's 1-based pointer adjustment) that would be invalid in SPIR-V.
"""
function eliminate_remaining_wg_constexpr!(ce::LLVM.ConstantExpr, old_gv, new_gv,
                                              flat_arr_ty, T_i64)
    opcode = LLVM.API.LLVMGetConstOpcode(ce)
    opcode == LLVM.API.LLVMGetElementPtr || return

    # Compute flat offset from the CE's indices using the OLD type hierarchy
    ce_ops = ce.operands
    pointee_ty = old_gv.global_value_type
    flat_offset = 0
    cur_ty = pointee_ty
    for i in 2:length(ce_ops)
        idx = ce_ops[i]
        idx isa LLVM.ConstantInt || continue
        val = convert(Int, idx)
        stride = total_scalar_count(cur_ty)
        flat_offset += val * stride
        if cur_ty isa LLVM.ArrayType
            cur_ty = cur_ty.element_type
        end
    end

    # Replace each instruction user with a flat GEP that incorporates the offset
    for use in collect(ce.uses)
        user = use.user
        if user isa LLVM.LoadInst || user isa LLVM.StoreInst || user isa LLVM.GetElementPtrInst
            # Delegate to the existing eliminate_wg_constexpr! logic
        elseif user isa LLVM.ConstantExpr
            # Nested CE: recursively handle
            continue
        else
            continue
        end

        LLVM.@dispose builder=LLVM.IRBuilder() begin
            LLVM.position!(builder, insertion_point(user))
            zero = LLVM.ConstantInt(T_i64, 0)

            if user isa LLVM.LoadInst
                # load from CE: create flat GEP + load
                # For negative offsets this is always the CE being used as a base ptr by
                # a dynamic GEP chain -- but some loads may have been constant-folded.
                # Create instruction-level GEP so the emitter can handle it properly.
                off = LLVM.ConstantInt(T_i64, flat_offset)
                ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, off], "wg_flat_rem_ptr")
                new_load = LLVM.load!(builder, user.value_type, ptr, "wg_flat_rem_load")
                new_load.alignment = max(1, Int(user.alignment))
                LLVM.replace_uses!(user, new_load)
                LLVM.erase!(user)
            elseif user isa LLVM.StoreInst
                off = LLVM.ConstantInt(T_i64, flat_offset)
                ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, off], "wg_flat_rem_ptr")
                val = user.operands[1]
                new_store = LLVM.store!(builder, val, ptr)
                new_store.alignment = max(1, Int(user.alignment))
                LLVM.erase!(user)
            elseif user isa LLVM.GetElementPtrInst
                # GEP on CE: fold CE offset into the GEP's dynamic index
                ops = user.operands
                gep_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
                stride = total_scalar_count(gep_src_ty)
                dynamic_inner = zero
                # Compute the dynamic part from GEP indices
                gep_cur_ty = gep_src_ty
                for i in 2:length(ops)
                    idx = ops[i]
                    if idx.value_type != T_i64
                        idx = LLVM.sext!(builder, idx, T_i64, "wg_flat_rem_idx64")
                    end
                    s = total_scalar_count(gep_cur_ty)
                    if s != 1
                        idx = LLVM.mul!(builder, idx, LLVM.ConstantInt(T_i64, s), "wg_flat_rem_scale")
                    end
                    dynamic_inner = LLVM.add!(builder, dynamic_inner, idx, "wg_flat_rem_acc")
                    if gep_cur_ty isa LLVM.ArrayType
                        gep_cur_ty = gep_cur_ty.element_type
                    end
                end
                # Add CE flat offset to dynamic index
                adj_idx = if flat_offset != 0
                    LLVM.add!(builder, dynamic_inner, LLVM.ConstantInt(T_i64, flat_offset), "wg_flat_rem_adj")
                else
                    dynamic_inner
                end
                new_gep = LLVM.gep!(builder, flat_arr_ty, new_gv,
                                   LLVM.Value[zero, adj_idx], "wg_flat_rem_gep")
                LLVM.replace_uses!(user, new_gep)
                LLVM.erase!(user)
            end
        end
    end
end

"""Replace ConstantExpr GEP users with instruction-level GEPs on the flat global."""
function eliminate_wg_constexpr!(ce::LLVM.ConstantExpr, old_gv, new_gv,
                                    flat_arr_ty, inner_count, T_i64)
    # Compute the flat offset from the ConstantExpr's constant indices.
    # Walk the global's pointee type structure to compute strides at each level.
    # CEs on workgroup globals always use the outer array type as source.
    ce_ops = ce.operands
    pointee_ty = old_gv.global_value_type
    flat_offset = 0
    cur_ty = pointee_ty
    for i in 2:length(ce_ops)
        idx = ce_ops[i]
        idx isa LLVM.ConstantInt || continue
        val = convert(Int, idx)
        stride = total_scalar_count(cur_ty)
        flat_offset += val * stride
        if cur_ty isa LLVM.ArrayType
            cur_ty = cur_ty.element_type
        end
    end

    # Replace each instruction user of this ConstantExpr with a flat GEP
    ce_inst_users = LLVM.Value[]
    for use in ce.uses
        push!(ce_inst_users, use.user)
    end

    for inst in ce_inst_users
        if inst isa LLVM.LoadInst
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(inst))
                zero = LLVM.ConstantInt(T_i64, 0)
                off = LLVM.ConstantInt(T_i64, flat_offset)
                ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, off], "wg_flat_ce_ptr")
                loaded_ty = inst.value_type
                new_load = LLVM.load!(builder, loaded_ty, ptr, "wg_flat_ce_load")
                new_load.alignment = max(1, Int(inst.alignment))
                LLVM.replace_uses!(inst, new_load)
            end
            LLVM.erase!(inst)
        elseif inst isa LLVM.StoreInst
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(inst))
                zero = LLVM.ConstantInt(T_i64, 0)
                off = LLVM.ConstantInt(T_i64, flat_offset)
                ptr = LLVM.gep!(builder, flat_arr_ty, new_gv,
                               LLVM.Value[zero, off], "wg_flat_ce_ptr")
                val = inst.operands[1]
                new_store = LLVM.store!(builder, val, ptr)
                new_store.alignment = max(1, Int(inst.alignment))
            end
            LLVM.erase!(inst)
        elseif inst isa LLVM.GetElementPtrInst
            # GEP on ConstantExpr result: CE provides base offset, GEP adds dynamic index.
            # Common pattern: gep [M x T], %ce, i64 0, i64 %inner_idx (3 ops)
            # or:             gep [M x T], %ce, i64 %ptr_idx           (2 ops)
            ops = inst.operands
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(inst))
                zero = LLVM.ConstantInt(T_i64, 0)
                dynamic_inner = zero  # default: no dynamic offset
                if length(ops) >= 4
                    # ops = [base, 0, inner_idx, ...]
                    idx = ops[4]
                    if idx.value_type != T_i64
                        idx = LLVM.sext!(builder, idx, T_i64, "wg_flat_ce_idx64")
                    end
                    dynamic_inner = idx
                elseif length(ops) >= 3
                    # ops = [base, 0, inner_idx]
                    idx = ops[3]
                    if idx.value_type != T_i64
                        idx = LLVM.sext!(builder, idx, T_i64, "wg_flat_ce_idx64")
                    end
                    dynamic_inner = idx
                end
                adj_idx = if flat_offset != 0
                    LLVM.add!(builder, dynamic_inner, LLVM.ConstantInt(T_i64, flat_offset), "wg_flat_ce_adj")
                else
                    dynamic_inner
                end
                new_gep = LLVM.gep!(builder, flat_arr_ty, new_gv,
                                   LLVM.Value[zero, adj_idx], "wg_flat_ce_gep")
                LLVM.replace_uses!(inst, new_gep)
            end
            LLVM.erase!(inst)
        end
    end
    # Note: the ConstantExpr itself will be cleaned up when it has no more uses
end

# ============================================================================
# Sub-pass: Fix shared memory GEPs
# ============================================================================

"""
    fix_shared_geps!(mod::LLVM.Module)

Fix GEPs on addrspace(3) array globals for SPIR-V compatibility.

Three categories of fixups:

**Part 0**: Fix negative-index GEPs. Julia's 1-based `unsafe_load(ptr, i)` generates
negative array indices that SPIR-V's OpAccessChain cannot represent.
  - Pattern A: ConstantExpr GEP base with negative array index
  - Pattern B: Flat GEP chains with constant -1 offset

**Part 1**: Flatten nested array GEPs to use flat scalar array type with computed index.
SROA decomposes nested struct accesses into GEPs with nested array source types
(e.g., `[2 x [1 x [3 x float]]]`). The global is a flat `[N x scalar]`, so we
collapse all chains into a single flat GEP.

**Parts 2+3**: Fix constant-index shared memory accesses (bare global loads/stores,
ConstantExpr GEPs). Uses non-constant zero trick (`sub %val, %val`) to prevent
IRBuilder's constant folder from collapsing GEPs back to bare globals.
"""
function fix_shared_geps!(mod::LLVM.Module)
    # Collect addrspace(3) globals with array type
    shared_globals = Dict{LLVM.Value, LLVM.LLVMType}()
    for gv in mod.globals
        pointee_ty = gv.global_value_type
        ptr_ty = gv.value_type
        if ptr_ty isa LLVM.PointerType && ptr_ty.addrspace == 3 &&
           pointee_ty isa LLVM.ArrayType
            shared_globals[gv] = pointee_ty
        end
    end

    isempty(shared_globals) && return

    T_i32 = LLVM.Int32Type()
    T_i64 = LLVM.Int64Type()

    for f in mod.functions
        isempty(f.blocks) && continue

        # Lazily created non-constant i64 zero (one per function).
        # Uses `sub %val, %val` on an existing i32 instruction to produce 0
        # without being recognized as a constant by the IRBuilder's folder.
        nonconst_zero = Ref{Union{Nothing, LLVM.Value}}(nothing)

        function get_nonconst_zero!()
            nonconst_zero[] !== nothing && return nonconst_zero[]::LLVM.Value
            entry_bb = first(f.blocks)
            # Find an existing i32 instruction in the entry block to derive zero from
            donor = nothing
            for inst in entry_bb.instructions
                if inst.value_type == T_i32 && inst != entry_bb.terminator
                    donor = inst
                    break
                end
            end
            if donor === nothing
                # Fallback: no i32 instruction found, use first i32 param
                for p in f.parameters
                    if p.value_type == T_i32
                        donor = p
                        break
                    end
                end
            end
            @assert donor !== nothing "No i32 value found for non-constant zero"

            # Insert sub+sext right after the donor (or at entry start for params)
            ncz = LLVM.IRBuilder() do b
                insert_pt = if donor isa LLVM.Instruction
                    next = LLVM.API.LLVMGetNextInstruction(donor)
                    next == C_NULL ? entry_bb.terminator : LLVM.Instruction(next)
                else
                    first(entry_bb.instructions)
                end
                LLVM.position!(b, insertion_point(insert_pt))
                z32 = LLVM.sub!(b, donor, donor, "shared_zero32")
                return LLVM.sext!(b, z32, T_i64, "shared_idx_zero")
            end
            nonconst_zero[] = ncz
            return ncz
        end

        for bb in f.blocks
            # ----------------------------------------------------------------
            # Part 0: Fix negative-index GEPs on shared memory (addrspace 3).
            # ----------------------------------------------------------------

            # Pattern A: ConstantExpr GEP bases with negative array index
            constexpr_fixes = Tuple{LLVM.GetElementPtrInst, LLVM.Value, LLVM.LLVMType, Int}[]
            for inst in bb.instructions
                inst isa LLVM.GetElementPtrInst || continue
                ops = inst.operands
                length(ops) == 2 || continue
                ptr_op = ops[1]
                ptr_op isa LLVM.ConstantExpr || continue
                LLVM.API.LLVMGetConstOpcode(ptr_op) == LLVM.API.LLVMGetElementPtr || continue
                ce_ops = ptr_op.operands
                length(ce_ops) >= 3 || continue
                gv = ce_ops[1]
                haskey(shared_globals, gv) || continue
                arr_idx = ce_ops[2]
                elem_idx = ce_ops[3]
                arr_idx isa LLVM.ConstantInt || continue
                elem_idx isa LLVM.ConstantInt || continue
                a = convert(Int, arr_idx)
                b = convert(Int, elem_idx)
                arr_ty = shared_globals[gv]
                N = arr_ty.length
                offset = a * N + b
                push!(constexpr_fixes, (inst, gv, arr_ty, offset))
            end

            if !isempty(constexpr_fixes)
                ncz = get_nonconst_zero!()
                zero_const = LLVM.ConstantInt(T_i64, 0)
                LLVM.IRBuilder() do builder
                    for (gep, gv, arr_ty, offset) in constexpr_fixes
                        LLVM.position!(builder, insertion_point(gep))
                        dyn_idx = gep.operands[2]
                        adj_idx = if offset == 0
                            dyn_idx
                        else
                            LLVM.add!(builder, dyn_idx,
                                     LLVM.ConstantInt(dyn_idx.value_type, offset),
                                     "shmem_adj_idx")
                        end
                        if adj_idx.value_type != T_i64
                            adj_idx = LLVM.sext!(builder, adj_idx, T_i64, "shmem_idx64")
                        end
                        new_gep = LLVM.gep!(builder, arr_ty, gv,
                                           LLVM.Value[zero_const, adj_idx],
                                           gep.name == "" ? "shmem_gep.fix" : gep.name * ".fix")
                        LLVM.replace_uses!(gep, new_gep)
                        LLVM.erase!(gep)
                    end
                end
            end

            # Pattern B: Flat GEP chains on addrspace(3) GEP results.
            # Merge flat GEPs into the preceding structured GEP by adding the
            # offset to the last index. Runs iteratively until fixpoint.
            changed = true
            while changed
                changed = false
                chain_fixes = Tuple{LLVM.GetElementPtrInst, LLVM.GetElementPtrInst, LLVM.Value}[]
                # First pass: collect all candidates
                candidates = Set{LLVM.GetElementPtrInst}()
                for inst in bb.instructions
                    inst isa LLVM.GetElementPtrInst || continue
                    ops = inst.operands
                    length(ops) == 2 || continue
                    ptr_op = ops[1]
                    ptr_op isa LLVM.GetElementPtrInst || continue
                    ptr_ty = ptr_op.value_type
                    ptr_ty isa LLVM.PointerType || continue
                    ptr_ty.addrspace == 3 || continue
                    push!(candidates, inst)
                end
                # Second pass: only fix GEPs whose base is NOT also a candidate
                # (process leaves first to avoid erasing bases)
                for inst in candidates
                    base = inst.operands[1]::LLVM.GetElementPtrInst
                    base in candidates && continue
                    push!(chain_fixes, (inst, base, inst.operands[2]))
                end

                if !isempty(chain_fixes)
                    changed = true
                    LLVM.IRBuilder() do builder
                        for (gep, base_gep, offset_val) in chain_fixes
                            LLVM.position!(builder, insertion_point(gep))
                            base_idx = base_gep.operands[end]
                            idx_ty = base_idx.value_type
                            off_ty = offset_val.value_type
                            if off_ty != idx_ty
                                if idx_ty == T_i64
                                    offset_val = LLVM.sext!(builder, offset_val, T_i64, "shmem_off64")
                                else
                                    base_idx = LLVM.sext!(builder, base_idx, T_i64, "shmem_base64")
                                    idx_ty = T_i64
                                end
                            end
                            adj_idx = LLVM.add!(builder, base_idx, offset_val,
                                               "shmem_chain_adj")
                            src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(base_gep))
                            base_ptr = base_gep.operands[1]
                            base_ops = base_gep.operands
                            new_indices = LLVM.Value[base_ops[i] for i in 2:length(base_ops)-1]
                            push!(new_indices, adj_idx)
                            new_gep = LLVM.gep!(builder, src_ty, base_ptr, new_indices,
                                               gep.name == "" ? "shmem_chain.fix" : gep.name * ".fix")
                            LLVM.replace_uses!(gep, new_gep)
                            LLVM.erase!(gep)
                        end
                    end
                end
            end

            # ----------------------------------------------------------------
            # Part 1: Flatten all GEPs on shared memory globals to use the flat
            # scalar array type with a single computed index.
            # ----------------------------------------------------------------

            # Helper: compute total leaf scalar elements in a (nested) array type.
            function flat_count(ty::LLVM.LLVMType, leaf_ty::LLVM.LLVMType)
                ty == leaf_ty && return 1
                ty isa LLVM.ArrayType || return nothing
                inner = flat_count(ty.element_type, leaf_ty)
                inner === nothing && return nothing
                return ty.length * inner
            end

            # Helper: compute flat index from nested indices on a (nested) array type.
            function compute_flat_index!(builder, src_ty, elem_ty, indices, T_i64)
                flat_idx = nothing
                cur_ty = src_ty
                for (k, idx) in enumerate(indices)
                    stride_count = flat_count(cur_ty, elem_ty)
                    stride = stride_count === nothing ? 1 : stride_count

                    idx_val = idx
                    if idx_val.value_type != T_i64
                        idx_val = LLVM.sext!(builder, idx_val, T_i64, "shmem_idx64")
                    end

                    term = stride == 1 ? idx_val :
                        LLVM.mul!(builder, idx_val,
                                 LLVM.ConstantInt(T_i64, stride), "shmem_stride")

                    flat_idx = flat_idx === nothing ? term :
                        LLVM.add!(builder, flat_idx, term, "shmem_flat")

                    # Descend into element type for next index
                    cur_ty = cur_ty isa LLVM.ArrayType ? cur_ty.element_type : elem_ty
                end
                return flat_idx
            end

            # Run iteratively: fix direct-to-global GEPs, then fix GEPs chained
            # on already-fixed GEPs, until no more changes.
            fixed_geps = Dict{LLVM.Value, LLVM.Value}()
            part1_changed = true
            while part1_changed
                part1_changed = false

                to_fix = Tuple{LLVM.GetElementPtrInst, LLVM.Value, LLVM.LLVMType}[]
                for inst in bb.instructions
                    inst isa LLVM.GetElementPtrInst || continue
                    ops = inst.operands
                    length(ops) >= 2 || continue
                    ptr_op = ops[1]
                    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))

                    if haskey(shared_globals, ptr_op)
                        arr_ty = shared_globals[ptr_op]
                        src_ty == arr_ty && continue  # already correct
                        push!(to_fix, (inst, ptr_op, arr_ty))
                    elseif haskey(fixed_geps, ptr_op)
                        base_gep = ptr_op::LLVM.GetElementPtrInst
                        base_ptr = base_gep.operands[1]
                        haskey(shared_globals, base_ptr) || continue
                        arr_ty = shared_globals[base_ptr]
                        push!(to_fix, (inst, base_ptr, arr_ty))
                    end
                end

                isempty(to_fix) && break

                LLVM.IRBuilder() do builder
                    for (gep, global_ptr, arr_ty) in to_fix
                        ops = gep.operands
                        ptr_op = ops[1]
                        LLVM.position!(builder, insertion_point(gep))
                        src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
                        elem_ty = arr_ty.element_type

                        total = flat_count(src_ty, elem_ty)
                        total === nothing && continue

                        indices = LLVM.Value[ops[i] for i in 2:length(ops)]
                        flat_idx = compute_flat_index!(builder, src_ty, elem_ty, indices, T_i64)
                        flat_idx === nothing && continue

                        # If chained on a fixed GEP, add the base's flat index
                        if haskey(fixed_geps, ptr_op)
                            base_idx = fixed_geps[ptr_op]
                            flat_idx = LLVM.add!(builder, base_idx, flat_idx, "shmem_chain_flat")
                        end

                        zero = LLVM.ConstantInt(T_i64, 0)
                        new_gep = LLVM.gep!(builder, arr_ty, global_ptr,
                                            LLVM.Value[zero, flat_idx],
                                            gep.name * ".fix")
                        fixed_geps[new_gep] = flat_idx
                        LLVM.replace_uses!(gep, new_gep)
                        LLVM.erase!(gep)
                        part1_changed = true
                    end
                end
            end

            # ----------------------------------------------------------------
            # Parts 2+3: Fix constant-index shared memory accesses.
            # Bare global loads/stores and ConstantExpr GEP accesses.
            # ----------------------------------------------------------------
            const_fixes = Tuple{LLVM.Instruction, Int, LLVM.Value, LLVM.LLVMType, Int}[]
            for inst in bb.instructions
                if inst isa LLVM.LoadInst
                    ptr_op = inst.operands[1]
                    op_idx = 0
                elseif inst isa LLVM.StoreInst
                    ptr_op = inst.operands[2]
                    op_idx = 1
                else
                    continue
                end

                # Case A: Bare global (constant-folded GEP @arr, 0, 0 -> @arr)
                if haskey(shared_globals, ptr_op)
                    push!(const_fixes, (inst, op_idx, ptr_op, shared_globals[ptr_op], 0))
                    continue
                end

                # Case B: ConstantExpr GEP (e.g. GEP @arr, 0, 1)
                if ptr_op isa LLVM.ConstantExpr
                    LLVM.API.LLVMGetConstOpcode(ptr_op) == LLVM.API.LLVMGetElementPtr || continue
                    ce_ops = ptr_op.operands
                    gv = ce_ops[1]
                    haskey(shared_globals, gv) || continue
                    length(ce_ops) >= 3 || continue
                    idx_val = ce_ops[3]
                    idx_val isa LLVM.ConstantInt || continue
                    elem_idx = convert(Int, idx_val)
                    push!(const_fixes, (inst, op_idx, gv, shared_globals[gv], elem_idx))
                end
            end

            isempty(const_fixes) && continue

            ncz = get_nonconst_zero!()
            zero_const = LLVM.ConstantInt(T_i64, 0)

            LLVM.IRBuilder() do builder
                for (inst, op_idx, gv, arr_ty, elem_idx) in const_fixes
                    LLVM.position!(builder, insertion_point(inst))
                    idx = if elem_idx == 0
                        ncz
                    else
                        LLVM.add!(builder, ncz, LLVM.ConstantInt(T_i64, elem_idx),
                                  "shared_idx.fix")
                    end
                    # First index MUST be constant 0 (array-of-arrays offset).
                    new_gep = LLVM.gep!(builder, arr_ty, gv,
                                       LLVM.Value[zero_const, idx], "shared_gep.fix")
                    LLVM.API.LLVMSetOperand(inst, op_idx, new_gep)
                end
            end
        end
    end
end

# ============================================================================
# Sub-pass: Flatten BDA array GEPs
# ============================================================================

"""
    flatten_bda_array_geps!(mod::LLVM.Module)

Replace composite-typed GEPs in addrspace(1) with explicit pointer arithmetic
(ptrtoint -> add -> inttoptr).

Julia represents tuples as LLVM array types (e.g. `[3 x float]` for NTuple{3,Float32}).
The SPIR-V emitter would need ArrayStride decorations for PhysicalStorageBuffer arrays,
and multi-level GEPs crash the bitcast legalization. By replacing composite-typed GEPs
with explicit byte arithmetic, we avoid these composite types in SPIR-V entirely.

Only handles GEPs with all-constant indices starting with 0.
"""
function flatten_bda_array_geps!(mod::LLVM.Module)
    i64 = LLVM.Int64Type()
    dl = mod.datalayout
    for f in mod.functions
        for bb in f.blocks
            to_fix = LLVM.GetElementPtrInst[]
            for inst in bb.instructions
                inst isa LLVM.GetElementPtrInst || continue

                # Check pointer operand is addrspace(1) (BDA / PhysicalStorageBuffer)
                ptr_op = inst.operands[1]
                ptr_ty = ptr_op.value_type
                ptr_ty isa LLVM.PointerType || continue
                ptr_ty.addrspace == 1 || continue

                # Source element type must be composite (array or struct)
                src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                (src_ty isa LLVM.ArrayType || src_ty isa LLVM.StructType) || continue

                ops = inst.operands
                length(ops) >= 3 || continue  # ptr, idx0, idx1, ...

                # First index must be constant 0 (no base pointer scaling)
                idx0 = ops[2]
                idx0 isa LLVM.ConstantInt || continue
                convert(Int, idx0) == 0 || continue

                # All indices constant, for a compile-time offset
                constant_gep_offset(inst, dl) === nothing && continue

                push!(to_fix, inst)
            end

            isempty(to_fix) && continue

            LLVM.IRBuilder() do builder
                for gep in to_fix
                    ops = gep.operands
                    ptr_op = ops[1]
                    byte_off = constant_gep_offset(gep, dl)

                    LLVM.position!(builder, insertion_point(gep))
                    # ptrtoint -> add byte offset -> inttoptr
                    base_int = LLVM.ptrtoint!(builder, ptr_op, i64, "bda.base")
                    if byte_off == 0
                        new_addr = base_int
                    else
                        off_const = LLVM.ConstantInt(i64, byte_off)
                        new_addr = LLVM.add!(builder, base_int, off_const, "bda.addr")
                    end
                    new_ptr = LLVM.inttoptr!(builder, new_addr, ptr_op.value_type, gep.name)

                    LLVM.replace_uses!(gep, new_ptr)
                    LLVM.erase!(gep)
                end
            end
        end
    end
end

# ============================================================================
# Sub-pass: Warn about constant globals
# ============================================================================

"""
    warn_constant_globals!(mod::LLVM.Module)

Check for constant global variables in addrspace(1) that would be invalid in
Vulkan SPIR-V. These indicate a missing device function override -- the Julia
stdlib function is using lookup tables that produce global constant arrays.

PhysicalStorageBuffer storage class cannot have OpVariable declarations.
The fix is to override the functions that create these globals (e.g. ^(Float64,Float64))
with intrinsic-based or polynomial implementations.
"""
function warn_constant_globals!(mod::LLVM.Module)
    for gv in mod.globals
        as = LLVM.API.LLVMGetPointerAddressSpace(LLVM.API.LLVMTypeOf(gv))
        as == 1 || continue
        LLVM.API.LLVMGetInitializer(gv) == C_NULL && continue
        name = gv.name
        @warn "Lava: constant global '$name' in addrspace(1) -- needs device function override" maxlog=1
    end
end

"""
Fix loads where the loaded type differs from the alloca's element type.

LLVM's SROA packs small structs into integers:
    %alloca = alloca { [2 x float] }     ; 8-byte struct (ComplexF32)
    %val = load i64, ptr %alloca          ; load as i64 (type-pun)

SPIR-V requires strict type matching — can't load i64 from a struct pointer.
This pass decomposes such loads into properly-typed field loads + bitcast + combine.

The decomposition for `load iN, ptr %alloca_of_struct`:
  1. Flatten the struct to its scalar fields
  2. Load each scalar with a typed GEP
  3. Bitcast each scalar to iM (M = scalar bit width)
  4. Zero-extend + shift + OR to build the combined iN value
"""
function fix_alloca_type_mismatched_loads!(mod::LLVM.Module)
    dl = mod.datalayout
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.LoadInst || continue
                    load_ty = inst.value_type
                    load_ty isa LLVM.IntegerType || continue

                    ptr = inst.operands[1]
                    alloca = trace_to_alloca(ptr)
                    alloca === nothing && continue

                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
                    # Only fix when types differ and sizes match
                    alloca_ty == load_ty && continue
                    # Use DataLayout for proper struct size (includes padding)
                    alloca_size = Int(LLVM.storage_size(dl, alloca_ty))
                    load_size = div(load_ty.width, 8)
                    alloca_size == load_size || continue

                    # Skip loads we already created (prevents infinite loop when decomposition
                    # produces a load of the same size, e.g. alloca { [1 x i64] } → load i64)
                    nm = inst.name
                    if startswith(nm, "typepun_")
                        continue
                    end

                    # Flatten the alloca type into scalar fields with GEP index paths
                    fields = flatten_type_to_scalars(alloca_ty)
                    isempty(fields) && continue

                    # Verify all fields are scalar types we can bitcast to integer
                    all_ok = true
                    for (_, fty) in fields
                        fsz = llvm_type_size(fty)
                        if !(fsz in (1, 2, 4, 8))
                            all_ok = false
                            break
                        end
                    end
                    all_ok || continue

                    # Build the replacement
                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        combined = nothing
                        bit_offset = 0

                        for (gep_indices, field_ty) in fields
                            field_bits = llvm_type_size(field_ty) * 8

                            # GEP to field
                            idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                            for idx in gep_indices
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                            end
                            field_ptr = LLVM.gep!(builder, alloca_ty, ptr, idx_values, "typepun_gep")

                            # Load field
                            field_val = LLVM.load!(builder, field_ty, field_ptr, "typepun_load")

                            # Bitcast to integer if needed (float → iN)
                            field_int_ty = LLVM.IntType(field_bits)
                            int_val = if field_ty isa LLVM.IntegerType
                                field_val
                            else
                                LLVM.bitcast!(builder, field_val, field_int_ty, "typepun_cast")
                            end

                            # Zero-extend to target width
                            wide_val = if field_bits == load_ty.width
                                int_val
                            else
                                LLVM.zext!(builder, int_val, load_ty, "typepun_zext")
                            end

                            # Shift left by bit_offset
                            if bit_offset > 0
                                shift = LLVM.ConstantInt(load_ty, bit_offset)
                                wide_val = LLVM.shl!(builder, wide_val, shift, "typepun_shl")
                            end

                            # OR into combined value
                            combined = if combined === nothing
                                wide_val
                            else
                                LLVM.or!(builder, combined, wide_val, "typepun_or")
                            end

                            bit_offset += field_bits
                        end

                        if combined !== nothing
                            LLVM.replace_uses!(inst, combined)
                            LLVM.erase!(inst)
                            changed = true
                            break
                        end
                    end
                    changed && break
                end
                changed && break
            end
        end
    end
end

"""
Fix stores where the stored type differs from the alloca's type.

LLVM SROA/memcpy lowering creates patterns like:
    %alloca = alloca [16 x i64]
    store i32 0, ptr %alloca             ; type mismatch!
    store i32 0, ptr (gep i8, %alloca, 4) ; byte-offset store

Also handles struct unpacking:
    %alloca = alloca { [1 x [3 x float]] }
    store float %val, ptr %alloca        ; first field store

This pass rewrites type-mismatched stores to use typed GEPs that SPIR-V can handle.
For partial element writes (i32 into i64), we use read-modify-write.
"""

"""
    fold_typepun_scalar_alloca_constants!(mod, dl)

Fold type-punned scalar allocas where ALL stores are constants and there's a load
of the alloca's type. SROA decomposes e.g. `zero(Float64)` into partial stores:

    %a = alloca double
    store float 0.0, ptr %a              ; bytes [0..3]
    %p4 = gep i8, ptr %a, i64 4
    store i32 0, ptr %p4                  ; bytes [4..7]
    %v = load double, ptr %a             ; full 8-byte load

Replace the load with a constant computed from the stored bytes, then remove
the dead stores and alloca.
"""
function fold_typepun_scalar_alloca_constants!(mod::LLVM.Module, dl)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        entry = first(fn.blocks)
        allocas_to_process = LLVM.AllocaInst[]
        for inst in entry.instructions
            inst isa LLVM.AllocaInst || continue
            alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(inst))
            (alloca_ty isa LLVM.StructType || alloca_ty isa LLVM.ArrayType) && continue
            push!(allocas_to_process, inst)
        end
        for inst in allocas_to_process
            alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(inst))
            (alloca_ty isa LLVM.StructType || alloca_ty isa LLVM.ArrayType) && continue
            alloca_size = Int(LLVM.storage_size(dl, alloca_ty))
            alloca_size == 0 && continue

            bytes = fill(UInt8(0xff), alloca_size)
            all_const = true
            stores = LLVM.Instruction[]
            loads = LLVM.Instruction[]
            geps = LLVM.Instruction[]
            other_uses = false

            for use in inst.uses
                user_inst = use.user
                if user_inst isa LLVM.StoreInst
                    ops = user_inst.operands
                    ops[2] == inst || (other_uses = true; break)
                    val = ops[1]
                    val isa LLVM.ConstantFP || val isa LLVM.ConstantInt || (all_const = false; break)
                    vsize = Int(LLVM.storage_size(dl, val.value_type))
                    raw = constant_to_bytes(val, vsize)
                    raw === nothing && (all_const = false; break)
                    for (j, b) in enumerate(raw)
                        j <= alloca_size || break
                        bytes[j] = b
                    end
                    push!(stores, user_inst)
                elseif user_inst isa LLVM.LoadInst
                    push!(loads, user_inst)
                elseif user_inst isa LLVM.GetElementPtrInst
                    push!(geps, user_inst)
                    for gep_use in user_inst.uses
                        gep_user = gep_use.user
                        if gep_user isa LLVM.StoreInst
                            gep_ops = gep_user.operands
                            gep_ops[2] == user_inst || (other_uses = true; break)
                            val = gep_ops[1]
                            val isa LLVM.ConstantFP || val isa LLVM.ConstantInt || (all_const = false; break)
                            gep_operands = user_inst.operands
                            length(gep_operands) == 2 || (all_const = false; break)
                            gep_operands[2] isa LLVM.ConstantInt || (all_const = false; break)
                            offset = convert(Int, gep_operands[2])
                            vsize = Int(LLVM.storage_size(dl, val.value_type))
                            raw = constant_to_bytes(val, vsize)
                            raw === nothing && (all_const = false; break)
                            for (j, b) in enumerate(raw)
                                idx = offset + j
                                1 <= idx <= alloca_size || (all_const = false; break)
                                bytes[idx] = b
                            end
                            push!(stores, gep_user)
                        else
                            other_uses = true; break
                        end
                    end
                else
                    other_uses = true
                end
                (!all_const || other_uses) && break
            end

            !all_const && continue
            other_uses && continue
            isempty(loads) && continue
            any(==(0xff), bytes) && continue

            for load_inst in loads
                load_ty = load_inst.value_type
                const_val = bytes_to_constant(bytes, load_ty)
                const_val === nothing && continue
                LLVM.replace_uses!(load_inst, const_val)
                LLVM.erase!(load_inst)
            end
            for s in stores; LLVM.erase!(s); end
            for g in geps; isempty(g.uses) && LLVM.erase!(g); end
            isempty(inst.uses) && LLVM.erase!(inst)
        end
    end
end

function constant_to_bytes(val::LLVM.ConstantInt, size::Int)
    v = convert(UInt64, val)
    return [UInt8((v >> (8*(i-1))) & 0xff) for i in 1:size]
end
function constant_to_bytes(val::LLVM.ConstantFP, size::Int)
    ty = val.value_type
    if ty == LLVM.FloatType() && size == 4
        return collect(reinterpret(UInt8, [convert(Float32, val)]))
    elseif ty == LLVM.DoubleType() && size == 8
        return collect(reinterpret(UInt8, [convert(Float64, val)]))
    end
    return nothing
end
constant_to_bytes(::LLVM.Value, ::Int) = nothing

function bytes_to_constant(bytes::Vector{UInt8}, ty::LLVM.FloatingPointType)
    if ty == LLVM.FloatType() && length(bytes) >= 4
        return LLVM.ConstantFP(ty, Float64(reinterpret(Float32, bytes[1:4])[1]))
    elseif ty == LLVM.DoubleType() && length(bytes) >= 8
        return LLVM.ConstantFP(ty, reinterpret(Float64, bytes[1:8])[1])
    end
    return nothing
end
function bytes_to_constant(bytes::Vector{UInt8}, ty::LLVM.IntegerType)
    nbytes = (ty.width + 7) ÷ 8
    length(bytes) >= nbytes || return nothing
    v = UInt64(0)
    for i in 1:nbytes; v |= UInt64(bytes[i]) << (8*(i-1)); end
    return LLVM.ConstantInt(ty, v)
end
bytes_to_constant(::Vector{UInt8}, ::LLVM.LLVMType) = nothing

function fix_alloca_type_mismatched_stores!(mod::LLVM.Module, dl)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            to_erase = LLVM.Instruction[]
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.StoreInst || continue

                    ops = inst.operands
                    value = ops[1]
                    ptr = ops[2]
                    store_ty = value.value_type

                    # Handle stores to allocas or byte-offset GEPs into allocas
                    alloca = nothing
                    byte_offset_from_alloca = 0
                    if ptr isa LLVM.AllocaInst
                        alloca = ptr
                    elseif ptr isa LLVM.GetElementPtrInst
                        # Check if this is a byte-offset GEP into an alloca
                        gep_ops = ptr.operands
                        base = gep_ops[1]
                        if base isa LLVM.AllocaInst
                            src_ety = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
                            if src_ety isa LLVM.IntegerType && src_ety.width == 8
                                # Byte-offset GEP: gep i8, alloca, offset
                                if length(gep_ops) == 2 && gep_ops[2] isa LLVM.ConstantInt
                                    byte_offset_from_alloca = convert(Int, gep_ops[2])
                                    alloca = base
                                end
                            end
                        end
                    end
                    alloca === nothing && continue

                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))

                    # For direct stores to alloca (offset=0), skip if types match
                    if byte_offset_from_alloca == 0
                        store_ty == alloca_ty && continue
                    end

                    # Only fix composite alloca types (struct/array)
                    !(alloca_ty isa LLVM.StructType || alloca_ty isa LLVM.ArrayType) && continue

                    store_size = llvm_type_size(store_ty)
                    alloca_size = Int(LLVM.storage_size(dl, alloca_ty))
                    byte_offset_from_alloca == 0 && store_size >= alloca_size && continue  # full-size store

                    # Find the element at the given byte offset
                    elem_ty, elem_gep_indices, inner_byte_offset = find_element_at_offset(alloca_ty, byte_offset_from_alloca)
                    elem_ty === nothing && continue

                    elem_size = llvm_type_size(elem_ty)

                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))

                        if inner_byte_offset == 0 && store_size == elem_size
                            # Perfect match: store value directly into the element
                            idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                            for idx in elem_gep_indices
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                            end
                            # An element that only wraps the stored type at offset 0 ([1 x T], {T}: a
                            # closure captured by a KernelAbstractions kernel, s161 WaterLily): index into
                            # it. A bitcast between aggregates is invalid LLVM and became an invalid
                            # SPIR-V `OpBitcast %[1 x T] %T`.
                            while store_ty != elem_ty && !(store_ty isa LLVM.PointerType)
                                inner = elem_ty isa LLVM.ArrayType && elem_ty.length == 1 ? elem_ty.element_type :
                                        elem_ty isa LLVM.StructType && length(elem_ty.elements) == 1 ? first(elem_ty.elements) :
                                        nothing
                                (inner === nothing || llvm_type_size(inner) != store_size) && break
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), 0))
                                elem_ty = inner
                            end
                            field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "store_fix_gep")

                            if store_ty == elem_ty
                                LLVM.store!(builder, value, field_ptr)
                            else
                                cast_val = LLVM.bitcast!(builder, value, elem_ty, "store_fix_cast")
                                LLVM.store!(builder, cast_val, field_ptr)
                            end
                            push!(to_erase, inst)
                            changed = true

                        elseif elem_ty isa LLVM.IntegerType && store_ty isa LLVM.IntegerType && store_size < elem_size
                            # Partial write into element: RMW with bit shifting
                            idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                            for idx in elem_gep_indices
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                            end
                            field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "store_rmw_gep")

                            old_val = LLVM.load!(builder, elem_ty, field_ptr, "store_rmw_load")
                            elem_bits = elem_ty.width
                            store_bits = store_ty.width
                            shift_bits = inner_byte_offset * 8

                            # Zero-extend stored value to element width, then shift into position
                            ext_val = LLVM.zext!(builder, value, elem_ty, "store_rmw_zext")
                            if shift_bits > 0
                                shift = LLVM.ConstantInt(elem_ty, shift_bits)
                                ext_val = LLVM.shl!(builder, ext_val, shift, "store_rmw_shl")
                            end

                            # Mask out the target bits of old value
                            clear_mask = ~(((UInt64(1) << store_bits) - 1) << shift_bits)
                            mask = LLVM.ConstantInt(elem_ty, clear_mask)
                            masked = LLVM.and!(builder, old_val, mask, "store_rmw_mask")

                            # OR in the new value
                            merged = LLVM.or!(builder, masked, ext_val, "store_rmw_merge")
                            LLVM.store!(builder, merged, field_ptr)
                            push!(to_erase, inst)
                            changed = true
                        end
                    end
                end
            end
            for inst in to_erase
                LLVM.erase!(inst)
            end
        end
    end
end

"""
    lower_chained_mismatched_geps!(mod::LLVM.Module)

Lower stores/loads through chained GEPs where the GEP source element type doesn't match
the alloca's element type.

Pattern:
    %alloca = alloca [N x i64]
    %base = getelementptr i32, ptr %alloca, i64 <const>   ; mismatched source type!
    %elem = getelementptr i32, ptr %base, i64 %var
    store i32 %val, ptr %elem
    ; or: %loaded = load i32, ptr %elem

The i32 GEP on an i64 alloca is a type reinterpretation (viewing i64 as pairs of i32).
We lower this to:
    %adj = add i64 %var, <const>                 ; combined i32-index from alloca
    %i64_idx = lshr i64 %adj, 1                  ; which i64 element (adj / 2)
    %is_high = and i64 %adj, 1                    ; low half (0) or high half (1)
    %gep = getelementptr [N x i64], ptr %alloca, i64 0, i64 %i64_idx
    ; For stores: read-modify-write with shift/mask based on is_high
    ; For loads: load i64, shift, truncate
"""
function lower_chained_mismatched_geps!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            to_erase = LLVM.Instruction[]
            for bb in fn.blocks
                for inst in bb.instructions
                    # Find the "base" GEP: gep <small_type>, ptr %alloca, i64 <const>
                    # where small_type doesn't match the alloca element type
                    inst isa LLVM.GetElementPtrInst || continue
                    gep_ops = inst.operands
                    base = gep_ops[1]
                    base isa LLVM.AllocaInst || continue
                    length(gep_ops) == 2 || continue  # single-index GEP
                    gep_ops[2] isa LLVM.ConstantInt || continue  # constant index

                    alloca = base
                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
                    alloca_ty isa LLVM.ArrayType || continue

                    src_ety = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                    alloca_elem_ty = alloca_ty.element_type

                    # Only handle when GEP source type is smaller than alloca element type
                    src_size = llvm_type_size(src_ety)
                    elem_size = llvm_type_size(alloca_elem_ty)
                    (src_size > 0 && elem_size > 0 && src_size < elem_size) || continue
                    # And both are integer types (or at least the alloca element is)
                    alloca_elem_ty isa LLVM.IntegerType || continue

                    const_idx = convert(Int64, gep_ops[2])
                    ratio = elem_size ÷ src_size  # how many small elements fit in one large element

                    # Process all users of this base GEP
                    for use in collect(inst.uses)
                        user = use.user

                        if user isa LLVM.GetElementPtrInst
                            # Chained GEP: gep <type>, ptr %base, i64 %var
                            user_ops = user.operands
                            length(user_ops) == 2 || continue
                            user_src_ety = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
                            user_src_size = llvm_type_size(user_src_ety)

                            if user_src_size == src_size
                                # Same source type: combined index is const_idx + var_idx
                                var_idx = user_ops[2]
                                lower_chained_gep_users!(fn, alloca, alloca_ty, alloca_elem_ty,
                                                          elem_size, src_size, ratio,
                                                          const_idx, var_idx, user, to_erase)
                                changed = true
                            elseif user_src_size == 1
                                # Byte-offset GEP from the base: gep i8, ptr %base, i64 %byte_off
                                # Combined byte offset from alloca = const_idx * src_size + byte_off
                                byte_off_var = user_ops[2]
                                lower_byte_offset_from_base_gep!(fn, alloca, alloca_ty, alloca_elem_ty,
                                                                  elem_size, const_idx, src_size,
                                                                  byte_off_var, user, to_erase)
                                changed = true
                            else
                                continue
                            end

                        elseif user isa LLVM.StoreInst
                            # Direct store through base GEP (constant index only)
                            store_ops = user.operands
                            store_ops[2] == inst || continue  # inst must be the pointer operand
                            lower_direct_mismatched_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                                             elem_size, src_size, ratio,
                                                             const_idx, user, :store, to_erase)
                            changed = true

                        elseif user isa LLVM.LoadInst
                            lower_direct_mismatched_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                                             elem_size, src_size, ratio,
                                                             const_idx, user, :load, to_erase)
                            changed = true
                        end
                    end

                    # If all uses are handled, erase the base GEP too
                    if isempty(collect(inst.uses))
                        push!(to_erase, inst)
                    end
                end
            end
            for inst in to_erase
                LLVM.erase!(inst)
            end
        end
    end
end

"""Lower users of a chained GEP (base_gep → user_gep → store/load)."""
function lower_chained_gep_users!(fn, alloca, alloca_ty, alloca_elem_ty,
                                   elem_size, src_size, ratio,
                                   const_idx, var_idx, user_gep, to_erase)
    for use in collect(user_gep.uses)
        user = use.user
        if user isa LLVM.StoreInst
            store_ops = user.operands
            store_ops[2] == user_gep || continue
            lower_variable_idx_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                        elem_size, src_size, ratio,
                                        const_idx, var_idx,
                                        store_ops[1], user, :store, to_erase)
        elseif user isa LLVM.LoadInst
            lower_variable_idx_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                        elem_size, src_size, ratio,
                                        const_idx, var_idx,
                                        nothing, user, :load, to_erase)
        elseif user isa LLVM.GetElementPtrInst
            # Triple-chained GEP (e.g., gep i8, ptr %user_gep, %byte_off)
            # The user_gep already has an i32-typed variable index, and this adds a byte offset.
            # Compute combined byte offset: (const_idx + var_idx) * src_size + this_gep_byte_offset
            user2_ops = user.operands
            length(user2_ops) == 2 || continue
            user2_src_ety = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(user))
            user2_src_size = llvm_type_size(user2_src_ety)
            # This must be a byte-offset GEP (i8 source)
            user2_src_size == 1 || continue

            # The byte offset from this third GEP: user2_ops[2] (may be variable)
            # Combined byte offset = (const_idx + var_idx) * src_size + byte_offset_3
            # This is too complex for general handling; handle users of THIS gep recursively
            byte_off_3 = user2_ops[2]
            for use3 in collect(user.uses)
                user3 = use3.user
                if user3 isa LLVM.StoreInst
                    store3_ops = user3.operands
                    store3_ops[2] == user || continue
                    lower_triple_chain_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                                elem_size, src_size, ratio,
                                                const_idx, var_idx, byte_off_3,
                                                store3_ops[1], user3, :store, to_erase)
                elseif user3 isa LLVM.LoadInst
                    lower_triple_chain_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                                elem_size, src_size, ratio,
                                                const_idx, var_idx, byte_off_3,
                                                nothing, user3, :load, to_erase)
                end
            end
            if isempty(collect(user.uses))
                push!(to_erase, user)
            end
        end
    end
    # Erase user_gep if all its uses are handled
    if isempty(collect(user_gep.uses))
        push!(to_erase, user_gep)
    end
end

"""
Lower a variable-index access through a chained GEP to proper element-level access.
Combined index from alloca: adj = const_idx + var_idx
Byte offset: adj * src_size
Element index: byte_offset / elem_size
Inner byte offset: byte_offset % elem_size
"""
function lower_variable_idx_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                     elem_size, src_size, ratio,
                                     const_idx, var_idx,
                                     store_value, inst, mode, to_erase)
    i64 = LLVM.Int64Type()
    i32 = LLVM.Int32Type()

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(inst))

        # Compute adjusted index: adj = var_idx + const_idx
        var_i64 = if var_idx.value_type != i64
            LLVM.sext!(builder, var_idx, i64, "chain_sext")
        else
            var_idx
        end
        adj = if const_idx == 0
            var_i64
        else
            LLVM.add!(builder, var_i64, LLVM.ConstantInt(i64, const_idx), "chain_adj")
        end

        # Compute byte offset: byte_off = adj * src_size
        byte_off = if src_size == 1
            adj
        else
            LLVM.mul!(builder, adj, LLVM.ConstantInt(i64, src_size), "chain_byte")
        end

        emit_element_rmw_access!(builder, alloca, alloca_ty, alloca_elem_ty,
                                  elem_size, byte_off, store_value, inst, mode, to_erase)
    end
end

"""
Lower a triple-chained GEP access.
Combined byte offset: (const_idx + var_idx) * src_size + byte_off_3
"""
function lower_triple_chain_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                     elem_size, src_size, ratio,
                                     const_idx, var_idx, byte_off_3,
                                     store_value, inst, mode, to_erase)
    i64 = LLVM.Int64Type()

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(inst))

        # adj = var_idx + const_idx
        var_i64 = if var_idx.value_type != i64
            LLVM.sext!(builder, var_idx, i64, "tc_sext")
        else
            var_idx
        end
        adj = if const_idx == 0
            var_i64
        else
            LLVM.add!(builder, var_i64, LLVM.ConstantInt(i64, const_idx), "tc_adj")
        end

        # byte_off_base = adj * src_size
        byte_off_base = if src_size == 1
            adj
        else
            LLVM.mul!(builder, adj, LLVM.ConstantInt(i64, src_size), "tc_base_byte")
        end

        # total_byte_off = byte_off_base + byte_off_3
        byte_off_3_i64 = if byte_off_3.value_type != i64
            LLVM.sext!(builder, byte_off_3, i64, "tc_bo3_sext")
        else
            byte_off_3
        end
        total_byte_off = LLVM.add!(builder, byte_off_base, byte_off_3_i64, "tc_total_byte")

        emit_element_rmw_access!(builder, alloca, alloca_ty, alloca_elem_ty,
                                  elem_size, total_byte_off, store_value, inst, mode, to_erase)
    end
end

"""
Lower accesses through a base mismatched GEP followed by a byte-offset GEP.
Pattern: base = gep i32, ptr alloca, i64 const; ptr = gep i8, ptr base, i64 byte_off_var
Combined byte offset from alloca: const * src_size + byte_off_var
"""
function lower_byte_offset_from_base_gep!(fn, alloca, alloca_ty, alloca_elem_ty,
                                           elem_size, const_idx, src_size,
                                           byte_off_var, user_gep, to_erase)
    i64 = LLVM.Int64Type()
    base_byte_offset = const_idx * src_size  # constant part

    for use in collect(user_gep.uses)
        user = use.user
        if user isa LLVM.StoreInst
            store_ops = user.operands
            store_ops[2] == user_gep || continue
            lower_byte_offset_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                       elem_size, base_byte_offset, byte_off_var,
                                       store_ops[1], user, :store, to_erase)
        elseif user isa LLVM.LoadInst
            lower_byte_offset_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                       elem_size, base_byte_offset, byte_off_var,
                                       nothing, user, :load, to_erase)
        end
    end
    if isempty(collect(user_gep.uses))
        push!(to_erase, user_gep)
    end
end

function lower_byte_offset_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                    elem_size, base_byte_offset, byte_off_var,
                                    store_value, inst, mode, to_erase)
    i64 = LLVM.Int64Type()

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(inst))

        # total_byte_off = base_byte_offset + byte_off_var
        bo_var_i64 = if byte_off_var.value_type != i64
            LLVM.sext!(builder, byte_off_var, i64, "bo_sext")
        else
            byte_off_var
        end
        total_byte_off = if base_byte_offset == 0
            bo_var_i64
        else
            LLVM.add!(builder, bo_var_i64, LLVM.ConstantInt(i64, base_byte_offset), "bo_total")
        end

        emit_element_rmw_access!(builder, alloca, alloca_ty, alloca_elem_ty,
                                  elem_size, total_byte_off, store_value, inst, mode, to_erase)
    end
end

"""
A scalar as an integer of the same width, so it can take part in the shift and
mask arithmetic that packing into a wider element needs.

`zext` and `trunc` are integer-only in LLVM, but nothing in the C builder API
checks that: `LLVM.zext!` on a `half` builds `zext half %x to i64` and returns
it happily. The result verifies nowhere, survives every later pass, and reaches
the SPIR-V emitter as a conversion with a float operand, which it lowers to a
bare `OpUConvert %uint` — an integer where the store wants a `half`. That is
how a packed `@private Float16` array became `OpStore Pointer's type does not
match Object's type` rather than a compile error.
"""
pack_as_int!(builder, value, name) = pack_as_int!(builder, value, value.value_type, name)
pack_as_int!(builder, value, ::LLVM.IntegerType, name) = value
pack_as_int!(builder, value, ty::LLVM.PointerType, name) =
    LLVM.ptrtoint!(builder, value, LLVM.IntType(llvm_type_size(ty) * 8), name)
pack_as_int!(builder, value, ty::LLVM.LLVMType, name) =
    LLVM.bitcast!(builder, value, LLVM.IntType(llvm_type_size(ty) * 8), name)

# An aggregate cannot be bitcast either: `bitcast [1 x i8] %x to i8` verifies nowhere and
# reached the emitter as an `OpBitcast` of an array, which spirv-val refuses. That is what
# storing a closure's captured `Bool` into its private copy (`private_arguments`) built, in
# any function not inlined. Its members, each packed, go to their offsets instead (offsets
# as `llvm_type_size` counts them, as everything packed here is).
function pack_as_int!(builder, value, ty::Union{LLVM.ArrayType, LLVM.StructType}, name)
    int_ty = LLVM.IntType(llvm_type_size(ty) * 8)
    packed = LLVM.ConstantInt(int_ty, 0)
    offset = 0
    for (i, member_ty) in enumerate(aggregate_members(ty))
        bits = pack_as_int!(builder, LLVM.extract_value!(builder, value, i - 1, name), name)
        wide = bits.value_type == int_ty ? bits : LLVM.zext!(builder, bits, int_ty, name)
        shifted = offset == 0 ? wide : LLVM.shl!(builder, wide, LLVM.ConstantInt(int_ty, 8offset), name)
        packed = LLVM.or!(builder, packed, shifted, name)
        offset += llvm_type_size(member_ty)
    end
    return packed
end

"""Inverse of [`pack_as_int!`](@ref): an integer of the right width back to `ty`."""
unpack_from_int!(builder, value, ty::LLVM.IntegerType, name) =
    value.value_type == ty ? value : LLVM.trunc!(builder, value, ty, name)
unpack_from_int!(builder, value, ty::LLVM.PointerType, name) = LLVM.inttoptr!(builder, value, ty, name)
unpack_from_int!(builder, value, ty::LLVM.LLVMType, name) = LLVM.bitcast!(builder, value, ty, name)
function unpack_from_int!(builder, value, ty::Union{LLVM.ArrayType, LLVM.StructType}, name)
    aggregate = LLVM.UndefValue(ty)
    offset = 0
    for (i, member_ty) in enumerate(aggregate_members(ty))
        size = llvm_type_size(member_ty)
        part = offset == 0 ? value : LLVM.lshr!(builder, value, LLVM.ConstantInt(value.value_type, 8offset), name)
        bits = LLVM.IntType(8size)
        narrowed = part.value_type == bits ? part : LLVM.trunc!(builder, part, bits, name)
        member = unpack_from_int!(builder, narrowed, member_ty, name)
        aggregate = LLVM.insert_value!(builder, aggregate, member, i - 1, name)
        offset += size
    end
    return aggregate
end

aggregate_members(ty::LLVM.ArrayType) = fill(ty.element_type, ty.length)
aggregate_members(ty::LLVM.StructType) = collect(ty.elements)

"""
    lower_subword_access_on_integer_allocas!(mod::LLVM.Module)

A load or store narrower than an integer alloca, at a constant byte offset into it
(`subword_offset`): the value shifted into place and spliced in with a read-modify-write,
or shifted out.

    %a = alloca i16
    store i8 %lo, ptr %a
    store i8 %hi, ptr (gep i8, ptr %a, 1)
    %v = load i16, ptr %a

SROA leaves this of a pair of `Bool`s that is also read whole: the lanes of GPUArrays'
`mapreduce` in `istril`. A SPIR-V variable of a scalar type has no byte inside it to point
at, and the emitter spliced both stores into the low byte, so the reduction read `false`.
"""
function lower_subword_access_on_integer_allocas!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        accesses = Tuple{LLVM.Instruction,LLVM.AllocaInst,Int}[]
        for bb in fn.blocks, inst in bb.instructions
            (inst isa LLVM.StoreInst || inst isa LLVM.LoadInst) || continue
            found = subword_offset(inst isa LLVM.StoreInst ? inst.operands[2] : inst.operands[1])
            found === nothing && continue
            alloca, off = found
            slot = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
            (slot isa LLVM.IntegerType && slot.width <= 64) || continue
            access_ty = inst isa LLVM.StoreInst ? inst.operands[1].value_type : inst.value_type
            bits = llvm_type_size(access_ty) * 8
            (0 < bits < slot.width && 0 <= off && 8 * off + bits <= slot.width) || continue
            push!(accesses, (inst, alloca, off))
        end
        isempty(accesses) && continue
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            for (inst, alloca, off) in accesses
                ptr = inst isa LLVM.StoreInst ? inst.operands[2] : inst.operands[1]
                slot = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
                LLVM.position!(builder, insertion_point(inst))
                shift = LLVM.ConstantInt(slot, 8 * off)
                full = LLVM.load!(builder, slot, alloca, "subword_slot")
                if inst isa LLVM.StoreInst
                    v = inst.operands[1]
                    bits = llvm_type_size(v.value_type) * 8
                    wide = LLVM.zext!(builder, pack_as_int!(builder, v, "subword_bits"), slot, "subword_wide")
                    ones = slot.width == 64 ? ~UInt64(0) : (UInt64(1) << slot.width) - UInt64(1)
                    keep = LLVM.ConstantInt(slot, ones & ~(((UInt64(1) << bits) - UInt64(1)) << (8 * off)))
                    kept = LLVM.and!(builder, full, keep, "subword_kept")
                    placed = off == 0 ? wide : LLVM.shl!(builder, wide, shift, "subword_placed")
                    LLVM.store!(builder, LLVM.or!(builder, kept, placed, "subword_merged"), alloca)
                else
                    bits = llvm_type_size(inst.value_type) * 8
                    low = off == 0 ? full : LLVM.lshr!(builder, full, shift, "subword_shr")
                    part = LLVM.trunc!(builder, low, LLVM.IntType(bits), "subword_part")
                    LLVM.replace_uses!(inst, unpack_from_int!(builder, part, inst.value_type, "subword_value"))
                end
                LLVM.erase!(inst)
                erase_dead_geps!(ptr)
            end
        end
    end
    return nothing
end

"""The alloca `ptr` points into and the constant byte offset, through `gep i8` with a
constant index; `nothing` for any other pointer."""
subword_offset(@nospecialize(ptr)) = nothing
subword_offset(a::LLVM.AllocaInst) = (a, 0)
function subword_offset(gep::LLVM.GetElementPtrInst)
    src = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    (src isa LLVM.IntegerType && src.width == 8 && length(gep.operands) == 2) || return nothing
    idx = gep.operands[2]
    idx isa LLVM.ConstantInt || return nothing
    base = subword_offset(gep.operands[1])
    base === nothing && return nothing
    return (base[1], base[2] + convert(Int, idx))
end

"""Erase `ptr` and the GEPs under it that nothing uses any more."""
erase_dead_geps!(@nospecialize(ptr)) = nothing
function erase_dead_geps!(gep::LLVM.GetElementPtrInst)
    isempty(LLVM.uses(gep)) || return nothing
    base = gep.operands[1]
    LLVM.erase!(gep)
    return erase_dead_geps!(base)
end

"""
Lower a direct access (constant index only) through the base mismatched GEP.
"""
function lower_direct_mismatched_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                          elem_size, src_size, ratio,
                                          const_idx, inst, mode, to_erase)
    byte_offset = const_idx * src_size
    elem_idx = byte_offset ÷ elem_size
    inner = byte_offset % elem_size

    if elem_idx < 0
        # Negative offset — this is just the base adjustment, skip
        return
    end

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(inst))

        gep = LLVM.gep!(builder, alloca_ty, alloca,
                         [LLVM.ConstantInt(LLVM.Int64Type(), 0),
                          LLVM.ConstantInt(LLVM.Int64Type(), elem_idx)],
                         "dm_gep")

        if mode == :store
            value = inst.operands[1]
            store_ty = value.value_type
            store_bits = llvm_type_size(store_ty) * 8
            elem_bits = elem_size * 8
            shift_bits = inner * 8

            old_val = LLVM.load!(builder, alloca_elem_ty, gep, "dm_load")
            int_val = pack_as_int!(builder, value, "dm_bits")
            ext_val = store_bits < elem_bits ?
                LLVM.zext!(builder, int_val, alloca_elem_ty, "dm_zext") : int_val
            if shift_bits > 0
                ext_val = LLVM.shl!(builder, ext_val, LLVM.ConstantInt(alloca_elem_ty, shift_bits), "dm_shl")
            end
            clear_mask = ~(((UInt64(1) << store_bits) - 1) << shift_bits)
            masked = LLVM.and!(builder, old_val, LLVM.ConstantInt(alloca_elem_ty, clear_mask), "dm_mask")
            merged = LLVM.or!(builder, masked, ext_val, "dm_merge")
            LLVM.store!(builder, merged, gep)
            push!(to_erase, inst)
        else  # :load
            load_ty = inst.value_type
            load_bits = llvm_type_size(load_ty) * 8
            elem_bits = elem_size * 8
            shift_bits = inner * 8

            full = LLVM.load!(builder, alloca_elem_ty, gep, "dm_full")
            if shift_bits > 0
                full = LLVM.lshr!(builder, full, LLVM.ConstantInt(alloca_elem_ty, shift_bits), "dm_shr")
            end
            narrowed = load_bits < elem_bits ?
                LLVM.trunc!(builder, full, LLVM.IntType(load_bits), "dm_trunc") : full
            result = unpack_from_int!(builder, narrowed, load_ty, "dm_bits")
            LLVM.replace_uses!(inst, result)
            push!(to_erase, inst)
        end
    end
end

"""
    lower_constant_subelement_access!(mod::LLVM.Module)

A store or load of `<T>` at a CONSTANT element of an `[N x E]` alloca, where `E`
is an integer at least as wide as `T` and not `T` itself: read-modify-written
into that word, or bitcast when the two are the same width.

Three pointer shapes, each of which every other pass here declines:

    store <2 x half> %v, ptr %alloca                            ; element zero
    store <2 x half> %v, ptr (gep [N x i64], ptr %alloca, 0, k) ; element k
    store <4 x half> %v, ptr (gep <4 x half>, ptr %alloca, k)   ; same-width pun

The first has no GEP at all. It arrives that way by constant folding rather than
from the front end: the offset into element zero is zero, `gep i8, ptr %a, 0`
folds to `%a` inside the IRBuilder, and a bare store of a narrow value through a
pointer to a wide slot is what is left. The second is the front end's own
spelling whenever the access happens to land exactly on an element boundary —
for `MVector{10,f16vec2}` in `[5 x i64]` that is every other element, which is
why half the stores lowered and half did not. The third is a typed GEP that
stayed typed: `convert_typepunned_geps_to_byte_geps!` converts only STRICTLY
narrower accesses, so an `<4 x half>` indexing an `i64` slot goes through it
untouched.

The emitter has no lowering for either, and emits them verbatim:

    OpStore Pointer's type does not match Object's type

Runs after `lower_byte_gep_chain_on_allocas!`, so anything still expressible as
a byte GEP has already been lowered as one and this sees only the residue.
"""
function lower_constant_subelement_access!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        to_erase = LLVM.Instruction[]
        for bb in fn.blocks, inst in bb.instructions
            if inst isa LLVM.StoreInst
                ptr = inst.operands[2]
                access_ty = inst.operands[1].value_type
                mode = :store
            elseif inst isa LLVM.LoadInst
                ptr = inst.operands[1]
                access_ty = inst.value_type
                mode = :load
            else
                continue
            end
            # Which alloca, which index, and what the index counts. The three
            # pointer shapes differ only in that last part.
            alloca, idx, idx_in_elems = if ptr isa LLVM.AllocaInst
                # No GEP: element zero, whose offset folded the GEP away.
                ptr, 0, true
            elseif ptr isa LLVM.GetElementPtrInst
                ops = ptr.operands
                ops[1] isa LLVM.AllocaInst || continue
                alloca_ty0 = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(ops[1]))
                src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
                if length(ops) == 3
                    # `[N x E], ptr, 0, k`: the leading zero is the array itself,
                    # so `k` counts ELEMENTS.
                    (ops[2] isa LLVM.ConstantInt && convert(Int64, ops[2]) == 0) || continue
                    ops[3] isa LLVM.ConstantInt || continue
                    src_ty == alloca_ty0 || continue
                    ops[1], convert(Int64, ops[3]), true
                elseif length(ops) == 2
                    # `<T>, ptr, k`: `k` counts ACCESS-type units. This is what a
                    # type-pun of the SAME width leaves behind, since
                    # `convert_typepunned_geps_to_byte_geps!` only takes strictly
                    # narrower accesses and declines it.
                    ops[2] isa LLVM.ConstantInt || continue
                    src_ty == access_ty || continue
                    ops[1], convert(Int64, ops[2]), false
                else
                    continue
                end
            else
                continue
            end
            alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
            alloca_ty isa LLVM.ArrayType || continue
            alloca_elem_ty = alloca_ty.element_type
            alloca_elem_ty isa LLVM.IntegerType || continue
            access_size = llvm_type_size(access_ty)
            elem_size = llvm_type_size(alloca_elem_ty)
            (access_size > 0 && elem_size > 0 && access_size <= elem_size) || continue
            # Equal widths are a pure type-pun rather than a sub-element access:
            # `<4 x half>` is exactly an `i64`, so the word needs a bitcast and
            # no shifting. `lower_direct_mismatched_access!` degenerates to that
            # on its own — the mask clears nothing and the shift is zero — which
            # is why it is worth routing here instead of spelling it twice. An
            # access that IS the element type is not a pun and must not be
            # touched.
            (access_size < elem_size || access_ty != alloca_elem_ty) || continue
            elem_size % access_size == 0 || continue
            idx >= 0 || continue
            # `lower_direct_mismatched_access!` counts its index in units of the
            # ACCESS type, so an element index is scaled into those units. Exact,
            # because the access divides the element.
            const_idx = idx_in_elems ? idx * (elem_size ÷ access_size) : idx
            lower_direct_mismatched_access!(fn, alloca, alloca_ty, alloca_elem_ty,
                                            elem_size, access_size,
                                            elem_size ÷ access_size, const_idx,
                                            inst, mode, to_erase)
        end
        for inst in to_erase
            LLVM.erase!(inst)
        end
    end
end

"""
Emit element-level RMW access given a byte offset expression (may be variable).
Computes: elem_idx = byte_off / elem_size, inner = byte_off % elem_size
Then does proper load/store with shift/mask for partial element access.
"""
function emit_element_rmw_access!(builder, alloca, alloca_ty, alloca_elem_ty,
                                   elem_size, byte_off, store_value, inst, mode, to_erase)
    i64 = LLVM.Int64Type()
    elem_bits = elem_size * 8

    # elem_idx = byte_off / elem_size (arithmetic shift right for power-of-2)
    elem_shift = Int(log2(elem_size))
    elem_idx = LLVM.ashr!(builder, byte_off, LLVM.ConstantInt(i64, elem_shift), "chain_eidx")

    # inner_byte = byte_off % elem_size (mask for power-of-2)
    inner_byte = LLVM.and!(builder, byte_off, LLVM.ConstantInt(i64, elem_size - 1), "chain_inner")

    # shift_bits = inner_byte * 8
    shift_bits = LLVM.shl!(builder, inner_byte, LLVM.ConstantInt(i64, 3), "chain_shift")

    # GEP to the element
    gep = LLVM.gep!(builder, alloca_ty, alloca,
                     [LLVM.ConstantInt(i64, 0), elem_idx], "chain_gep")

    if mode == :store
        store_ty = store_value.value_type
        store_bits = llvm_type_size(store_ty) * 8

        old_val = LLVM.load!(builder, alloca_elem_ty, gep, "chain_old")

        # Zero-extend stored value to element width. `pack_as_int!` first: a
        # `half` or a `float` has no `zext`, and building one anyway is what
        # produced invalid SPIR-V from a packed `@private Float16` array.
        int_val = pack_as_int!(builder, store_value, "chain_bits")
        ext_val = store_bits < elem_bits ?
            LLVM.zext!(builder, int_val, alloca_elem_ty, "chain_zext") : int_val

        # Convert shift from i64 to alloca_elem_ty
        shift_in_elem_ty = LLVM.trunc!(builder, shift_bits, alloca_elem_ty, "chain_shift_t")

        # Shift value into position
        shifted_val = LLVM.shl!(builder, ext_val, shift_in_elem_ty, "chain_shl")

        # Create mask: ~(((1 << store_bits) - 1) << shift)
        mask_base = LLVM.ConstantInt(alloca_elem_ty, (UInt64(1) << store_bits) - 1)
        mask_shifted = LLVM.shl!(builder, mask_base, shift_in_elem_ty, "chain_mask_s")
        mask_inv = LLVM.not!(builder, mask_shifted, "chain_mask_inv")
        masked_old = LLVM.and!(builder, old_val, mask_inv, "chain_masked")

        # OR in new value
        merged = LLVM.or!(builder, masked_old, shifted_val, "chain_merged")
        LLVM.store!(builder, merged, gep)
        push!(to_erase, inst)

    else  # :load
        load_ty = inst.value_type
        load_bits = llvm_type_size(load_ty) * 8

        full = LLVM.load!(builder, alloca_elem_ty, gep, "chain_full")

        # Convert shift from i64 to alloca_elem_ty
        shift_in_elem_ty = LLVM.trunc!(builder, shift_bits, alloca_elem_ty, "chain_shift_t")

        # Shift right
        shifted = LLVM.lshr!(builder, full, shift_in_elem_ty, "chain_shr")

        # Truncate to the loaded width, then back to the loaded type
        narrowed = load_bits < elem_bits ?
            LLVM.trunc!(builder, shifted, LLVM.IntType(load_bits), "chain_trunc") : shifted
        result = unpack_from_int!(builder, narrowed, load_ty, "chain_bits")
        LLVM.replace_uses!(inst, result)
        push!(to_erase, inst)
    end
end

"""
    find_element_at_offset(ty, byte_offset) → (element_type, gep_indices, inner_byte_offset)

Find the scalar element at a given byte offset within a composite type.
Returns the element type, the GEP index path to reach it, and any remaining
byte offset within that element (for partial writes).
"""
function find_element_at_offset(ty::LLVM.LLVMType, byte_offset::Int)
    indices = Int[]
    current = ty
    remaining = byte_offset
    while true
        if current isa LLVM.ArrayType
            elem_ty = current.element_type
            elem_size = llvm_type_size(elem_ty)
            elem_size == 0 && return nothing, Int[], 0
            idx = remaining ÷ elem_size
            remaining = remaining % elem_size
            push!(indices, idx)
            if remaining == 0 || !(elem_ty isa LLVM.StructType || elem_ty isa LLVM.ArrayType)
                return elem_ty, indices, remaining
            end
            current = elem_ty
        elseif current isa LLVM.StructType
            elems = current.elements
            offset_acc = 0
            found = false
            for (i, member_ty) in enumerate(elems)
                member_size = llvm_type_size(member_ty)
                if offset_acc + member_size > remaining
                    push!(indices, i - 1)
                    remaining -= offset_acc
                    if remaining == 0 || !(member_ty isa LLVM.StructType || member_ty isa LLVM.ArrayType)
                        return member_ty, indices, remaining
                    end
                    current = member_ty
                    found = true
                    break
                end
                offset_acc += member_size
            end
            !found && return nothing, Int[], 0
        else
            # Scalar type at this level
            return current, indices, remaining
        end
    end
end

"""Trace a pointer through GEPs back to its alloca, if any."""
# Check if a GEP chain from ptr to its alloca contains any GEP with dynamic indices.
function gep_chain_has_dynamic_indices(ptr::LLVM.Value)
    current = ptr
    while current isa LLVM.GetElementPtrInst
        ops = current.operands
        for i in 2:length(ops)
            if resolve_const_gep_index(ops[i]) === nothing
                return true
            end
        end
        current = ops[1]
    end
    return false
end

function trace_to_alloca(ptr::LLVM.Value)
    ptr isa LLVM.AllocaInst && return ptr
    if ptr isa LLVM.GetElementPtrInst
        return trace_to_alloca(ptr.operands[1])
    elseif ptr isa LLVM.BitCastInst || ptr isa LLVM.AddrSpaceCastInst
        return trace_to_alloca(ptr.operands[1])
    end
    return nothing
end

"""
Try to resolve an LLVM value used as a GEP index to a compile-time integer.
Handles literal constants and simple constant-expression instruction chains.
"""
function resolve_const_gep_index(v::LLVM.Value)
    if v isa LLVM.ConstantInt
        return convert(Int, v)
    elseif v isa LLVM.ZExtInst || v isa LLVM.SExtInst || v isa LLVM.TruncInst
        return resolve_const_gep_index(v.operands[1])
    elseif v isa LLVM.AddInst
        a = resolve_const_gep_index(v.operands[1])
        b = resolve_const_gep_index(v.operands[2])
        return (a === nothing || b === nothing) ? nothing : (a + b)
    elseif v isa LLVM.SubInst
        a = resolve_const_gep_index(v.operands[1])
        b = resolve_const_gep_index(v.operands[2])
        return (a === nothing || b === nothing) ? nothing : (a - b)
    end
    return nothing
end

"""
    gep_element_type_and_offset(src_ty, indices, dl) → (element_type, byte_offset)

Walk GEP indices through a type hierarchy to find the pointed-to element type
and its byte offset from the base, as `dl` lays the types out. The first index is
a pointer-level array offset; subsequent indices drill into struct members /
array elements. The offsets were the fields' sizes added up, which put the third
field of `{ float, i64, float }` at 12, inside the `i64`, where the datalayout
(and `flatten_type_with_offsets`) has it at 16: `fill!` with such a struct wrote
the `i64`'s high half where the last `Float32` belongs.
"""
function gep_element_type_and_offset(src_ty::LLVM.LLVMType, indices::Vector{Int}, dl::LLVM.DataLayout)
    offset = 0
    current_ty = src_ty
    for (j, idx) in enumerate(indices)
        if j == 1
            # First index: array offset from pointer base
            offset += idx * Int(LLVM.abi_size(dl, src_ty))
        elseif current_ty isa LLVM.StructType
            offset += Int(LLVM.API.LLVMOffsetOfElement(dl, current_ty, UInt32(idx)))
            current_ty = current_ty.elements[idx+1]
        elseif current_ty isa LLVM.ArrayType
            elem_ty = current_ty.element_type
            offset += idx * Int(LLVM.abi_size(dl, elem_ty))
            current_ty = elem_ty
        else
            return nothing, 0
        end
    end
    return current_ty, offset
end

"""
    constant_gep_offset(gep, dl) -> Int or nothing

The byte offset `gep` adds to its pointer as `dl` lays the types out, when all its
indices are constants ([`gep_element_type_and_offset`](@ref)); `nothing` when one
is not, or when they index into a type without members.
"""
function constant_gep_offset(gep::LLVM.GetElementPtrInst, dl::LLVM.DataLayout)
    ops = gep.operands
    indices = Int[]
    for i in 2:length(ops)
        ops[i] isa LLVM.ConstantInt || return nothing
        push!(indices, convert(Int, ops[i]))
    end
    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
    ty, offset = gep_element_type_and_offset(src_ty, indices, dl)
    return ty === nothing ? nothing : offset
end

"""
    flatten_type_with_offsets(ty; dl=nothing) → [(index_path, scalar_type, byte_offset), ...]

Like `flatten_type_to_scalars` but also computes byte offsets.
When `dl` is provided, uses LLVM's DataLayout for correct struct padding.
Without `dl`, offsets are computed by summing field sizes (no padding -- only correct for packed types).
"""
function flatten_type_with_offsets(ty::LLVM.LLVMType; dl::Union{Nothing,LLVM.DataLayout}=nothing)
    result = Tuple{Vector{Int}, LLVM.LLVMType, Int}[]
    if dl !== nothing
        flatten_with_dl!(result, Int[], ty, 0, dl)
    else
        # Legacy path: sum sizes without padding (only correct for packed types)
        scalars = flatten_type_to_scalars(ty)
        offset = 0
        for (path, sty) in scalars
            push!(result, (path, sty, offset))
            offset += llvm_type_size(sty)
        end
    end
    return result
end

function flatten_with_dl!(result, path, ty::LLVM.StructType, base_offset, dl::LLVM.DataLayout)
    for i in 0:(length(ty.elements) - 1)
        member_ty = ty.elements[i + 1]
        member_offset = Int(LLVM.API.LLVMOffsetOfElement(dl, ty, UInt32(i)))
        flatten_with_dl!(result, vcat(path, [i]), member_ty, base_offset + member_offset, dl)
    end
end

function flatten_with_dl!(result, path, ty::LLVM.ArrayType, base_offset, dl::LLVM.DataLayout)
    elem_ty = ty.element_type
    elem_size = Int(LLVM.storage_size(dl, elem_ty))
    for i in 0:(ty.length - 1)
        flatten_with_dl!(result, vcat(path, [i]), elem_ty, base_offset + i * elem_size, dl)
    end
end

function flatten_with_dl!(result, path, ty::LLVM.LLVMType, base_offset, ::LLVM.DataLayout)
    push!(result, (path, ty, base_offset))
end

"""
    keepmask(nbytes, at) -> UInt64

The bits of a scalar field that a store of `nbytes` bytes at byte `at` of it leaves
alone: the read-modify-write that lowers a narrower store into a wider field keeps these
and ORs the stored value into the rest. An `i32` written into half of a pointer clears 32
bits, not 8.
"""
keepmask(nbytes::Integer, at::Integer) = ~(((UInt64(1) << (8 * nbytes)) - UInt64(1)) << (8 * at))

"""
    decompose_typepun_gep_loads!(mod, dl)

Decompose type-punning loads through GEPs into struct allocas.

LLVM's memcpy optimization generates patterns like:
    %gep = getelementptr { [3 x float], ... }, ptr %alloca, 0, 0, 0, 2
    %val = load i64, ptr %gep   ; reads 8 bytes starting from a float field

SPIR-V requires strict type matching — can't load i64 from a float*.
This pass decomposes such loads into properly-typed field loads + pack:
    %f1 = load float, ptr %gep_to_field_at_offset_8
    %f2 = load float, ptr %gep_to_field_at_offset_12
    %i1 = bitcast float %f1 to i32
    %i2 = bitcast float %f2 to i32
    %w1 = zext i32 %i1 to i64
    %w2 = zext i32 %i2 to i64
    %w2s = shl i64 %w2, 32
    %val = or i64 %w1, %w2s

For narrower loads (e.g., load i8 from i32*), loads the full type and truncates.
"""
function decompose_typepun_gep_loads!(mod::LLVM.Module, dl::LLVM.DataLayout)
    # Layouts are immutable throughout this pass and share one DataLayout.
    # Rebuilding every scalar path for every load, and again after each rewrite,
    # made large BSDF arrays allocate billions of temporary path vectors.
    layouts = Dict{LLVM.LLVMType, Vector{Tuple{Vector{Int}, LLVM.LLVMType, Int}}}()
    fields(ty) = get!(layouts, ty) do
        flatten_type_with_offsets(ty; dl)
    end
    for fn in mod.functions
        isempty(fn.blocks) && continue
        # Rewrites insert only correctly typed field accesses. Previously checked
        # operations cannot become type puns later in this pass. Keep the restart
        # for iterator safety after erasure, without reanalyzing the same loads.
        examined = Set{LLVM.API.LLVMValueRef}()
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.LoadInst || continue
                    inst.ref in examined && continue
                    push!(examined, inst.ref)
                    load_ty = inst.value_type
                    is_int_load = load_ty isa LLVM.IntegerType
                    is_float_load = (load_ty == LLVM.FloatType() ||
                                     load_ty == LLVM.DoubleType() ||
                                     load_ty == LLVM.HalfType())
                    (is_int_load || is_float_load) || continue
                    load_size = llvm_type_size(load_ty)
                    load_bits = load_size * 8
                    load_int_ty = is_int_load ? load_ty : LLVM.IntType(load_bits)

                    ptr = inst.operands[1]
                    ptr isa LLVM.GetElementPtrInst || continue

                    # Skip already-decomposed loads
                    startswith(inst.name, "typepun_") && continue

                    alloca = trace_to_alloca(ptr)
                    alloca === nothing && continue

                    # Skip if the GEP chain to the alloca passes through any GEP with
                    # dynamic (non-constant) indices. We only decompose fully-constant
                    # offset chains. Dynamic offsets must be handled by the SPIR-V emitter.
                    gep_chain_has_dynamic_indices(ptr) && continue

                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))

                    # Get GEP source element type, indices, and compute destination type + offset
                    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
                    ops = ptr.operands
                    indices = Int[]
                    for i in 2:length(ops)
                        op = ops[i]
                        idx = resolve_const_gep_index(op)
                        idx === nothing && @goto next_inst
                        push!(indices, idx)
                    end

                    elem_ty, gep_byte_off = gep_element_type_and_offset(src_ty, indices, dl)
                    elem_ty === nothing && continue

                    elem_size = llvm_type_size(elem_ty)

                    # Handle byte-GEPs into struct/array allocas (gep i8, ptr %alloca, <offset>)
                    # These have src_ty=i8, elem_ty=i8, but the alloca is a struct/array.
                    # Resolve byte offset to the containing field, load it, and extract
                    # the relevant bits via bitcast+shift+trunc.
                    #
                    # A flat GEP in any other type is the same pointer arithmetic, and
                    # reading its source type as the field's is what let one through:
                    # `lift_byte_geps_on_allocas!` spells element zero's narrow access
                    # `gep i32, ptr %alloca, 0`, because a byte GEP at offset zero folds
                    # back to the bare alloca. An `i32` load through an `i32` GEP looked
                    # like no pun at all, and on the `[3 x double]` a struct of three
                    # `Float64` is copied through in 4-byte chunks, the offset-zero chunk
                    # reached the emitter as an `OpLoad %uint` of a `double` array. So a
                    # flat GEP is taken here too — when the load disagrees with the field
                    # it lands in, and stays inside it, which is what the extraction
                    # below can express.
                    is_byte_gep = src_ty isa LLVM.IntegerType && src_ty.width == 8
                    aggregate = alloca_ty isa LLVM.StructType || alloca_ty isa LLVM.ArrayType
                    # Straight off the alloca, because the offset is computed from
                    # this GEP's own indices and would be relative to whatever a
                    # chained base points at.
                    # Straight off the alloca, with any number of indices: the offset
                    # is then the alloca's, whatever type the GEP itself names. That
                    # type can be stale, an alloca's former type left in a GEP after a
                    # pass retyped the alloca (`[5 x i32]`, indexed as the
                    # `{ [2 x i32], [2 x i32], float }` it was), and only the alloca's
                    # own field at the offset says what a load there reads.
                    flat = !is_byte_gep && ops[1] == alloca
                    containing = nothing
                    if aggregate && (is_byte_gep || flat)
                        for (path, fty, foff) in fields(alloca_ty)
                            fsz = llvm_type_size(fty)
                            if gep_byte_off >= foff && gep_byte_off < foff + fsz
                                containing = (path, fty, foff)
                                break
                            end
                        end
                    end
                    is_byte_gep && aggregate && containing === nothing && continue
                    # The load is exactly the alloca's field at the offset, but through a
                    # GEP whose own type disagrees: address the field through the
                    # alloca's type instead, and the emitter sees no pun at all.
                    if flat && containing !== nothing && containing[2] == load_ty &&
                       gep_byte_off == containing[3] && elem_ty != load_ty
                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                            for idx in containing[1]
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                            end
                            field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")
                            LLVM.API.LLVMSetOperand(inst, 0, field_ptr)
                        end
                        LLVM.name!(inst, "typepun_" * LLVM.name(inst))
                        changed = true
                        break
                    end
                    flat_pun = flat && containing !== nothing &&
                               (containing[2] != load_ty || gep_byte_off != containing[3]) &&
                               gep_byte_off - containing[3] + load_size <=
                                   llvm_type_size(containing[2])
                    within_field = containing !== nothing &&
                        gep_byte_off - containing[3] + load_size <= llvm_type_size(containing[2])
                    if within_field && (is_byte_gep || flat_pun)
                        cpath, cfty, cfoff = containing
                        byte_within_field = gep_byte_off - cfoff

                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            # GEP to the containing field
                            idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                            for idx in cpath
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                            end
                            field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")
                            field_val = LLVM.load!(builder, cfty, field_ptr, "typepun_load")

                            # Convert to integer
                            field_bits = llvm_type_size(cfty) * 8
                            int_val = if cfty isa LLVM.IntegerType
                                field_val
                            else
                                LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                            end

                            # Shift right to extract the byte
                            result = if byte_within_field > 0
                                shift = LLVM.ConstantInt(int_val.value_type, byte_within_field * 8)
                                shifted = LLVM.lshr!(builder, int_val, shift, "typepun_shr")
                                LLVM.trunc!(builder, shifted, load_int_ty, "typepun_trunc")
                            elseif field_bits > load_bits
                                LLVM.trunc!(builder, int_val, load_int_ty, "typepun_trunc")
                            else
                                int_val
                            end

                            typed_result = is_int_load ? result :
                                LLVM.bitcast!(builder, result, load_ty, "typepun_bcast")

                            LLVM.replace_uses!(inst, typed_result)
                            LLVM.erase!(inst)
                            changed = true
                            break
                        end
                        changed && break  # restart inner loop
                        continue
                    end

                    # A flat GEP's own source type says nothing about the slot it
                    # lands in, so the width a load is compared against is the
                    # field's. `lower_phi_select_function_ptrs!` reads a whole
                    # `ComplexF32` as `load i64, ptr (gep i64, ptr %[2 x float], 0)`;
                    # sized by the GEP that was an `i64` field and no pun, and
                    # reached the emitter as `OpLoad %ulong` of a float array. Sized
                    # by the field it is two floats, the wider load below.
                    flat && containing !== nothing &&
                        (elem_size = llvm_type_size(containing[2]))

                    # Only handle type-punning (load size != element size)
                    elem_size == load_size && continue

                    if load_size > elem_size
                        # Wider load: select scalar fields within [gep_byte_off, gep_byte_off + load_size)
                        all_fields = fields(alloca_ty)
                        selected = filter(all_fields) do (path, fty, foff)
                            fsz = llvm_type_size(fty)
                            foff >= gep_byte_off && foff + fsz <= gep_byte_off + load_size
                        end

                        isempty(selected) && continue

                        # A field the load covers only in part has no whole-field join.
                        # A gap between the selected fields is padding, whose bytes have
                        # no value: `{ float, i8 }` is copied as one `i64`, and leaving
                        # that load to the emitter lost the `i8` or failed validation.
                        overlapping = count(all_fields) do (_, fty, foff)
                            foff < gep_byte_off + load_size && foff + llvm_type_size(fty) > gep_byte_off
                        end
                        overlapping == length(selected) || continue

                        # Verify all fields are standard sizes
                        all(f -> llvm_type_size(f[2]) in (1, 2, 4, 8), selected) || continue

                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            combined = nothing

                            for (gep_indices, field_ty, field_offset) in selected
                                field_bits = llvm_type_size(field_ty) * 8
                                bit_offset = (field_offset - gep_byte_off) * 8

                                # GEP from alloca base to this field
                                idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                                for idx in gep_indices
                                    push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                                end
                                field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")
                                field_val = LLVM.load!(builder, field_ty, field_ptr, "typepun_load")

                                # Bitcast to integer if needed
                                int_val = if field_ty isa LLVM.IntegerType
                                    field_val
                                else
                                    LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                                end

                                # Zero-extend to load width
                                wide_val = if field_bits == load_bits
                                    int_val
                                else
                                    LLVM.zext!(builder, int_val, load_int_ty, "typepun_zext")
                                end

                                # Shift left
                                if bit_offset > 0
                                    shift = LLVM.ConstantInt(load_int_ty, bit_offset)
                                    wide_val = LLVM.shl!(builder, wide_val, shift, "typepun_shl")
                                end

                                combined = combined === nothing ? wide_val :
                                    LLVM.or!(builder, combined, wide_val, "typepun_or")
                            end

                            if combined !== nothing
                                typed_result = is_int_load ? combined :
                                    LLVM.bitcast!(builder, combined, load_ty, "typepun_bcast")
                                LLVM.replace_uses!(inst, typed_result)
                                LLVM.erase!(inst)
                                changed = true
                                break
                            end
                        end

                    elseif load_size < elem_size
                        # Narrower load: load the full field and truncate
                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            replaced = false

                            # A composite pointee is never loaded whole and bitcast: SPIR-V has
                            # no `OpBitcast` from an array or struct, and wider than 64 bits no
                            # integer to cast to either. Assemble only the needed low bytes from
                            # its scalar subfields. A `[2 x i32]` SetKey read as one `i32` (a
                            # field of Hikari's `MediumInterfaceIdx` in its work items) came
                            # through as `load [2 x i32]` + `bitcast to i64` before.
                            if elem_ty isa LLVM.StructType || elem_ty isa LLVM.ArrayType
                                subfields = fields(elem_ty)
                                selected = filter(subfields) do (_, fty, foff)
                                    fsz = llvm_type_size(fty)
                                    foff >= 0 && foff + fsz <= load_size
                                end
                                if !isempty(selected) &&
                                   all(f -> llvm_type_size(f[2]) in (1, 2, 4, 8), selected)
                                    combined = nothing
                                    for (gep_indices, field_ty, field_offset) in selected
                                        field_bits = llvm_type_size(field_ty) * 8
                                        bit_offset = field_offset * 8

                                        idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                                        for idx in gep_indices
                                            push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                                        end
                                        field_ptr = LLVM.gep!(builder, elem_ty, ptr, idx_values, "typepun_gep")
                                        field_val = LLVM.load!(builder, field_ty, field_ptr, "typepun_load")

                                        int_val = if field_ty isa LLVM.IntegerType
                                            field_val
                                        else
                                            LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                                        end
                                        wide_val = field_bits == load_bits ? int_val :
                                            LLVM.zext!(builder, int_val, load_int_ty, "typepun_zext")
                                        if bit_offset > 0
                                            shift = LLVM.ConstantInt(load_int_ty, bit_offset)
                                            wide_val = LLVM.shl!(builder, wide_val, shift, "typepun_shl")
                                        end
                                        combined = combined === nothing ? wide_val :
                                            LLVM.or!(builder, combined, wide_val, "typepun_or")
                                    end

                                    if combined !== nothing
                                        result = is_int_load ? combined :
                                            LLVM.bitcast!(builder, combined, load_ty, "typepun_bcast")
                                        LLVM.replace_uses!(inst, result)
                                        LLVM.erase!(inst)
                                        changed = true
                                        replaced = true
                                    end
                                end
                            end

                            if !replaced
                                field_bits = elem_size * 8
                                if field_bits <= 64
                                    field_val = LLVM.load!(builder, elem_ty, ptr, "typepun_load")
                                    int_val = if elem_ty isa LLVM.IntegerType
                                        field_val
                                    else
                                        LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                                    end

                                    result_i = LLVM.trunc!(builder, int_val, load_int_ty, "typepun_trunc")
                                    result = is_int_load ? result_i :
                                        LLVM.bitcast!(builder, result_i, load_ty, "typepun_bcast")

                                    LLVM.replace_uses!(inst, result)
                                    LLVM.erase!(inst)
                                    changed = true
                                    replaced = true
                                end
                            end

                            replaced && break
                        end
                    end

                    @label next_inst
                    changed && break
                end
                changed && break
            end
        end
    end

    # Second pass: decompose type-punning STORES through GEPs into struct allocas
    # Pattern: store i64 %packed, ptr %gep_to_float_field
    for fn in mod.functions
        isempty(fn.blocks) && continue
        examined = Set{LLVM.API.LLVMValueRef}()
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.StoreInst || continue
                    inst.ref in examined && continue
                    push!(examined, inst.ref)

                    store_val = inst.operands[1]
                    store_ty = store_val.value_type
                    store_ty isa LLVM.IntegerType || continue

                    ptr = inst.operands[2]
                    ptr isa LLVM.GetElementPtrInst || continue

                    alloca = trace_to_alloca(ptr)
                    alloca === nothing && continue
                    # The field offset is relative to the alloca. A constant
                    # final GEP can still have a dynamically indexed base.
                    gep_chain_has_dynamic_indices(ptr) && continue

                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))

                    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
                    ops = ptr.operands
                    indices = Int[]
                    for i in 2:length(ops)
                        op = ops[i]
                        idx = resolve_const_gep_index(op)
                        idx === nothing && @goto next_store
                        push!(indices, idx)
                    end

                    elem_ty, gep_byte_off = gep_element_type_and_offset(src_ty, indices, dl)
                    elem_ty === nothing && continue

                    elem_size = llvm_type_size(elem_ty)
                    store_size = div(store_ty.width, 8)

                    # Handle byte-GEP stores (gep i8, ptr %struct_alloca, <offset>) that
                    # land inside one scalar field: a byte, or a piece of a wider field,
                    # as the upper half of a pointer that a memcpy copies in 4-byte
                    # pieces. A store that covers whole fields is split below.
                    containing = nothing
                    if src_ty isa LLVM.IntegerType && src_ty.width == 8 &&
                       (alloca_ty isa LLVM.StructType || alloca_ty isa LLVM.ArrayType)
                        for (path, fty, foff) in fields(alloca_ty)
                            fsz = llvm_type_size(fty)
                            if gep_byte_off >= foff && gep_byte_off + store_size <= foff + fsz &&
                               (store_size == 1 || store_size < fsz)
                                containing = (path, fty, foff)
                                break
                            end
                        end
                    end
                    if containing !== nothing
                        cpath, cfty, cfoff = containing
                        byte_within_field = gep_byte_off - cfoff

                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                            for idx in cpath
                                push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                            end
                            field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")

                            # Read-modify-write: load field, replace the stored bytes, store back
                            field_val = LLVM.load!(builder, cfty, field_ptr, "typepun_load")
                            field_bits = llvm_type_size(cfty) * 8
                            int_val = if cfty isa LLVM.IntegerType
                                field_val
                            else
                                LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                            end

                            # Create mask and insert the stored bytes
                            byte_val = if store_ty.width < field_bits
                                LLVM.zext!(builder, store_val, LLVM.IntType(field_bits), "typepun_zext")
                            else
                                store_val
                            end
                            if byte_within_field > 0
                                shift = LLVM.ConstantInt(LLVM.IntType(field_bits), byte_within_field * 8)
                                byte_val = LLVM.shl!(builder, byte_val, shift, "typepun_shl")
                            end
                            mask = LLVM.ConstantInt(LLVM.IntType(field_bits),
                                                    keepmask(store_size, byte_within_field))
                            masked = LLVM.and!(builder, int_val, mask, "typepun_mask")
                            merged = LLVM.or!(builder, masked, byte_val, "typepun_merge")

                            result = if cfty isa LLVM.IntegerType
                                merged
                            else
                                LLVM.bitcast!(builder, merged, cfty, "typepun_bcast")
                            end
                            LLVM.store!(builder, result, field_ptr)
                        end
                        LLVM.erase!(inst)
                        changed = true
                        break
                    end

                    elem_size == store_size && continue

                    if store_size > elem_size
                        # Wider store: decompose into per-field stores
                        all_fields = fields(alloca_ty)
                        selected = filter(all_fields) do (path, fty, foff)
                            fsz = llvm_type_size(fty)
                            foff >= gep_byte_off && foff + fsz <= gep_byte_off + store_size
                        end

                        isempty(selected) && continue
                        all(f -> llvm_type_size(f[2]) in (1, 2, 4, 8), selected) || continue

                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))

                            for (gep_indices, field_ty, field_offset) in selected
                                field_bits = llvm_type_size(field_ty) * 8
                                bit_offset = (field_offset - gep_byte_off) * 8

                                # Extract bits for this field
                                extracted = store_val
                                if bit_offset > 0
                                    shift = LLVM.ConstantInt(store_ty, bit_offset)
                                    extracted = LLVM.lshr!(builder, extracted, shift, "typepun_shr")
                                end
                                if field_bits < store_ty.width
                                    extracted = LLVM.trunc!(builder, extracted, LLVM.IntType(field_bits), "typepun_trunc")
                                end

                                # Bitcast to field type if needed
                                field_val = if field_ty isa LLVM.IntegerType
                                    extracted
                                else
                                    LLVM.bitcast!(builder, extracted, field_ty, "typepun_bcast")
                                end

                                # GEP and store
                                idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                                for idx in gep_indices
                                    push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                                end
                                field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")
                                LLVM.store!(builder, field_val, field_ptr)
                            end
                        end
                        LLVM.erase!(inst)
                        changed = true
                        break

                    elseif store_size < elem_size
                        # Narrower store to wider field: find the containing scalar and
                        # do read-modify-write at the scalar level
                        all_fields = fields(alloca_ty)

                        # First check: exact size match (store directly)
                        target_field = nothing
                        for (path, fty, foff) in all_fields
                            fsz = llvm_type_size(fty)
                            if foff == gep_byte_off && fsz == store_size
                                target_field = (path, fty, foff)
                                break
                            end
                        end

                        if target_field !== nothing
                            fpath, fty, _ = target_field
                            LLVM.@dispose builder=LLVM.IRBuilder() begin
                                LLVM.position!(builder, insertion_point(inst))
                                idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                                for idx in fpath
                                    push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                                end
                                field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")
                                val_to_store = if fty isa LLVM.IntegerType || fty == store_ty
                                    store_val
                                else
                                    LLVM.bitcast!(builder, store_val, fty, "typepun_bcast")
                                end
                                LLVM.store!(builder, val_to_store, field_ptr)
                            end
                            LLVM.erase!(inst)
                            changed = true
                            break
                        end

                        # Second check: containing scalar field → read-modify-write
                        containing = nothing
                        for (path, fty, foff) in all_fields
                            fsz = llvm_type_size(fty)
                            if gep_byte_off >= foff && gep_byte_off + store_size <= foff + fsz
                                containing = (path, fty, foff)
                                break
                            end
                        end

                        if containing !== nothing
                            cpath, cfty, cfoff = containing
                            byte_within = gep_byte_off - cfoff
                            field_bits = llvm_type_size(cfty) * 8

                            LLVM.@dispose builder=LLVM.IRBuilder() begin
                                LLVM.position!(builder, insertion_point(inst))
                                # GEP to containing scalar field
                                idx_values = LLVM.Value[LLVM.ConstantInt(LLVM.IntType(32), 0)]
                                for idx in cpath
                                    push!(idx_values, LLVM.ConstantInt(LLVM.IntType(32), idx))
                                end
                                field_ptr = LLVM.gep!(builder, alloca_ty, alloca, idx_values, "typepun_gep")

                                # Load, modify byte, store back
                                field_val = LLVM.load!(builder, cfty, field_ptr, "typepun_load")
                                int_val = if cfty isa LLVM.IntegerType
                                    field_val
                                else
                                    LLVM.bitcast!(builder, field_val, LLVM.IntType(field_bits), "typepun_cast")
                                end

                                # Zext store value and shift into position
                                byte_val = LLVM.zext!(builder, store_val, LLVM.IntType(field_bits), "typepun_zext")
                                if byte_within > 0
                                    shift = LLVM.ConstantInt(LLVM.IntType(field_bits), byte_within * 8)
                                    byte_val = LLVM.shl!(builder, byte_val, shift, "typepun_shl")
                                end

                                # Mask: clear the bytes the store writes
                                mask = LLVM.ConstantInt(LLVM.IntType(field_bits),
                                                        keepmask(store_size, byte_within))
                                masked = LLVM.and!(builder, int_val, mask, "typepun_mask")
                                merged = LLVM.or!(builder, masked, byte_val, "typepun_merge")

                                result = if cfty isa LLVM.IntegerType
                                    merged
                                else
                                    LLVM.bitcast!(builder, merged, cfty, "typepun_bcast")
                                end
                                LLVM.store!(builder, result, field_ptr)
                            end
                            LLVM.erase!(inst)
                            changed = true
                            break
                        end
                    end

                    @label next_store
                    changed && break
                end
                changed && break
            end
        end
    end
end

"""
Flatten a composite LLVM type into a list of (index_path, scalar_type) pairs.
Each index_path is an array of integer indices for GEP.
"""
function flatten_type_to_scalars(ty::LLVM.LLVMType, prefix::Vector{Int}=Int[])
    result = Tuple{Vector{Int}, LLVM.LLVMType}[]

    if ty isa LLVM.StructType
        for (i, field_ty) in enumerate(ty.elements)
            new_prefix = copy(prefix)
            push!(new_prefix, i - 1)
            append!(result, flatten_type_to_scalars(field_ty, new_prefix))
        end
    elseif ty isa LLVM.ArrayType
        elem_ty = ty.element_type
        for i in 0:(ty.length - 1)
            new_prefix = copy(prefix)
            push!(new_prefix, i)
            append!(result, flatten_type_to_scalars(elem_ty, new_prefix))
        end
    else
        # Scalar type (int, float, half, double)
        push!(result, (copy(prefix), ty))
    end

    return result
end

"""
    fix_inttoptr_addrspace!(mod::LLVM.Module)

After SROA eliminates allocas, `inttoptr i64 %bda_val to ptr` instructions
(addrspace 0) appear where BDA pointer fields are loaded directly. These should
be `inttoptr i64 %bda_val to ptr addrspace(1)` for PhysicalStorageBuffer.

This pass finds `inttoptr to ptr` (addrspace 0) that feed into loads/stores/GEPs
and converts them to addrspace 1. A GEP on the converted pointer is rebuilt on it, so
its result is an addrspace(1) pointer too, and so on down a chain of GEPs: an LLVM
GEP's result type follows its base, and a use replaced by a value of another type
leaves the module invalid (a GEP printing an addrspace(1) base and an addrspace(0)
result, which no parser reads back). Loads and stores take the addrspace(1) pointer
as their pointer operand. Other users keep receiving it in their addrspace(0) slot,
which the emitter resolves by tracing pointers to their base.
"""
function fix_inttoptr_addrspace!(mod::LLVM.Module)
    T_i8 = LLVM.Int8Type()
    T_ptr_as1 = LLVM.PointerType(T_i8, 1)

    for fn in mod.functions
        isempty(fn.blocks) && continue

        to_fix = LLVM.Instruction[]
        for bb in fn.blocks, inst in bb.instructions
            inst isa LLVM.IntToPtrInst || continue
            result_ty = inst.value_type
            result_ty isa LLVM.PointerType || continue
            # Only fix addrspace 0 → addrspace 1
            result_ty.addrspace == 0 || continue
            # Only fix if the source is an i64 (BDA value)
            src_ty = inst.operands[1].value_type
            src_ty isa LLVM.IntegerType && src_ty.width == 64 || continue
            # Verify it has memory-access uses (loads, stores, GEPs) — not just control flow
            has_mem_use = false
            for use in inst.uses
                usr = use.user
                if usr isa LLVM.LoadInst || usr isa LLVM.StoreInst || usr isa LLVM.GetElementPtrInst
                    has_mem_use = true
                    break
                end
            end
            has_mem_use || continue
            push!(to_fix, inst)
        end

        for old_inst in to_fix
            src_val = old_inst.operands[1]
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(old_inst))
                new_inst = LLVM.inttoptr!(builder, src_val, T_ptr_as1, "bda_ptr")
                replace_pointer_addrspace!(builder, old_inst, new_inst)
            end
        end
    end
end

"""Replace pointer `old` by `new`, the same address in another address space, and erase
`old`. A GEP whose base is `old` is rebuilt on `new` (same source element type, indices
and inbounds flag), recursively, so every GEP result carries `new`'s address space."""
function replace_pointer_addrspace!(builder, old::LLVM.Instruction, new::LLVM.Value)
    for use in collect(LLVM.uses(old))
        gep = LLVM.user(use)
        gep isa LLVM.GetElementPtrInst && LLVM.operands(gep)[1] == old || continue
        LLVM.position!(builder, insertion_point(gep))
        source = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))
        indices = collect(LLVM.Value, LLVM.operands(gep)[2:end])
        rebuilt = LLVM.gep!(builder, source, new, indices, LLVM.name(gep))
        LLVM.API.LLVMSetIsInBounds(rebuilt, LLVM.API.LLVMIsInBounds(gep))
        replace_pointer_addrspace!(builder, gep, rebuilt)
    end
    LLVM.replace_uses!(old, new)
    LLVM.erase!(old)
end

"""
    fix_gep_alloca_type_mismatches!(mod::LLVM.Module)

Fix GEPs on allocas whose source element type differs from the alloca's allocated type.

After SROA + inlining of the BDA entry wrapper, some GEPs still reference the original
full tuple type through a pointer to a smaller alloca (valid with opaque pointers, invalid
in SPIR-V where types must match). This pass converts such GEPs to byte-offset GEPs
(`gep i8, ptr %alloca, i64 <offset>`) which the `lift_byte_geps_on_allocas!` pass
will then convert to proper typed GEPs using the alloca's actual type.
"""
function fix_gep_alloca_type_mismatches!(mod::LLVM.Module)
    dl = mod.datalayout
    for fn in mod.functions
        isempty(fn.blocks) && continue
        to_replace = Pair{LLVM.GetElementPtrInst, Int64}[]

        for bb in fn.blocks, inst in bb.instructions
            inst isa LLVM.GetElementPtrInst || continue

            # Only fix GEPs that directly use an alloca as the pointer base
            ptr_op = inst.operands[1]
            ptr_op isa LLVM.AllocaInst || continue

            alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(ptr_op))
            gep_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))

            # Skip if types match
            alloca_ty == gep_src_ty && continue

            # Skip if GEP source type is i8 (already a byte-offset GEP)
            gep_src_ty isa LLVM.IntegerType && gep_src_ty.width == 8 && continue

            length(inst.operands) > 1 || continue
            # Only all-constant indices (the common case for struct accesses).
            offset = constant_gep_offset(inst, dl)
            offset === nothing && continue

            push!(to_replace, inst => offset)
        end

        # Replace each GEP with a byte-offset GEP
        for (gep_inst, offset) in to_replace
            ptr_op = gep_inst.operands[1]
            LLVM.@dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, insertion_point(gep_inst))
                i8_ty = LLVM.Int8Type()
                offset_val = LLVM.ConstantInt(LLVM.Int64Type(), offset)
                new_gep = LLVM.inbounds_gep!(builder, i8_ty, ptr_op, [offset_val])
                LLVM.replace_uses!(gep_inst, new_gep)
                LLVM.erase!(gep_inst)
            end
        end
    end
end

"""
    convert_typepunned_geps_to_byte_geps!(mod::LLVM.Module)

Convert typed GEPs on array allocas where the GEP source element type differs from
the alloca element type into equivalent byte-offset GEPs.

Pattern (MVector{16,UInt32} stored as [8 x i64], accessed via i32-typed GEPs):
    %alloca = alloca [8 x i64]
    %10 = getelementptr i32, ptr %alloca, i64 %dynamic
    %gep = getelementptr i32, ptr %10, i64 -1
    %val = load i32, ptr %gep

After conversion:
    %10_byte = getelementptr i8, ptr %alloca, i64 (%dynamic * 4)
    %gep_byte = getelementptr i8, ptr %10_byte, i64 -4
    %val = load i32, ptr %gep_byte

The resulting byte-offset GEPs are then handled by `lower_byte_gep_chain_on_allocas!`
which applies the correct shift/mask extraction for sub-element access.
"""
function convert_typepunned_geps_to_byte_geps!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.GetElementPtrInst || continue

                    # Only single-index GEPs
                    ops = inst.operands
                    length(ops) == 2 || continue

                    src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                    # Skip if already a byte GEP
                    src_ty isa LLVM.IntegerType && src_ty.width == 8 && continue

                    src_size = llvm_type_size(src_ty)
                    src_size > 0 || continue

                    # Trace back through GEP chain to find the alloca
                    base = ops[1]
                    while base isa LLVM.GetElementPtrInst
                        base = base.operands[1]
                    end
                    base isa LLVM.AllocaInst || continue

                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(base))

                    # Only process composite alloca types where the GEP source type
                    # differs from the alloca's element type (type-punned access)
                    if alloca_ty isa LLVM.ArrayType
                        alloca_elem_ty = alloca_ty.element_type
                        elem_size = llvm_type_size(alloca_elem_ty)
                        elem_size > 0 || continue
                        # Only convert when the access is not the element type
                        # itself. Narrower is the usual case; EQUAL width and a
                        # different type is a pure pun — `<4 x half>` indexing an
                        # `[N x i64]` — and it needs the same treatment, because
                        # the typed GEP is just as unlowerable at equal width as
                        # at a narrower one.
                        src_size <= elem_size || continue
                        (src_size < elem_size || src_ty != alloca_elem_ty) || continue
                    elseif alloca_ty isa LLVM.StructType
                        # Struct alloca: GEP treats struct as flat array of src_ty.
                        # Convert to byte GEP so downstream passes can decompose properly.
                        alloca_size = llvm_type_size(alloca_ty)
                        alloca_size > 0 || continue
                        src_ty != alloca_ty || continue
                    else
                        continue
                    end

                    # Convert: gep T, ptr %base, i64 %idx → gep i8, ptr %base, i64 (%idx * sizeof(T))
                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))
                        idx = ops[2]
                        i64 = LLVM.Int64Type()
                        i8 = LLVM.Int8Type()
                        if idx.value_type != i64
                            idx = LLVM.sext!(builder, idx, i64, "tpgep_sext")
                        end
                        byte_off = if idx isa LLVM.ConstantInt
                            LLVM.ConstantInt(i64, convert(Int64, idx) * src_size)
                        else
                            scale = LLVM.ConstantInt(i64, src_size)
                            LLVM.mul!(builder, idx, scale, "tpgep_mul")
                        end
                        new_gep = LLVM.gep!(builder, i8, ops[1], [byte_off], "tpgep_byte")
                        LLVM.replace_uses!(inst, new_gep)
                        LLVM.erase!(inst)
                    end
                    changed = true
                    break  # restart iteration
                end
                changed && break
            end
        end
    end
end

"""
    lower_byte_gep_chain_on_allocas!(mod::LLVM.Module)

Lower chained byte-offset GEPs on array allocas where the access type (from store/load)
doesn't match the alloca element type.

Pattern (from MArray 1-based indexing, after InstCombine splits the offset):
    %alloca = alloca [16 x i64]
    %gep1 = getelementptr i8, ptr %alloca, i64 %dynamic   ; e.g., idx * 4
    %gep2 = getelementptr i8, ptr %gep1, i64 -4           ; 1-based adjustment
    store i32 %val, ptr %gep2                              ; i32 into i64 alloca!

Also handles the single GEP case:
    %gep = getelementptr i8, ptr %alloca, i64 %dynamic
    store/load i32, ptr %gep

These are lowered to proper element-level access with shift/mask via
`emit_element_rmw_access!`:
    total_byte_off = gep1_offset + gep2_offset
    elem_idx = total_byte_off >> log2(sizeof(alloca_elem))
    inner = total_byte_off & (sizeof(alloca_elem) - 1)
    → GEP [N x i64], ptr %alloca, 0, elem_idx → load/shift/mask/store
"""
function lower_byte_gep_chain_on_allocas!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            to_erase = LLVM.Instruction[]
            for bb in fn.blocks
                for inst in bb.instructions
                    # Look for store/load instructions
                    if inst isa LLVM.StoreInst
                        ptr = inst.operands[2]
                        store_val = inst.operands[1]
                        access_ty = store_val.value_type
                        mode = :store
                    elseif inst isa LLVM.LoadInst
                        ptr = inst.operands[1]
                        access_ty = inst.value_type
                        mode = :load
                        store_val = nothing
                    else
                        continue
                    end

                    # Check if ptr is a byte-offset GEP chain from an alloca
                    ptr isa LLVM.GetElementPtrInst || continue
                    ptr_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr))
                    ptr_src_ty isa LLVM.IntegerType && ptr_src_ty.width == 8 || continue

                    # Collect byte offsets from GEP chain
                    gep_chain = LLVM.GetElementPtrInst[ptr]
                    current = ptr.operands[1]
                    while current isa LLVM.GetElementPtrInst
                        cur_src = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(current))
                        cur_src isa LLVM.IntegerType && cur_src.width == 8 || break
                        length(current.operands) == 2 || break
                        pushfirst!(gep_chain, current)
                        current = current.operands[1]
                    end

                    # current must be an alloca with an array type
                    current isa LLVM.AllocaInst || continue
                    alloca = current
                    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
                    alloca_ty isa LLVM.ArrayType || continue
                    alloca_elem_ty = alloca_ty.element_type
                    alloca_elem_ty isa LLVM.IntegerType || continue

                    # Access type must not be wider than the alloca element, and
                    # must not BE it: at equal width the read-modify-write below
                    # degenerates to a bitcast, which is exactly right for a pun
                    # like `<4 x half>` in an `i64` slot.
                    access_size = llvm_type_size(access_ty)
                    elem_size = llvm_type_size(alloca_elem_ty)
                    (access_size > 0 && elem_size > 0 && access_size <= elem_size) || continue
                    (access_size < elem_size || access_ty != alloca_elem_ty) || continue
                    # elem_size must be power of 2 for shift/mask
                    (elem_size & (elem_size - 1)) == 0 || continue

                    # Sum all byte offsets in the chain
                    # Must have at least one dynamic (non-constant) offset to trigger this pass
                    # (constant-only chains are handled by lift_byte_geps_on_allocas!)
                    has_dynamic = false
                    for gep in gep_chain
                        gep_ops = gep.operands
                        if !(gep_ops[2] isa LLVM.ConstantInt)
                            has_dynamic = true
                            break
                        end
                    end
                    has_dynamic || continue

                    # Build total byte offset expression
                    i64 = LLVM.Int64Type()
                    LLVM.@dispose builder=LLVM.IRBuilder() begin
                        LLVM.position!(builder, insertion_point(inst))

                        total_off = nothing
                        for gep in gep_chain
                            gep_ops = gep.operands
                            off = gep_ops[2]
                            # Ensure i64
                            if off.value_type != i64
                                off = LLVM.sext!(builder, off, i64, "bgc_sext")
                            end
                            if total_off === nothing
                                total_off = off
                            else
                                total_off = LLVM.add!(builder, total_off, off, "bgc_add")
                            end
                        end

                        emit_element_rmw_access!(builder, alloca, alloca_ty, alloca_elem_ty,
                                                  elem_size, total_off, store_val, inst, mode, to_erase)
                    end
                    changed = true
                end
            end
            for inst in to_erase
                LLVM.erase!(inst)
            end
            # Clean up dead GEPs
            if changed
                for bb in fn.blocks
                    dead = LLVM.Instruction[]
                    for inst in bb.instructions
                        inst isa LLVM.GetElementPtrInst || continue
                        isempty(inst.uses) || continue
                        push!(dead, inst)
                    end
                    for inst in dead
                        LLVM.erase!(inst)
                    end
                end
            end
        end
    end
end

"""
    lower_phi_typepunned_loads!(mod::LLVM.Module)

Lower loads of smaller types through PHI chains that originate from byte-offset GEPs
on array allocas with larger element types.

Pattern (MVector{32,UInt32} stored as [16 x i64], accessed via byte-offset GEPs):

    %gep1 = getelementptr i8, ptr %alloca_[16 x i64], i64 %dynamic
    %gep2 = getelementptr i8, ptr %gep1, i64 -4
    ; ... flows through PHI chain (from StructurizeCFG Flow blocks) ...
    %phi = phi ptr [ %gep2, %bb1 ], [ undef, %bb2 ]
    %val = load i32, ptr %phi

The emitter can't handle this: it divides each GEP's offset by elem_size independently
((-4)/8 = 0, losing the offset), and OpBitcast always reads the lower 32 bits.

Fix: "lift" the load to each leaf GEP site using shift/mask extraction, create parallel
i32 PHI chains, and replace the original load with the final i32 PHI value.
"""
function lower_phi_typepunned_loads!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.LoadInst || continue
                    ptr = inst.operands[1]
                    ptr isa LLVM.PHIInst || continue

                    access_ty = inst.value_type
                    access_size = llvm_type_size(access_ty)
                    access_size > 0 || continue

                    # Trace PHI chain to verify all leaves are byte-GEPs on same alloca
                    alloca_info = trace_phi_chain_to_alloca(ptr)
                    alloca_info === nothing && continue
                    alloca, alloca_ty, elem_ty, elem_size = alloca_info

                    access_size < elem_size || continue
                    (elem_size & (elem_size - 1)) == 0 || continue  # power of 2

                    # Create parallel value PHI chain
                    phi_map = Dict{LLVM.PHIInst, LLVM.Value}()
                    new_val = create_value_phi_chain!(
                        ptr, alloca, alloca_ty, elem_ty, elem_size, access_ty, phi_map)
                    new_val === nothing && continue

                    LLVM.replace_uses!(inst, new_val)
                    LLVM.erase!(inst)
                    changed = true
                    break
                end
                changed && break
            end
        end
    end
end

"""
Trace a PHI chain to find whether all non-undef leaf values are byte-offset GEP chains
on the same [N x integer] array alloca. Returns (alloca, alloca_ty, elem_ty, elem_size)
or nothing if not eligible.
"""
function trace_phi_chain_to_alloca(phi::LLVM.PHIInst,
                                     visited::Set{LLVM.Value}=Set{LLVM.Value}())
    phi in visited && return nothing  # cycle
    push!(visited, phi)

    alloca = nothing
    for (val, _) in phi.incoming
        if val isa LLVM.UndefValue
            continue
        elseif val isa LLVM.PHIInst
            sub = trace_phi_chain_to_alloca(val, visited)
            sub === nothing && return nothing
            if alloca === nothing
                alloca = sub[1]
            elseif alloca !== sub[1]
                return nothing  # different allocas
            end
        elseif val isa LLVM.GetElementPtrInst
            gep_alloca = trace_gep_chain_to_array_alloca(val)
            gep_alloca === nothing && return nothing
            if alloca === nothing
                alloca = gep_alloca
            elseif alloca !== gep_alloca
                return nothing
            end
        else
            return nothing  # unknown value type
        end
    end

    alloca === nothing && return nothing

    alloca_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
    alloca_ty isa LLVM.ArrayType || return nothing
    elem_ty = alloca_ty.element_type
    elem_ty isa LLVM.IntegerType || return nothing
    elem_size = llvm_type_size(elem_ty)
    elem_size > 0 || return nothing

    return (alloca, alloca_ty, elem_ty, elem_size)
end

"""
Trace a byte-offset GEP chain (all i8 source type) back to an alloca.
Returns the alloca or nothing.
"""
function trace_gep_chain_to_array_alloca(val::LLVM.Value)
    current = val
    while current isa LLVM.GetElementPtrInst
        src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(current))
        src_ty isa LLVM.IntegerType && src_ty.width == 8 || return nothing
        length(current.operands) == 2 || return nothing
        current = current.operands[1]
    end
    current isa LLVM.AllocaInst || return nothing
    return current
end

"""
Recursively create a parallel value-typed PHI chain for a pointer PHI chain.
At each leaf GEP, inserts shift/mask extraction code. Returns the new value
(a PHI or extracted i32) or nothing on failure.
"""
function create_value_phi_chain!(phi::LLVM.PHIInst, alloca, alloca_ty,
                                   elem_ty, elem_size, access_ty,
                                   phi_map::Dict{LLVM.PHIInst, LLVM.Value})
    haskey(phi_map, phi) && return phi_map[phi]

    phi_bb = phi.parent
    i64 = LLVM.Int64Type()

    # Create new PHI of access_ty positioned after existing PHIs
    first_non_phi = nothing
    for inst in phi_bb.instructions
        if !(inst isa LLVM.PHIInst)
            first_non_phi = inst
            break
        end
    end

    new_phi = LLVM.@dispose builder=LLVM.IRBuilder() begin
        if first_non_phi !== nothing
            LLVM.position!(builder, insertion_point(first_non_phi))
        else
            LLVM.position!(builder, insertion_point(phi_bb))
        end
        LLVM.phi!(builder, access_ty, "phi_extract")
    end
    phi_map[phi] = new_phi  # register before recursion (handles cycles)

    # Process incoming values
    for (val, bb) in phi.incoming
        if val isa LLVM.UndefValue
            push!(new_phi.incoming, (LLVM.UndefValue(access_ty), bb))
        elseif val isa LLVM.PHIInst
            sub_val = create_value_phi_chain!(val, alloca, alloca_ty,
                                                elem_ty, elem_size, access_ty, phi_map)
            sub_val === nothing && return nothing
            push!(new_phi.incoming, (sub_val, bb))
        elseif val isa LLVM.GetElementPtrInst
            extracted = emit_gep_chain_extract!(val, alloca, alloca_ty,
                                                  elem_ty, elem_size, access_ty)
            extracted === nothing && return nothing
            push!(new_phi.incoming, (extracted, bb))
        else
            return nothing
        end
    end

    return new_phi
end

"""
At a leaf byte-offset GEP site, emit shift/mask extraction code to read a smaller
type from a larger array element. Inserts code before the block's terminator.
Returns the extracted value (e.g., i32 from i64 element).
"""
function emit_gep_chain_extract!(gep_end::LLVM.GetElementPtrInst, alloca, alloca_ty,
                                    elem_ty, elem_size, access_ty)
    i64 = LLVM.Int64Type()

    # Collect byte offsets from GEP chain
    gep_chain = LLVM.GetElementPtrInst[gep_end]
    current = gep_end.operands[1]
    while current isa LLVM.GetElementPtrInst
        src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(current))
        src_ty isa LLVM.IntegerType && src_ty.width == 8 || break
        length(current.operands) == 2 || break
        pushfirst!(gep_chain, current)
        current = current.operands[1]
    end
    current === alloca || return nothing

    # Insert extraction before the terminator of the GEP's block
    gep_bb = gep_end.parent
    term = gep_bb.terminator

    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(term))

        # Sum byte offsets from the GEP chain
        total_off = nothing
        for gep in gep_chain
            gep_ops = gep.operands
            off = gep_ops[2]
            if off.value_type != i64
                off = LLVM.sext!(builder, off, i64, "phi_bgc_sext")
            end
            if total_off === nothing
                total_off = off
            else
                total_off = LLVM.add!(builder, total_off, off, "phi_bgc_add")
            end
        end

        # elem_idx = total_off >> log2(elem_size)
        elem_shift = Int(log2(elem_size))
        elem_idx = LLVM.ashr!(builder, total_off, LLVM.ConstantInt(i64, elem_shift), "phi_eidx")

        # inner = total_off & (elem_size - 1)
        inner = LLVM.and!(builder, total_off, LLVM.ConstantInt(i64, elem_size - 1), "phi_inner")

        # shift_bits = inner * 8
        shift_bits = LLVM.shl!(builder, inner, LLVM.ConstantInt(i64, 3), "phi_shift")

        # GEP to the array element
        typed_gep = LLVM.gep!(builder, alloca_ty, alloca,
                              [LLVM.ConstantInt(i64, 0), elem_idx], "phi_gep")

        # Load full element
        full = LLVM.load!(builder, elem_ty, typed_gep, "phi_full")

        # Shift right by sub-element bit offset
        shift_in_elem = LLVM.trunc!(builder, shift_bits, elem_ty, "phi_shift_t")
        shifted = LLVM.lshr!(builder, full, shift_in_elem, "phi_shr")

        # Truncate to target type
        result = LLVM.trunc!(builder, shifted, access_ty, "phi_trunc")

        return result
    end
end

"""
    lower_phi_select_function_ptrs!(mod::LLVM.Module)

Lower `phi`/`select` of Function-storage (addrspace 0) pointers to value-level.

Pattern (from a conditional swap of small allocas, e.g. GPUArrays'
`findfirstlast_reduction`):

    %a1 = alloca i8
    %a2 = alloca i8
    %a3 = alloca i8
    ...
    %sel  = select i1 %cond, ptr %a3, ptr %a2
    %phi  = phi ptr [%sel, %bb_sel], [%a1, %bb_other]
    %val  = load i8, ptr %phi

LLVM's SROA can't promote allocas whose addresses flow through `phi ptr`/
`select ptr`, so they survive into SPIR-V emission as `OpPhi`/`OpSelect`
results of `_ptr_Function_*`.  Both Mesa drivers (RADV ACO and lavapipe)
abort during compute pipeline creation: their `nir_lower_vars_to_ssa` pass
leaves an `@store_deref` intrinsic that the backend instruction selector
has no lowering for ("Unimplemented intrinsic instr: @store_deref").

This pass rewrites:

    %val  = load Ty, ptr (phi/select of Function-storage allocas)

into a parallel value-level mirror — `phi`/`select` over `Ty` values.
Select trees read their leaves at the original load, preserving intervening
writes. Phi chains read in the appropriate predecessors only when no write
is crossed. The original load is replaced and erased, along with unused
pointer choices. A constant offset after the pointer choice, such as a field
access on the chosen tuple, applies to each leaf before loading.

Limitations / preconditions enforced before transforming:

* All leaves of the phi/select chain must be `LLVM.AllocaInst` in
  addrspace 0 (Function storage), or GEPs straight off one, which are
  loaded with their indices clamped into the alloca (`alloca_gep_bounds`).
  Leaves of other kinds (parameters, BDA pointers) are out of scope and
  skipped.
* The alloca's allocated type must equal `access_ty` — we don't
  decompose larger types here (that's `lower_phi_typepunned_loads!`'s
  job for byte-pun chains).
* `undef` and `poison` pointer inputs to a phi become `undef` inputs to
  the value mirror because dereferencing either pointer is undefined.

Runs after SROA + the byte-pun phi lowering: at that point SROA has
already promoted everything it can, so the only remaining
`phi`/`select` on Function allocas are the ones the standard SSA passes
cannot handle.
"""
function lower_phi_select_function_ptrs!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            for bb in fn.blocks
                for inst in bb.instructions
                    inst isa LLVM.LoadInst || continue
                    (LLVM.volatile(inst) || LLVM.isatomic(inst)) && continue
                    address = inst.operands[1]
                    ptr, displacement = address, 0
                    if address isa LLVM.GetElementPtrInst
                        ptr = address.operands[1]
                        ptr isa Union{LLVM.PHIInst, LLVM.SelectInst} || continue
                        offset, dynamic = analyze_gep_offset(address, mod.datalayout)
                        (offset === nothing || !isempty(dynamic)) && continue
                        displacement = offset
                    end
                    ptr isa Union{LLVM.PHIInst, LLVM.SelectInst} || continue
                    ptr_ty = ptr.value_type
                    ptr_ty isa LLVM.PointerType || continue
                    ptr_ty.addrspace == 0 || continue

                    access_ty = inst.value_type

                    # Verify ALL leaves of the chain are Function-storage allocas
                    # with the matching allocated type.  Bail otherwise — handling
                    # a partial chain would create a half-promoted load.
                    if !validate_function_alloca_chain(ptr, access_ty, displacement, Set{LLVM.Value}())
                        continue
                    end

                    cache = Dict{LLVM.Value, LLVM.Value}()
                    at_load = function_ptr_select_tree(ptr, Set{LLVM.Value}())
                    new_val = if at_load
                        # Every operand of a select tree dominates this load.
                        # Read here, after any intervening stores, then select
                        # values. Only phi chains need predecessor-local reads.
                        LLVM.@dispose builder=LLVM.IRBuilder() begin
                            LLVM.position!(builder, insertion_point(inst))
                            build_function_ptr_select_mirror!(builder, ptr, access_ty, displacement, cache)
                        end
                    elseif function_ptr_mirror_safe(ptr, inst, Set{Tuple{LLVM.Value,LLVM.Value}}())
                        build_function_ptr_value_mirror!(ptr, access_ty, displacement, cache)
                    elseif ptr isa LLVM.PHIInst
                        load_from_private_phi!(inst, ptr, displacement)
                    end
                    new_val === nothing && continue

                    LLVM.replace_uses!(inst, new_val)
                    LLVM.erase!(inst)
                    address !== ptr && isempty(address.uses) && LLVM.erase!(address)
                    # Sweep the dead pointer-phi/select chain.  Without this the
                    # SPIR-V emitter still produces `OpPhi`/`OpSelect` over them
                    # (now unconstrained by any consuming load), and a chain
                    # spanning differently-typed allocas yields invalid SPIR-V
                    # ("OpPhi's result type does not match incoming value type").
                    erase_dead_ptr_chain!(ptr)
                    changed = true
                    break
                end
                changed && break
            end
        end
    end
end

"""Select the contents of entry-block allocas at the load, after intervening writes."""
function load_from_private_phi!(load::LLVM.LoadInst, ptr::LLVM.PHIInst, displacement::Int)
    entry = first(ptr.parent.parent.blocks)
    incoming = collect(ptr.incoming)
    all(incoming) do (value, _)
        value isa LLVM.AllocaInst && value.parent == entry
    end || return nothing
    ty = load.value_type
    selector_type = LLVM.Int32Type()
    LLVM.@dispose builder=LLVM.IRBuilder() begin
        LLVM.position!(builder, insertion_point(ptr))
        selector = LLVM.phi!(builder, selector_type, "private_selector")
        append!(selector.incoming, [(LLVM.ConstantInt(selector_type, i), block)
                                     for (i, (_, block)) in enumerate(incoming)])
        LLVM.position!(builder, insertion_point(load))
        value = load_function_leaf!(builder, first(incoming)[1], ty, displacement)
        for (i, (source, _)) in enumerate(incoming)
            i == 1 && continue
            current = load_function_leaf!(builder, source, ty, displacement)
            selected = LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, selector, LLVM.ConstantInt(selector_type, i))
            value = LLVM.select!(builder, selected, current, value, "private_value")
        end
        return value
    end
end

function function_ptr_select_tree(ptr::LLVM.Value, visited::Set{LLVM.Value})
    ptr in visited && return true
    push!(visited, ptr)
    ptr isa Union{LLVM.AllocaInst,LLVM.GetElementPtrInst} && return true
    ptr isa LLVM.SelectInst || return false
    return all(function_ptr_select_tree(value, visited) for value in ptr.operands[2:3])
end

function build_function_ptr_select_mirror!(builder::LLVM.IRBuilder, ptr::LLVM.Value,
                                          access_ty::LLVM.LLVMType, displacement::Int,
                                          cache::Dict{LLVM.Value,LLVM.Value})
    haskey(cache, ptr) && return cache[ptr]
    value = if ptr isa LLVM.SelectInst
        cond, left, right = ptr.operands
        a = build_function_ptr_select_mirror!(builder, left, access_ty, displacement, cache)
        b = build_function_ptr_select_mirror!(builder, right, access_ty, displacement, cache)
        LLVM.select!(builder, cond, a, b, "vmirror_sel")
    else
        load_function_leaf!(builder, ptr, access_ty, displacement)
    end
    cache[ptr] = value
    return value
end

# A value mirror reads at the pointer choice, before the original load. Never
# move that read across a write, including a call that may modify a leaf. Check
# every nested choice up to the point where its mirrored value would be used.
function function_ptr_mirror_safe(ptr::LLVM.Value, endpoint::LLVM.Instruction,
                                  visited::Set{Tuple{LLVM.Value,LLVM.Value}})
    ptr isa Union{LLVM.PHIInst,LLVM.SelectInst} || return true
    edge = (ptr, endpoint)
    edge in visited && return true
    push!(visited, edge)
    instruction = LLVM.next(ptr)
    blocks = Set{LLVM.BasicBlock}([ptr.parent])
    while instruction != endpoint
        instruction === nothing && return false
        LLVM.may_write_to_memory(instruction) && return false
        if instruction == instruction.parent.terminator
            # StructurizeCFG can put the consuming load in a successor block,
            # possibly behind a guard. Private reads may be speculated onto
            # that guard's unused edge, but the read block must not be entered
            # again without recomputing this pointer choice.
            successors = instruction.successors
            block = if length(successors) == 1
                only(successors)
            elseif endpoint.parent in successors
                endpoint.parent
            else
                return false
            end
            count(pred -> block in pred.terminator.successors, block.parent.blocks) == 1 || return false
            block in blocks && return false
            push!(blocks, block)
            instruction = first(block.instructions)
        else
            instruction = LLVM.next(instruction)
        end
    end
    if ptr isa LLVM.PHIInst
        return all(function_ptr_mirror_safe(value, predecessor.terminator, visited)
                   for (value, predecessor) in ptr.incoming)
    end
    return all(function_ptr_mirror_safe(value, ptr, visited) for value in ptr.operands[2:3])
end

"""
Erase a now-dead pointer phi/select chain, recursively visiting operands
that themselves become dead as parent uses are removed.  Allocas at the
leaves are intentionally left in place — other code paths (the LLVM IR
before our rewrite still had stores into them) may legitimately keep
them live, and a subsequent DCE/SROA cleanup pass owns deciding whether
those allocas can go away.
"""
function erase_dead_ptr_chain!(val::LLVM.Value, erased::Set{LLVM.Value}=Set{LLVM.Value}())
    # A shared descendant can be reached again after an earlier branch erased
    # it. Check its identity before accessing the freed LLVM instruction.
    val in erased && return
    val isa LLVM.Instruction || return
    val isa LLVM.AllocaInst && return   # leaves stay
    isempty(val.uses) || return  # still used elsewhere
    # Snapshot operands before erasing so we don't traverse a freed list.
    children = LLVM.Value[]
    if val isa LLVM.PHIInst
        for (v, _) in val.incoming
            push!(children, v)
        end
    elseif val isa LLVM.SelectInst
        ops = val.operands
        push!(children, ops[2])
        push!(children, ops[3])
    end
    push!(erased, val)
    LLVM.erase!(val)
    for child in children
        erase_dead_ptr_chain!(child, erased)
    end
end

"""
Recursively verify that every leaf of a phi/select pointer chain is an
addrspace-0 alloca whose allocated type equals `access_ty`.  Cycles are
tolerated (SSA forbids them in practice but the trace is defensive).
"""
function validate_function_alloca_chain(val::LLVM.Value, access_ty::LLVM.LLVMType, displacement::Int,
                                          visited::Set{LLVM.Value})
    val in visited && return true
    push!(visited, val)

    if val isa LLVM.AllocaInst
        # Function storage check (defense in depth — the alloca itself is the
        # ground truth for its address space).
        ptr_ty = val.value_type
        ptr_ty isa LLVM.PointerType || return false
        ptr_ty.addrspace == 0 || return false
        # We trust the type-pun semantics that the original `load access_ty,
        # ptr %phi/select` already implied: each leaf alloca holds bytes
        # compatible with `access_ty` at the requested offset. Verify that the
        # alloca is large enough to hold the access — otherwise the original
        # load was out-of-bounds and the IR was already broken.
        dl = val.parent.parent.parent.datalayout
        allocated_ty = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(val))
        room = Int(LLVM.API.LLVMABISizeOfType(dl, allocated_ty)) -
               Int(LLVM.API.LLVMABISizeOfType(dl, access_ty))
        return 0 <= displacement <= room
    elseif val isa LLVM.PHIInst
        for (v, _) in val.incoming
            v isa Union{LLVM.UndefValue, LLVM.PoisonValue} && continue
            validate_function_alloca_chain(v, access_ty, displacement, visited) || return false
        end
        return true
    elseif val isa LLVM.SelectInst
        ops = val.operands
        validate_function_alloca_chain(ops[2], access_ty, displacement, visited) || return false
        validate_function_alloca_chain(ops[3], access_ty, displacement, visited) || return false
        return true
    elseif val isa LLVM.GetElementPtrInst
        # An element of an alloca, read where it is: see `alloca_gep_bounds`.
        return alloca_gep_bounds(val, access_ty) !== nothing
    else
        # Anything else (parameter, BDA pointer, constant) — out of scope
        return false
    end
end

"""
    alloca_gep_bounds(gep, access_ty) -> Union{Nothing, NamedTuple}

The byte offset and largest valid offset for an access of `access_ty` in an
addrspace-0 alloca. Bounds belong to the allocation, not the temporary GEP
source type: SROA can index a one-element view over a larger allocation.

The value mirror loads at EVERY leaf of a phi/select chain, not only at the one the
condition picks, and the leaves it does not pick may hold an index out of bounds: a
select between two element pointers stands for "read this one or that one", and the
index of the one not read is whatever it is. Hikari's node interpreter reads an input
as `o == NO_SLOT ? ins.k[i] : stack[o]`, which LLVM makes one load of a select between
`ins.k[i]` and `stack[o]`, and at `o == NO_SLOT` the stack element is at byte -4.
Clamped to these bounds the load stays inside its alloca and its value is discarded;
the leaf that is picked is in bounds already, and the clamp leaves it as it is.
"""
function alloca_gep_bounds(gep::LLVM.Value, access_ty::LLVM.LLVMType)
    gep isa LLVM.GetElementPtrInst || return nothing
    alloca = gep.operands[1]
    alloca isa LLVM.AllocaInst || return nothing
    alloca.value_type.addrspace == 0 || return nothing
    count = alloca.operands[1]
    count isa LLVM.ConstantInt || return nothing
    dl = gep.parent.parent.parent.datalayout
    allocated = LLVM.LLVMType(LLVM.API.LLVMGetAllocatedType(alloca))
    room = Int(LLVM.API.LLVMABISizeOfType(dl, allocated)) * convert(Int, count) -
           Int(LLVM.API.LLVMABISizeOfType(dl, access_ty))
    room >= 0 || return nothing
    offset, dynamic = analyze_gep_offset(gep, dl)
    offset === nothing && return nothing
    return (; offset, dynamic, room)
end

"""
    clamped_alloca_gep!(builder, gep, access_ty) -> LLVM.Value

Rebuild `gep` with its complete byte offset clamped to the allocation. Clamping
individual indices can change valid addresses or leave a multi-index access
past the end; the access width and every index contribute to the bound.
"""
function clamped_alloca_gep!(builder::LLVM.IRBuilder, gep::LLVM.GetElementPtrInst,
                             access_ty::LLVM.LLVMType, displacement::Int)
    bounds = alloca_gep_bounds(gep, access_ty)
    i64 = LLVM.Int64Type()
    offset = LLVM.ConstantInt(i64, bounds.offset + displacement)
    for (index, stride) in bounds.dynamic
        width = LLVM.API.LLVMGetIntTypeWidth(index.value_type)
        wide = width == 64 ? index : width < 64 ? LLVM.sext!(builder, index, i64) : LLVM.trunc!(builder, index, i64)
        term = LLVM.mul!(builder, wide, LLVM.ConstantInt(i64, stride))
        offset = LLVM.add!(builder, offset, term, "private_byte_offset")
    end
    zero, hi = LLVM.ConstantInt(i64, 0), LLVM.ConstantInt(i64, bounds.room)
    low = LLVM.select!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntSLT, offset, zero), zero, offset)
    safe = LLVM.select!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntSGT, low, hi), hi, low)
    return LLVM.inbounds_gep!(builder, LLVM.Int8Type(), gep.operands[1], LLVM.Value[safe])
end

"""
Build the value-level mirror of `val` (a phi/select chain of allocas)
loading `access_ty` at each leaf.  Returns the value that should replace
the consuming `load`, or `nothing` on failure.  `cache` is keyed on the
original pointer instruction so cycles + shared subexpressions don't
duplicate the work.
"""
function build_function_ptr_value_mirror!(val::LLVM.Value, access_ty::LLVM.LLVMType, displacement::Int,
                                            cache::Dict{LLVM.Value, LLVM.Value})
    haskey(cache, val) && return cache[val]

    if val isa LLVM.PHIInst
        phi_bb = val.parent
        # Position right after existing phis in the same block.
        first_non_phi = nothing
        for ins in phi_bb.instructions
            if !(ins isa LLVM.PHIInst)
                first_non_phi = ins
                break
            end
        end
        new_phi = LLVM.@dispose builder=LLVM.IRBuilder() begin
            if first_non_phi !== nothing
                LLVM.position!(builder, insertion_point(first_non_phi))
            else
                LLVM.position!(builder, insertion_point(phi_bb))
            end
            LLVM.phi!(builder, access_ty, "vmirror_phi")
        end
        cache[val] = new_phi   # register before recursion to support cycles

        for (incoming_val, pred_bb) in val.incoming
            if incoming_val isa Union{LLVM.UndefValue, LLVM.PoisonValue}
                push!(new_phi.incoming, (LLVM.UndefValue(access_ty), pred_bb))
            elseif incoming_val isa Union{LLVM.AllocaInst, LLVM.GetElementPtrInst}
                # Emit the leaf's load right before pred_bb's terminator so the value
                # is available when control transfers into phi_bb.
                term = pred_bb.terminator
                term === nothing && return nothing
                loaded = LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(term))
                    load_function_leaf!(builder, incoming_val, access_ty, displacement)
                end
                push!(new_phi.incoming, (loaded, pred_bb))
            else
                sub = build_function_ptr_value_mirror!(incoming_val, access_ty, displacement, cache)
                sub === nothing && return nothing
                push!(new_phi.incoming, (sub, pred_bb))
            end
        end
        return new_phi
    elseif val isa LLVM.SelectInst
        ops = val.operands
        cond = ops[1]
        true_op = ops[2]
        false_op = ops[3]

        # Recursively build (or load at) each operand site.  For alloca operands,
        # the load is inserted right before the select itself — that's the
        # closest dominating point where both source pointers are known live.
        function operand_value(op)
            if op isa Union{LLVM.AllocaInst, LLVM.GetElementPtrInst}
                return LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(val))
                    load_function_leaf!(builder, op, access_ty, displacement)
                end
            else
                return build_function_ptr_value_mirror!(op, access_ty, displacement, cache)
            end
        end
        tval = operand_value(true_op)
        tval === nothing && return nothing
        fval = operand_value(false_op)
        fval === nothing && return nothing

        new_sel = LLVM.@dispose builder=LLVM.IRBuilder() begin
            LLVM.position!(builder, insertion_point(val))
            LLVM.select!(builder, cond, tval, fval, "vmirror_sel")
        end
        cache[val] = new_sel
        return new_sel
    end
    return nothing
end

"""The load of `access_ty` at a leaf of a phi/select chain: at an alloca, or at an element of one with its indices clamped (`alloca_gep_bounds`)."""
function load_function_leaf!(builder::LLVM.IRBuilder, leaf::Union{LLVM.AllocaInst, LLVM.GetElementPtrInst},
                             access_ty::LLVM.LLVMType, displacement::Int)
    ptr = if leaf isa LLVM.GetElementPtrInst
        clamped_alloca_gep!(builder, leaf, access_ty, displacement)
    elseif !iszero(displacement)
        offset = LLVM.ConstantInt(LLVM.Int64Type(), displacement)
        LLVM.inbounds_gep!(builder, LLVM.Int8Type(), leaf, LLVM.Value[offset])
    else
        leaf
    end
    loaded = LLVM.load!(builder, access_ty, ptr, "vmirror_leaf_load")
    # A type-punned access need not have ABI alignment, and a speculative
    # address clamped at the end of an allocation can be less aligned still.
    # LLVM can recover stronger alignment from the alloca and offset.
    LLVM.alignment!(loaded, 1)
    return loaded
end

"""
    flatten_chained_geps_on_allocas!(mod::LLVM.Module)

Flatten chained GEPs where a typed GEP uses a byte-offset GEP from an alloca as its base.

Pattern:
    %base = gep i8, ptr %alloca, i64 <const_offset>
    %result = gep <T>, ptr %base, i64 %idx    ; T is NOT i8
    → replace with:
    %result = gep i8, ptr %alloca, i64 (<const_offset> + %idx * sizeof(T))

This handles Julia's 1-based MArray indexing pattern where the base is shifted by
-sizeof(element) to make index 1 point to element 0. After this pass, the
`lift_byte_geps_on_allocas!` pass can properly convert the byte-offset GEPs.
"""
function flatten_chained_geps_on_allocas!(mod::LLVM.Module)
    dl = mod.datalayout
    for fn in mod.functions
        isempty(fn.blocks) && continue
        changed = true
        while changed
            changed = false
            to_replace = []

            for bb in fn.blocks, inst in bb.instructions
                inst isa LLVM.GetElementPtrInst || continue

                ops = inst.operands
                base_ptr = ops[1]
                base_ptr isa LLVM.GetElementPtrInst || continue

                gep_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(inst))
                # Skip if this GEP is already a byte-offset GEP
                gep_src_ty isa LLVM.IntegerType && gep_src_ty.width == 8 && continue

                # Only handle single-index GEPs (the common case: gep T, ptr, idx)
                length(ops) - 1 == 1 || continue

                # Check if base is a byte-offset GEP with constant offset from an alloca
                base_ops = base_ptr.operands
                base_src_ty = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(base_ptr))
                base_src_ty isa LLVM.IntegerType && base_src_ty.width == 8 || continue
                length(base_ops) - 1 == 1 || continue
                base_ops[2] isa LLVM.ConstantInt || continue

                # Verify base traces to an alloca
                alloca = base_ops[1]
                alloca isa LLVM.AllocaInst || continue

                base_offset = convert(Int64, base_ops[2])
                elem_size = Int64(LLVM.API.LLVMABISizeOfType(dl, gep_src_ty))
                idx = ops[2]

                push!(to_replace, (inst, alloca, base_offset, elem_size, idx))
            end

            for (gep_inst, alloca, base_offset, elem_size, idx) in to_replace
                LLVM.@dispose builder=LLVM.IRBuilder() begin
                    LLVM.position!(builder, insertion_point(gep_inst))
                    i8_ty = LLVM.Int8Type()
                    i64_ty = LLVM.Int64Type()

                    # Compute: base_offset + idx * elem_size
                    # Ensure idx is i64
                    idx_val = if idx.value_type != i64_ty
                        LLVM.sext!(builder, idx, i64_ty)
                    else
                        idx
                    end

                    if elem_size == 1
                        byte_idx = idx_val
                    else
                        size_val = LLVM.ConstantInt(i64_ty, elem_size)
                        byte_idx = LLVM.mul!(builder, idx_val, size_val)
                    end

                    if base_offset != 0
                        base_val = LLVM.ConstantInt(i64_ty, base_offset)
                        final_offset = LLVM.add!(builder, base_val, byte_idx)
                    else
                        final_offset = byte_idx
                    end

                    new_gep = LLVM.inbounds_gep!(builder, i8_ty, alloca, [final_offset])
                    LLVM.replace_uses!(gep_inst, new_gep)
                    LLVM.erase!(gep_inst)
                    changed = true
                end
            end
        end

        # Clean up dead byte-offset GEPs that are no longer used
        for bb in fn.blocks
            to_erase = LLVM.Instruction[]
            for inst in bb.instructions
                inst isa LLVM.GetElementPtrInst || continue
                isempty(inst.uses) || continue
                push!(to_erase, inst)
            end
            for inst in to_erase
                LLVM.erase!(inst)
            end
        end
    end
end

"""
    fix_workgroup_alignment!(mod::LLVM.Module, dl::LLVM.DataLayout)

Fix alignment metadata on all addrspace(3) (Workgroup/shared memory) loads and stores.

Julia/GPUCompiler emits `align 1` for all shared-memory accesses regardless of the
element type. For Float32 this is wrong: the elements ARE 4-byte aligned (element
accesses into a [N x float] global are always at multiples of 4). Leaving align=1 in
the LLVM IR causes drivers like lavapipe/mesa to generate masked-gather instructions
(MGATHER) for what should be plain vector loads, crashing their LLVM JIT.

The fix is conservative: we use `ABI size of the loaded/stored type` as the alignment,
which is always a safe lower bound for element-level Workgroup accesses. Non-power-of-2
types (exotic composites) are left untouched.
"""
function fix_workgroup_alignment!(mod::LLVM.Module, dl::LLVM.DataLayout)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        for bb in fn.blocks
            for inst in bb.instructions
                if inst isa LLVM.LoadInst
                    ptr = inst.operands[1]
                    pt = ptr.value_type
                    pt isa LLVM.PointerType || continue
                    pt.addrspace == 3 || continue
                    elem_ty = inst.value_type
                    sz = Int(LLVM.API.LLVMABISizeOfType(dl, elem_ty))
                    sz > 0 || continue
                    is_pow2 = sz & (sz - 1) == 0
                    is_pow2 || continue
                    current = Int(inst.alignment)
                    current < sz && (inst.alignment = sz)
                elseif inst isa LLVM.StoreInst
                    ops = inst.operands
                    ptr = ops[2]
                    pt = ptr.value_type
                    pt isa LLVM.PointerType || continue
                    pt.addrspace == 3 || continue
                    val_ty = ops[1].value_type
                    sz = Int(LLVM.API.LLVMABISizeOfType(dl, val_ty))
                    sz > 0 || continue
                    is_pow2 = sz & (sz - 1) == 0
                    is_pow2 || continue
                    current = Int(inst.alignment)
                    current < sz && (inst.alignment = sz)
                end
            end
        end
    end
end

"""
    propagate_psb_alignment!(mod::LLVM.Module, dl::LLVM.DataLayout)

Propagate alignment metadata for `addrspace(1)` (PhysicalStorageBuffer) loads and stores.

GPUCompiler emits `align 1` for all addrspace(1) accesses after SROA splits struct loads
into individual field loads — it can't track alignment across `inttoptr` boundaries.
But Julia's ABI guarantees specific invariants we can use:

1. **Loaded i64 used via `inttoptr` is 8-aligned**: Julia stores `Ptr{T}` values at
   8-byte-aligned locations and the values themselves are 8-byte aligned (a `Ptr` is
   just a `UInt64` address with the layout invariant).  When we see
   `%p = inttoptr i64 (load i64, ...) to ptr`, `%p` is at least 8-aligned at runtime.

2. **GEPs preserve alignment via `gcd`**: `getelementptr T, ptr %base, i64 %idx` produces
   a pointer whose alignment is `gcd(align(base), sizeof(T)*idx_alignment)`.  For a
   constant offset K, `gcd(align(base), K)`.  For runtime indices, conservatively
   `gcd(align(base), sizeof(T))`.

3. **Load/store can use `min(pointer_align, type_natural_align)`**: e.g. a `float`
   load through an 8-aligned pointer is 4-aligned (limited by float's natural align).

The pass walks each function in program order (which is dataflow order for SSA),
records `inferred_align[ptr]` for each pointer, then upgrades load/store alignment
metadata.  Only upgrades when `current < new_align`.

Without this, lavapipe's mesa-LLVM JIT generates `MGATHER<unknown-size, align 1>`
for vectorized PSB loads (X86 ISel can't select align-1 gathers).  RADV/NVIDIA
work fine without it but benefit from the more accurate alignment annotations.
"""
function propagate_psb_alignment!(mod::LLVM.Module, dl::LLVM.DataLayout)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        # Map pointer values → inferred minimum alignment (in bytes, power of 2)
        ptr_align = Dict{LLVM.Value, Int}()

        # Function parameters: pointer args may have explicit `align N` attribute
        for (i, param) in enumerate(fn.parameters)
            pt = param.value_type
            pt isa LLVM.PointerType || continue
            for attr in collect(fn.parameter_attributes[i])
                if attr isa LLVM.EnumAttribute && attr.kind === :align
                    a = Int(attr.value)
                    a > 0 && (ptr_align[param] = a)
                    break
                end
            end
        end

        for bb in fn.blocks
            for inst in bb.instructions
                if inst isa LLVM.IntToPtrInst
                    src = inst.operands[1]
                    pt = inst.value_type
                    pt isa LLVM.PointerType || continue
                    # Loaded i64 used as a pointer: Julia ABI says the loaded value
                    # is at least 8-byte aligned (Ptr{T} values always are). This is
                    # the key invariant that lets us recover alignment information.
                    if src isa LLVM.LoadInst
                        ptr_align[inst] = max(get(ptr_align, inst, 1), 8)
                    elseif src isa LLVM.ExtractValueInst
                        agg = src.operands[1]
                        if agg isa LLVM.LoadInst
                            ptr_align[inst] = max(get(ptr_align, inst, 1), 8)
                        end
                    elseif src isa LLVM.Argument
                        # Function parameter as integer (rare): no info
                    end
                elseif inst isa LLVM.LoadInst
                    # `load ptr, ...` directly yields a typed pointer value. When the
                    # source pointer is in PSB (addrspace 1) and the loaded TYPE is a
                    # pointer, the loaded pointer represents a Julia `Ptr{T}` value,
                    # which is 8-byte aligned by ABI.
                    loaded_ty = inst.value_type
                    if loaded_ty isa LLVM.PointerType
                        ptr_op = inst.operands[1]
                        src_pt = ptr_op.value_type
                        if src_pt isa LLVM.PointerType && src_pt.addrspace == 1
                            ptr_align[inst] = max(get(ptr_align, inst, 1), 8)
                        end
                    end
                elseif inst isa LLVM.GetElementPtrInst
                    pt = inst.value_type
                    pt isa LLVM.PointerType || continue
                    base = inst.operands[1]
                    base_align = get(ptr_align, base, 0)
                    base_align == 0 && continue
                    # Compute the offset's contribution to alignment
                    src_ty_ref = LLVM.API.LLVMGetGEPSourceElementType(inst)
                    src_ty = LLVM.LLVMType(src_ty_ref)
                    elem_size = Int(LLVM.API.LLVMABISizeOfType(dl, src_ty))
                    ops = inst.operands
                    # First index: stride = sizeof(src_ty)
                    offset_align = elem_size > 0 ? elem_size : 1
                    if length(ops) >= 2
                        idx0 = ops[2]
                        if idx0 isa LLVM.ConstantInt
                            n = convert(Int64, idx0)
                            offset_align = n == 0 ? typemax(Int) : (1 << trailing_zeros(abs(n))) * elem_size
                        end
                    end
                    # Subsequent indices walk into struct/array fields
                    cur_ty = src_ty
                    inner_offset_align = typemax(Int)
                    for k in 3:length(ops)
                        idx = ops[k]
                        if cur_ty isa LLVM.StructType
                            idx isa LLVM.ConstantInt || break
                            field_idx = convert(Int, idx)
                            field_off = Int(LLVM.API.LLVMOffsetOfElement(dl, cur_ty, field_idx))
                            inner_offset_align = field_off == 0 ?
                                inner_offset_align :
                                min(inner_offset_align, 1 << trailing_zeros(field_off))
                            cur_ty = LLVM.LLVMType(LLVM.API.LLVMStructGetTypeAtIndex(cur_ty, field_idx))
                        elseif cur_ty isa LLVM.ArrayType
                            elem_ty = cur_ty.element_type
                            esz = Int(LLVM.API.LLVMABISizeOfType(dl, elem_ty))
                            if idx isa LLVM.ConstantInt
                                n = convert(Int64, idx)
                                inner_offset_align = n == 0 ?
                                    inner_offset_align :
                                    min(inner_offset_align, (1 << trailing_zeros(abs(n))) * esz)
                            else
                                inner_offset_align = min(inner_offset_align, esz > 0 ? esz : 1)
                            end
                            cur_ty = elem_ty
                        else
                            break
                        end
                    end
                    combined = min(offset_align, inner_offset_align)
                    # Result alignment is gcd of base and offset alignment, both pow2
                    result_align = combined == typemax(Int) ? base_align : min(base_align, combined)
                    result_align > 0 && (ptr_align[inst] = result_align)
                elseif inst isa LLVM.PHIInst
                    # Conservative: alignment is min over all incoming values
                    pt = inst.value_type
                    pt isa LLVM.PointerType || continue
                    n = LLVM.API.LLVMCountIncoming(inst)
                    n == 0 && continue
                    min_a = typemax(Int)
                    saw_unknown = false
                    for k in 0:(n-1)
                        v = LLVM.Value(LLVM.API.LLVMGetIncomingValue(inst, k))
                        a = get(ptr_align, v, 0)
                        if a == 0
                            saw_unknown = true
                            break
                        end
                        min_a = min(min_a, a)
                    end
                    !saw_unknown && min_a > 0 && (ptr_align[inst] = min_a)
                elseif inst isa LLVM.SelectInst
                    pt = inst.value_type
                    pt isa LLVM.PointerType || continue
                    ops = inst.operands
                    a1 = get(ptr_align, ops[2], 0)
                    a2 = get(ptr_align, ops[3], 0)
                    if a1 > 0 && a2 > 0
                        ptr_align[inst] = min(a1, a2)
                    end
                end

                # Upgrade load/store alignment based on inferred pointer alignment.
                # Apply to addrspace 0 and 1 — both end up in PSB after SPIR-V emission
                # (loaded pointer values land in addrspace 0; explicit BDA arithmetic
                # uses addrspace 1).
                if inst isa LLVM.LoadInst
                    ptr = inst.operands[1]
                    pt = ptr.value_type
                    pt isa LLVM.PointerType || continue
                    as = pt.addrspace
                    (as == 0 || as == 1) || continue
                    p_align = get(ptr_align, ptr, 0)
                    p_align == 0 && continue
                    elem_ty = inst.value_type
                    nat_size = Int(LLVM.API.LLVMABISizeOfType(dl, elem_ty))
                    nat_size > 0 || continue
                    is_pow2 = nat_size & (nat_size - 1) == 0
                    is_pow2 || continue
                    new_align = min(p_align, nat_size)
                    current = Int(inst.alignment)
                    current < new_align && (inst.alignment = new_align)
                elseif inst isa LLVM.StoreInst
                    ops = inst.operands
                    ptr = ops[2]
                    pt = ptr.value_type
                    pt isa LLVM.PointerType || continue
                    as = pt.addrspace
                    (as == 0 || as == 1) || continue
                    p_align = get(ptr_align, ptr, 0)
                    p_align == 0 && continue
                    val_ty = ops[1].value_type
                    nat_size = Int(LLVM.API.LLVMABISizeOfType(dl, val_ty))
                    nat_size > 0 || continue
                    is_pow2 = nat_size & (nat_size - 1) == 0
                    is_pow2 || continue
                    new_align = min(p_align, nat_size)
                    current = Int(inst.alignment)
                    current < new_align && (inst.alignment = new_align)
                end
            end
        end
    end
end

"""
    branch_mixed_pointer_select_loads!(mod::LLVM.Module)

A load through a select between a Function pointer and a PhysicalStorageBuffer one
becomes a branch to two loads, merged by a phi. SPIR-V has no pointer that is either:
the two storage classes are two pointer types, and nothing converts one into the other.

LLVM makes such a select from `c ? a[i] : b[j]` with one array private and the other
in device memory: a load in each arm, merged into one load through the select. That is
right because one load runs, and so is the branch; loading both would read the other
address, which may not be valid (device memory can fault). Hikari's node interpreter
reads an input as `o == NO_SLOT ? ins.k[i] : stack[o]`, and in a closest-hit shader the
instruction is read from device memory while the stack is private.

A select of two Function pointers is `lower_phi_select_function_ptrs!`'s, which reads
both: in private memory that is safe once the indices are clamped, and cheaper than a
branch. Runs before structurization; what it adds is a diamond.

A phi of both kinds is the same choice made by the edge that came in, and structurization
makes it a select: GPUArrays' `generic_trimatmul!` reads `unit ? oA : A[i, i]` for a
complex matrix, `oA` an argument copied to a private alloca. It becomes a select on that
edge (`select_of_mixed_phi!`) and is branched the same way.
"""
function branch_mixed_pointer_select_loads!(mod::LLVM.Module)
    for fn in mod.functions
        isempty(fn.blocks) && continue
        loads = LLVM.LoadInst[]
        for bb in fn.blocks, inst in bb.instructions
            inst isa LLVM.LoadInst || continue
            LLVM.API.LLVMGetVolatile(inst) == 0 || continue
            LLVM.API.LLVMGetOrdering(inst) == LLVM.API.LLVMAtomicOrderingNotAtomic || continue
            mixed_pointer_choice(inst.operands[1]) || continue
            push!(loads, inst)
        end
        isempty(loads) && continue
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            selects = IdDict{LLVM.PHIInst,LLVM.Value}()
            for load in loads
                ptr = load.operands[1]
                if ptr isa LLVM.PHIInst
                    LLVM.API.LLVMSetOperand(load, 0, get!(() -> select_of_mixed_phi!(builder, ptr), selects, ptr))
                end
                branch_select_load!(builder, load)
            end
            for phi in keys(selects)
                isempty(LLVM.uses(phi)) && LLVM.erase!(phi)
            end
        end
    end
    return nothing
end

"""Whether `ptr` chooses between a device pointer and a private one, by a select or a phi
whose private choices are each an alloca or an element of one (`private_root`)."""
mixed_pointer_choice(@nospecialize(ptr)) = false
mixed_pointer_choice(sel::LLVM.SelectInst) =
    is_psb_pointer(sel.operands[2]) != is_psb_pointer(sel.operands[3])
function mixed_pointer_choice(phi::LLVM.PHIInst)
    phi.value_type isa LLVM.PointerType || return false
    device = [is_psb_pointer(v) for (v, _) in phi.incoming]
    any(device) && !all(device) || return false
    return all(private_root(v) !== nothing for (v, _) in phi.incoming if !is_psb_pointer(v))
end

"""The alloca a private pointer is, or is an element of; `nothing` for any other."""
private_root(@nospecialize(v)) = nothing
private_root(a::LLVM.AllocaInst) = a
private_root(gep::LLVM.GetElementPtrInst) = private_root(gep.operands[1])

"""
    select_of_mixed_phi!(builder, phi) -> LLVM.Value

`phi`, a choice between device and private pointers (`mixed_pointer_choice`), as a select
on which kind its edge brought, between a phi of the device pointers and one of the
private ones. Where an edge brings the other kind, the device phi takes poison and the
private one an alloca the phi chooses elsewhere, which dominates every edge; the select
never picks either there.
"""
function select_of_mixed_phi!(builder::LLVM.IRBuilder, phi::LLVM.PHIInst)
    ty = phi.value_type
    filler = first(private_root(v) for (v, _) in phi.incoming if !is_psb_pointer(v))
    LLVM.position!(builder, LLVM.before(phi))
    device = LLVM.phi!(builder, LLVM.Int1Type(), "$(phi.name).device")
    devptr = LLVM.phi!(builder, ty, "$(phi.name).devptr")
    privptr = LLVM.phi!(builder, ty, "$(phi.name).privptr")
    for (v, bb) in phi.incoming
        d = is_psb_pointer(v)
        push!(device.incoming, (LLVM.ConstantInt(LLVM.Int1Type(), d), bb))
        push!(devptr.incoming, (d ? v : LLVM.PoisonValue(ty), bb))
        push!(privptr.incoming, (d ? filler : v, bb))
    end
    first_nonphi = phi
    while first_nonphi isa LLVM.PHIInst
        first_nonphi = LLVM.next(first_nonphi)
    end
    LLVM.position!(builder, LLVM.before(first_nonphi))
    return LLVM.select!(builder, device, devptr, privptr, "$(phi.name).sel")
end

"""
Split the block of `load`, a load through a select, so that the select's condition
branches to a block loading the one pointer and a block loading the other. The rest of
the block continues in a third, which merges the two values; its successors' phis are
retargeted to it.
"""
function branch_select_load!(builder::LLVM.IRBuilder, load::LLVM.LoadInst)
    sel = load.operands[1]
    cond, a, b = sel.operands[1], sel.operands[2], sel.operands[3]
    blk = LLVM.parent(load)
    left = LLVM.BasicBlock(LLVM.after(blk), "$(blk.name).sel.a")
    right = LLVM.BasicBlock(LLVM.after(left), "$(blk.name).sel.b")
    rest = LLVM.BasicBlock(LLVM.after(right), "$(blk.name).sel.rest")
    tail = LLVM.Instruction[]
    let next = LLVM.next(load)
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
    ty, align = load.value_type, LLVM.alignment(load)
    function arm(block, ptr)
        LLVM.position!(builder, LLVM.at_end(block))
        value = LLVM.load!(builder, ty, ptr)
        LLVM.alignment!(value, align)
        LLVM.br!(builder, rest)
        return value
    end
    va, vb = arm(left, a), arm(right, b)
    LLVM.position!(builder, LLVM.at_end(blk))
    LLVM.br!(builder, cond, left, right)
    LLVM.position!(builder, LLVM.at_begin(rest))
    merged = LLVM.phi!(builder, ty, "$(load.name).sel")
    append!(merged.incoming, [(va, left), (vb, right)])
    LLVM.replace_uses!(load, merged)
    LLVM.erase!(load)
    isempty(LLVM.uses(sel)) && LLVM.erase!(sel)
    return nothing
end
