# Workgroup-shared memory: what `@localmem` becomes.
#
# DEVICE code, so it is Lava's. `lava_alloc_shared` builds an LLVM global in
# addrspace(3) and hands back a typed `LLVMPtr`; `LavaSharedArray` indexes it.
# Nothing here touches a queue, a pool or a context — the shared block is part of
# the SPIR-V module, allocated by the driver when the workgroup launches.
#
# The `CoopMatrix` constructors that load a matrix out of a shared tile are here
# too: device code over the array they read, so this file is included after the
# cooperative-matrix intrinsics.
import KernelAbstractions as KA

# Workgroup memory: an `[N x T]` global in addrspace(3), as Metal.jl's
# `emit_threadgroup_memory` makes it. The global is INTERNAL and made where the call is
# inlined, so every call site in a kernel has its own memory: two tiles of one type and
# shape are two tiles. A call inside a helper that is not inlined is one tile for all of
# that helper's callers, which is what KernelInterface's `localmemory` promises.
# `KA.@localmem` lowers to `KI.localmemory` (`device/kernelinterface.jl`).
LLVM.Interop.@llvmgenerated builder function lava_alloc_shared(
        ::Type{T}, ::Val{N})::Core.LLVMPtr{T, 3} where {T, N}
    gv_typ = LLVM.ArrayType(convert(LLVM.LLVMType, T), N)
    gv = LLVM.GlobalVariable(LLVM.Interop.current_module(builder), gv_typ, "lava_shared", 3)
    gv.linkage = LLVM.Linkage.Internal
    gv.initializer = LLVM.UndefValue(gv_typ)
    gv.alignment = max(16, Base.datatype_alignment(T))
    # the pointer to its first element
    LLVM.gep!(builder, gv_typ, gv, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)])
end

# Shared array backed by LLVMPtr in addrspace(3). `Dims` (a tuple type parameter)
# carries the static shape so multi-dimensional indexing `a[i, j]` works without a
# runtime shape field. Storage is column-major, matching Julia/LavaArray.
struct LavaSharedArray{T, Dims}
    ptr::Core.LLVMPtr{T, 3}
    len::Int
end

# Backward-compatible 1-D construction (`LavaSharedArray{T}(ptr, len)`): defaults
# the shape to `(len,)`. `len` is a compile-time constant at every call site
# (literal, or `prod(Val(Dims))`), so the `(len,)` type parameter is stable.
@inline LavaSharedArray{T}(ptr::Core.LLVMPtr{T, 3}, len::Integer) where {T} =
    LavaSharedArray{T, (Int(len),)}(ptr, Int(len))

"""
    AcceleratedMatrix{T,M,N,Use}(shared, offset, stride)

Load a cooperative matrix out of `@localmem` rather than out of global memory —
the same call as the device-array form, with a `Workgroup` pointer instead of a
device address.

Here rather than beside the rest of `AcceleratedMatrix` only because
`device/acceleratedmatrix.jl` is included before this type exists.

Taking the array rather than making callers reach for `.ptr`: that field is an
implementation detail, and a kernel reading `AcceleratedMatrix{...}(tile, 1, 16)`
should say the same thing whether `tile` is shared or global.
"""
@inline CoopMatrix{T,M,N,U,S}(src::LavaSharedArray, offset::Integer,
                              stride::Integer) where {T,M,N,U,S} =
    coopmat_load(CoopMatrix{T,M,N,U,S}, src.ptr, offset, stride)

"""
    AcceleratedMatrix{T,M,N,U}(shared, offset, stride, Val(true))   # row-major

The `MemoryLayout` operand for a shared-memory load.

The global-pointer form has taken this since the staged GEMM needed A `RowMajor`
and B `ColumnMajor` out of one block, but the `@localmem` form did not, so a
kernel wanting a row-major operand out of shared memory got a method lookup
failure — which surfaces as `jl_f_throw_methoderror` in the middle of otherwise
valid GPU code rather than as a missing method at the call site.

Attention needs it in both directions. With `q`, `k`, `v` laid out `(E, L, H, B)`
the score product reads Q row-major and Kᵀ column-major from the same staging
stride, and the value product reads P and V both row-major — no transpose
anywhere, which is only available if the layout is a parameter here too.
"""
@inline CoopMatrix{T,M,N,U,S}(src::LavaSharedArray, offset::Integer,
                              stride::Integer, rowmajor::Val) where {T,M,N,U,S} =
    coopmat_load(CoopMatrix{T,M,N,U,S}, src.ptr, offset, stride, rowmajor)

"""Store a cooperative matrix into `@localmem`; see the load above."""
@inline Base.copyto!(dst::LavaSharedArray, offset::Integer, stride::Integer,
                     m::CoopMatrix) =
    coopmat_store(dst.ptr, offset, stride, m)

"""
    copyto!(shared, offset, stride, m, Val(true))   # row-major

The layout operand for a shared-memory *store*, the mirror of the load above.

The load has taken a layout since the staged GEMM needed one; the store did not,
which left the pair asymmetric for no reason — the emitter has always written
whichever `MemoryLayout` the intrinsic name carries, for stores as much as loads.

What it is for: the shape a tile is stored in decides how the scalar code that
reads it next can be parallelised. A tile produced with rows down one axis and
reduced along a row wants to be stored row-major, or the row's elements sit a
whole stride apart and land in one shared-memory bank.

`DNNKernels`' attention kernel is where that came up and it does **not** use
this: giving each subgroup a row and each lane a key measured 5% slower than the
thread-per-row loop it replaced, so the score tile went back to column-major.
The operand stays because the asymmetry was a gap rather than a decision, and
because the next kernel to want it should not have to discover that the emitter
was ready all along.
"""
@inline Base.copyto!(dst::LavaSharedArray, offset::Integer, stride::Integer,
                     m::CoopMatrix, rowmajor::Val) =
    coopmat_store(dst.ptr, offset, stride, m, rowmajor)

# Column-major linear index from an N-d cartesian index, fully constant-folded
# (both `dims` and the index arity are compile-time constants here).
@inline function lava_shared_linear(dims::NTuple{N,Int}, I::NTuple{N,Integer}) where N
    @inbounds begin
        lin = Int(I[N]) - 1
        for d in (N-1):-1:1
            lin = lin * dims[d] + (Int(I[d]) - 1)
        end
        return lin + 1
    end
end

# Linear (single-index) access — works for any shape.
Base.@propagate_inbounds function Base.getindex(a::LavaSharedArray{T}, i::Integer) where T
    @boundscheck (1 <= i <= a.len || throw(BoundsError(a, i)))
    unsafe_load(a.ptr, i)
end

Base.@propagate_inbounds function Base.setindex!(a::LavaSharedArray{T}, v, i::Integer) where T
    @boundscheck (1 <= i <= a.len || throw(BoundsError(a, i)))
    unsafe_store!(a.ptr, convert(T, v), i)
    return v
end

# Multi-dimensional access (≥2 indices; the 1-index method above handles linear).
# Without these, `a[i, j]` on a 2-D `@localmem` hits no method → a MethodError
# throw path → `gpu_gc_pool_alloc` (heap alloc in the kernel) → compile failure.
Base.@propagate_inbounds function Base.getindex(a::LavaSharedArray{T, Dims},
                                                 i1::Integer, i2::Integer, Irest::Integer...) where {T, Dims}
    lin = lava_shared_linear(Dims, (i1, i2, Irest...))
    @boundscheck (1 <= lin <= a.len || throw(BoundsError(a, (i1, i2, Irest...))))
    unsafe_load(a.ptr, lin)
end

Base.@propagate_inbounds function Base.setindex!(a::LavaSharedArray{T, Dims}, v,
                                                 i1::Integer, i2::Integer, Irest::Integer...) where {T, Dims}
    lin = lava_shared_linear(Dims, (i1, i2, Irest...))
    @boundscheck (1 <= lin <= a.len || throw(BoundsError(a, (i1, i2, Irest...))))
    unsafe_store!(a.ptr, convert(T, v), lin)
    return v
end

Base.length(a::LavaSharedArray) = a.len
Base.size(::LavaSharedArray{T, Dims}) where {T, Dims} = Dims
Base.eltype(::LavaSharedArray{T}) where T = T
# The workgroup pointer, as other device arrays have one. Portable kernels write one
# component of a vector element through it: on a native backend's array,
# `reinterpret(T, a)[i] = x` is Base's `ReinterpretArray`, which reads, modifies and
# writes back the whole element.
Base.pointer(a::LavaSharedArray) = a.ptr

# `Atomix.@atomic h[i] += x` on `@localmem`: Atomix asks `referenceable(h)`, and
# its own method takes an `AbstractArray`, which this is not. The reference is
# the device array's (`device/atomics.jl`) over the workgroup pointer, so the
# atomic is an `atomicrmw` on addrspace(3) with the caller's ordering.
@lava_device_override function Atomix.Internal.referenceable(a::LavaSharedArray{T, Dims}) where {T, Dims}
    LavaAtomicRef{T, length(Dims)}(a.ptr, Dims)
end

# The same block as another element type, as `LavaDeviceArray` has it: a kernel
# that stages Float32s reads them back four at a time without a second block.
# Without it `reinterpret` fell to Base's `ReinterpretArray`, whose field-offset
# `ccall` no kernel can run. The first dimension scales by the size ratio; the
# shape is a type parameter, so the new one is computed at compile time.
@inline function Base.reinterpret(::Type{T}, a::LavaSharedArray{S, Dims}) where {T, S, Dims}
    n1 = div(Dims[1] * sizeof(S), sizeof(T))
    n1 * sizeof(T) == Dims[1] * sizeof(S) || throw(ArgumentError(
        "reinterpret: $(Dims[1]) elements of $S are not a whole number of $T"))
    nd = (n1, Base.tail(Dims)...)
    return LavaSharedArray{T, nd}(reinterpret(Core.LLVMPtr{T, 3}, a.ptr), prod(nd))
end

# ── Workgroup memory of isbits-union elements ──
#
# Not laid out as in device memory (`device/unionarrays.jl`): one workgroup array per
# member that has bytes, each of its own type, and one of selector bytes. Elements of
# different members never share memory, so no access reinterprets another type's bytes.
# Laid out as device memory, the elements were a byte array that an `Int32` or `Float32`
# member reached through an `OpBitcast` of the Workgroup pointer, and NVIDIA's compiler
# (620.73.04) crashed creating the pipeline of a kernel that copied union values through
# it (AcceleratedKernels' merge sort of union keys); typed arrays compile there. The cost
# is memory: the members' sizes add up.

"""
    UnionSharedArray{T,Dims,M}

Workgroup memory of `prod(Dims)` isbits-union elements `T`: `members`, for each member
of `T` in `Base.uniontypes(T)` order the pointer to its array (`nothing` for a
singleton), and `selectors`, which member each element is.
"""
struct UnionSharedArray{T, Dims, M<:Tuple}
    members::M
    selectors::Core.LLVMPtr{UInt8, 3}
    len::Int
end

"""
    sharedarray(T, Val(Dims))

Workgroup memory for an array of `T` of shape `Dims`, its own per call site: a
`LavaSharedArray`, or for isbits-union elements a `UnionSharedArray`.
"""
@inline @generated function sharedarray(::Type{T}, ::Val{Dims}) where {T, Dims}
    N = prod(Dims)
    Base.isbitsunion(T) || return :(LavaSharedArray{T, Dims}(lava_alloc_shared(T, Val($N)), $N))
    members = [Base.issingletontype(S) ? :nothing : :(lava_alloc_shared($S, Val($N)))
               for S in Base.uniontypes(T)]
    return quote
        members = ($(members...),)
        UnionSharedArray{T, Dims, typeof(members)}(members, lava_alloc_shared(UInt8, Val($N)), $N)
    end
end

"""Element `i` of `a`: its selector, then the member array it names."""
@inline @generated function unionref(a::UnionSharedArray{T}, i::Integer) where {T}
    members = Base.uniontypes(T)
    member(k) = Base.issingletontype(members[k]) ? QuoteNode(members[k].instance) :
                                                   :(unsafe_load(a.members[$k], i))
    ex = member(length(members))
    for k in length(members)-1:-1:1
        ex = :(selector == $(UInt8(k - 1)) ? $(member(k)) : $ex)
    end
    return quote
        selector = unsafe_load(a.selectors, i)
        $ex
    end
end

"""Store `x`, a member of `T`, as element `i` of `a`."""
@inline function unionset!(a::UnionSharedArray{T}, x::S, i::Integer) where {T, S}
    k = selector(T, S)
    Base.issingletontype(S) || unsafe_store!(a.members[k + 1], x, i)
    unsafe_store!(a.selectors, k, i)
    return nothing
end

Base.@propagate_inbounds function Base.getindex(a::UnionSharedArray, i::Integer)
    @boundscheck (1 <= i <= a.len || throw(BoundsError(a, i)))
    unionref(a, i)
end

Base.@propagate_inbounds function Base.setindex!(a::UnionSharedArray{T}, v, i::Integer) where {T}
    @boundscheck (1 <= i <= a.len || throw(BoundsError(a, i)))
    unionset!(a, convert(T, v), i)
    return v
end

Base.@propagate_inbounds function Base.getindex(a::UnionSharedArray{T, Dims},
                                                 i1::Integer, i2::Integer, Irest::Integer...) where {T, Dims}
    lin = lava_shared_linear(Dims, (i1, i2, Irest...))
    @boundscheck (1 <= lin <= a.len || throw(BoundsError(a, (i1, i2, Irest...))))
    unionref(a, lin)
end

Base.@propagate_inbounds function Base.setindex!(a::UnionSharedArray{T, Dims}, v,
                                                 i1::Integer, i2::Integer, Irest::Integer...) where {T, Dims}
    lin = lava_shared_linear(Dims, (i1, i2, Irest...))
    @boundscheck (1 <= lin <= a.len || throw(BoundsError(a, (i1, i2, Irest...))))
    unionset!(a, convert(T, v), lin)
    return v
end

Base.length(a::UnionSharedArray) = a.len
Base.size(::UnionSharedArray{T, Dims}) where {T, Dims} = Dims
Base.eltype(::UnionSharedArray{T}) where {T} = T
