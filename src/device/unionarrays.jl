# Arrays of isbits-union elements (`Union{Missing, Float32}`, ...) in device memory, laid
# out as Julia's `Array` lays them out, so that they copy to and from the host as they
# are: the elements `aligned_sizeof(T)` bytes apart, each stored as the member of the
# union it is, and after the elements one selector byte per element, the zero-based
# index of the element's type in `Base.uniontypes(T)`.
#
# A load reads the selector and then the member it names, a store writes the member and
# its selector. Both are inlined into the kernel, where the union value is a selector and
# the member's bits (`passes/union_returns.jl` for a union a helper returns). Workgroup
# memory keeps the members apart instead (`UnionSharedArray`).

"""
    UnionPtr{T}

The address of an array of isbits-union elements `T` in device memory: `data`, the
first element's bytes, and `selectors`, the distance in bytes from there to the first
element's selector. `unsafe_load` and `unsafe_store!` index it by element, as they do a
`Ptr{T}`.

A distance rather than a second pointer: Julia lays out a struct of two fields of one
type as an LLVM array, and the emitter types a pointer by the struct member holding it.
"""
struct UnionPtr{T}
    data::Ptr{UInt8}
    selectors::Int
end

"""
    aligned_sizeof(T)

The distance of `T` elements in an array, `Base.aligned_sizeof(T)`, as a constant in
device code. For an isbits union it is the size of the largest member, padded to the
alignment of the most aligned one.
"""
@generated aligned_sizeof(::Type{T}) where {T} = :($(Base.aligned_sizeof(T)))

"""The alignment of `S`, as a constant in device code."""
@generated memberalignment(::Type{S}) where {S} = :($(Base.datatype_alignment(S)))

"""The selector of member `S` of the isbits union `T`."""
@generated selector(::Type{T}, ::Type{S}) where {T,S} =
    :($(UInt8(findfirst(==(S), Base.uniontypes(T)) - 1)))

"""
    loadunion(T, p::Ptr{UInt8}, selector)

The element of the isbits union `T` whose bytes are at `p`, as the member `selector`
names. A selector past the last member reads the last one.
"""
@inline @generated function loadunion(::Type{T}, p::Ptr{UInt8}, selector::UInt8) where {T}
    members = Base.uniontypes(T)
    # At its own alignment, which every element's address has: Julia's `unsafe_load`
    # says 1, and the emitter reads an unaligned element byte by byte.
    member(S) = Base.issingletontype(S) ? QuoteNode(S.instance) :
        :(Core.Intrinsics.pointerref(Ptr{$S}(p), 1, $(Base.datatype_alignment(S))))
    ex = member(last(members))
    for k in length(members)-1:-1:1
        ex = :(selector == $(UInt8(k - 1)) ? $(member(members[k])) : $ex)
    end
    return ex
end

"""
    storeunion!(T, p::Ptr{UInt8}, selectorp::Ptr{UInt8}, x)

Store `x`, a member of the isbits union `T`, into the element whose bytes are at `p` and
whose selector byte is at `selectorp`. A singleton member has no bytes.
"""
@inline function storeunion!(::Type{T}, p::Ptr{UInt8}, selectorp::Ptr{UInt8}, x::S) where {T,S}
    Base.issingletontype(S) || Core.Intrinsics.pointerset(Ptr{S}(p), x, 1, memberalignment(S))
    unsafe_store!(selectorp, selector(T, S))
    return nothing
end

@inline Base.unsafe_load(p::UnionPtr{T}, i::Integer = 1) where {T} =
    loadunion(T, p.data + (i - 1) * aligned_sizeof(T), unsafe_load(p.data + p.selectors + (i - 1)))

@inline function Base.unsafe_store!(p::UnionPtr{T}, x, i::Integer = 1) where {T}
    storeunion!(T, p.data + (i - 1) * aligned_sizeof(T), p.data + p.selectors + (i - 1), convert(T, x))
    return p
end
