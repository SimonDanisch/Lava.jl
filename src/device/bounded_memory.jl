# The vocabulary's bounds-checked store, `Shaders.bounded_store!`. SPIR-V has no
# predicated store, so each one is a selection around an `OpStore`. Shaders' definition is
# that branch in Julia; here the store stays one opaque call through LLVM's optimization
# and structurization and becomes its selection only afterwards (`lower_bounded_stores!`),
# so the CFG StructurizeCFG takes in is the kernel's own, however many edge stores a tile
# has. `Shaders.bounded_load` keeps its definition, a select: it needs no control flow.

# The IR type of a stored value, and the call's name for it.
bounded_ir_type(::Type{Float16}) = "half"
bounded_ir_type(::Type{Float32}) = "float"
bounded_ir_type(::Type{Float64}) = "double"
bounded_ir_type(::Type{T}) where {T<:Union{Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64}} = "i$(8sizeof(T))"
bounded_ir_type(::Type{NTuple{N,VecElement{T}}}) where {N,T} = "<$N x $(bounded_ir_type(T))>"
bounded_store_name(::Type{T}, ::Type{U}) where {T,U} =
    "_lava_bounded_store_" * replace(bounded_ir_type(T), r"[<> ]" => "") * "_i$(8sizeof(U))"

@generated function lava_bounded_store!(address::UInt64, offset::U, limit::U, value::T) where {T,U<:Unsigned}
    ty = bounded_ir_type(T); iu = "i$(8sizeof(U))"; name = bounded_store_name(T, U)
    align = Base.datatype_alignment(T)
    quote
        Base.llvmcall(($("""
            declare void @$name(i64, $iu, $iu, $ty, i32)
            define void @entry(i64 %address, $iu %offset, $iu %limit, $ty %value) alwaysinline {
                call void @$name(i64 %address, $iu %offset, $iu %limit, $ty %value, i32 $align)
                ret void
            }
            """), "entry"), Cvoid, Tuple{UInt64,U,U,T}, address, offset, limit, value)
        nothing
    end
end

@lava_device_override @inline function Shaders.bounded_store!(base::Ptr, offset::U, limit::U,
                                                              value::T) where {T,U<:Unsigned}
    lava_bounded_store!(UInt64(base), offset, limit, value)
    return nothing
end

# A WebGPU device's pointer is a heap and a byte offset (`device/heap.jl`): Shaders'
# definitions reach it through their pointer primitives, a load or store a heap read or
# write. Ordinary methods on Lava's own type, not overlays. Its store keeps Shaders'
# branch: WGSL has no PhysicalStorageBuffer pointer for `lower_bounded_stores!` to store through.
@inline Shaders.byte_pointer(::Type{T}, p::HeapPtr, offset) where {T} = reinterpret_pointer(T, p + offset)
@inline Shaders.aligned_load(p::HeapPtr) = unsafe_load(p)
@inline Shaders.aligned_store!(p::HeapPtr{T}, v::T) where {T} = (unsafe_store!(p, v); nothing)
