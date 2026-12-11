# Loads from memory that no thread writes while the kernel runs.
#
# Mantle's access walk says which arguments a kernel reads and does not write, and whose
# bytes no written argument reaches; the compile job carries them as
# `LavaCompilerParams.readonly`, a bit per argument. A load from memory such an argument
# reaches, at an address every invocation of a subgroup shares, gets `!invariant.load`,
# which the emitter turns into a read through a NonWritable member, the only way SPIR-V
# says that memory behind a PSB pointer is read-only: RADV reads a uniform address
# through its scalar cache only then. The flags replaced wrapping those arguments in
# `Lava.Const`, which made the compiled signature another than the walked one, so Julia
# inferred every kernel a second time.
#
# Only uniform addresses, because NonWritable on a per-invocation load buys nothing a
# driver showed and frees it to move the load: marking every read-only load took a
# Hikari shading kernel from 168 to 255 registers on an RTX 4000 Ada (frame 2.5%
# slower), while the uniform loads alone left every kernel's registers as they were and
# still moved RADV's uniform reads to scalar loads.
#
# The pass runs once `force_inline_all!` has inlined the kernel into the entry wrapper.
# The wrapper loads each argument from the argument buffer, whose address is the first
# push constant. The slot of an argument passed by reference holds the address of its
# bytes, which the kernel reads the argument's fields from where it uses them; any other
# slot holds the argument itself. A pointer loaded from a read-only argument's bytes, or
# held by its slot, addresses memory nothing writes, and so does every address computed
# from it. Values loaded from that memory are data, never followed: a read-only array of
# arrays makes the outer array read-only, as `Lava.Const` did, not the arrays it holds.
#
# The argument buffer and the bytes of every argument are read-only too, whatever the
# compile job says about the argument: nothing writes them while the kernel runs. Their
# loads read through the scalar cache like the rest; as vector loads, a sample of
# Hikari's took 9 % longer.
#
# The flags say what the kernel does through each argument and that no argument it writes
# reaches the same bytes; they cannot say where the kernel's other writes land. An array
# handle the kernel loads from device memory (a table of handles, as Raycore's textures)
# may be a flagged argument's array, and so may an address computed from an integer.
# So a flagged argument's memory is read-only only if every write of the kernel lands in
# the memory of an argument the job does not flag (the launch keeps those apart from the
# flagged ones), in the invocation's or its workgroup's own memory, or in the exception
# flag. One write elsewhere and no load of a flagged argument's memory is marked.
#
# An integer read from an argument is a number, never an address, unless the argument
# itself is a pointer: a byte offset a read-only argument holds, added to the address of an
# array the kernel writes, is an address in the written array.

"""
An argument in the argument buffer: its slot, the slot's size, whether the slot holds
the address of the argument's bytes (an argument passed by reference) or the argument
itself, and whether the compile job marks the argument read-only.
"""
struct ArgumentSlot
    offset::Int
    size::Int
    byreference::Bool
    readonly::Bool
end

"""Whether a value of LLVM type `T` is an address or holds one."""
holdsaddress(::LLVM.LLVMType) = false
holdsaddress(::LLVM.PointerType) = true
holdsaddress(T::LLVM.StructType) = any(holdsaddress, LLVM.elements(T))
holdsaddress(T::Union{LLVM.ArrayType,LLVM.VectorType}) = holdsaddress(LLVM.element_type(T))

"""
    argument_slots(job, entry, push_info) -> Vector{ArgumentSlot}

The argument-buffer slots of the arguments that reach memory: those passed by reference
and those passed as a value that holds an address, through the parameters GPUCompiler
made of them for `entry` (an argument that occupies none has no slot).
"""
function argument_slots(job::GPUCompiler.CompilerJob, entry::LLVM.Function, push_info::PushConstantInfo)
    mask = job.config.params.readonly
    args = GPUCompiler.classify_arguments(job, entry.function_type)
    # `args[1]` is the kernel function: bit `k - 1` is about argument `k + 1`.
    64 - leading_zeros(mask) < length(args) || throw(ArgumentError(
        "readonly bits up to argument $(64 - leading_zeros(mask)), but the kernel takes $(length(args) - 1)"))
    params = collect(LLVM.parameters(entry))
    slots = ArgumentSlot[]
    for k in 1:length(args) - 1
        arg = args[k + 1]
        arg.cc == GPUCompiler.GHOST && continue
        byreference = arg.cc == GPUCompiler.BITS_REF
        byreference || holdsaddress(LLVM.value_type(params[arg.idx])) || continue
        offset, size = push_info.arg_layout[arg.idx]
        push!(slots, ArgumentSlot(offset, size, byreference, isodd(mask >> (k - 1))))
    end
    return slots
end

# Where an SSA value of the kernel points, as far as this pass follows it.
abstract type Origin end
"""The argument buffer's address plus `offset` bytes."""
struct ArgumentBuffer <: Origin
    offset::Int
end
"""
The push-constant block as one value: its first word is the argument buffer's address, its
second the exception flag's.
"""
struct PushConstants <: Origin end
"""An address in memory, which stays in it whatever is added to it."""
abstract type MemoryOrigin <: Origin end
"""
An address in the bytes of an argument passed by reference; `readonly` if the compile
job marks the argument read-only, so that the memory its pointers reach is too.
"""
struct ArgumentBytes <: MemoryOrigin
    readonly::Bool
end
"""An address in device memory that nothing writes while the kernel runs."""
struct ReadOnlyMemory <: MemoryOrigin end
"""An address in device memory an argument the compile job does not mark read-only reaches."""
struct WritableMemory <: MemoryOrigin end
"""An address in the invocation's own memory, an alloca's."""
struct PrivateMemory <: MemoryOrigin end
"""The address of the device's exception flag, which no argument reaches."""
struct ExceptionFlag <: MemoryOrigin end

# Whether an address with this origin is in memory nothing writes while the kernel runs.
invariantmemory(::Nothing) = false
invariantmemory(::PushConstants) = false        # a value, not an address
invariantmemory(::Union{ArgumentBuffer,ArgumentBytes,ReadOnlyMemory}) = true
invariantmemory(::Union{WritableMemory,PrivateMemory,ExceptionFlag}) = false

# What a kernel that writes an address of this origin writes.
forbiddenwrite(::ReadOnlyMemory) = "memory of an argument its compile job marks read-only"
forbiddenwrite(::Union{ArgumentBuffer,ArgumentBytes}) = "into an argument, which it reads in place"

# Whether a load from an address of this origin reads memory nothing writes while the kernel
# runs, `elsewhere` if the kernel writes where a flagged argument's memory may be. Nothing
# reaches the argument buffer and the arguments' bytes but the argument buffer itself.
unwritten(origin, elsewhere::Bool) = invariantmemory(origin)
unwritten(::ReadOnlyMemory, elsewhere::Bool) = !elsewhere

# Whether a write to `address`, of this origin, lands apart from the memory of every
# argument the compile job marks read-only.
apart(::Union{WritableMemory,PrivateMemory,ExceptionFlag}, address::LLVM.Value) = true
apart(::Union{Nothing,Origin}, address::LLVM.Value) = localaddress(address)

"""
Whether `address` is in workgroup memory or in an object of the module's own, an alloca or
a global variable: never in device memory an argument reaches.
"""
function localaddress(address::LLVM.Value)
    T = LLVM.value_type(address)
    T isa LLVM.PointerType && LLVM.addrspace(T) == 3 && return true
    return underlyingobject(address) isa Union{LLVM.AllocaInst,LLVM.GlobalVariable}
end

"""The object `v` points into, through GEPs and casts, instructions or constants."""
underlyingobject(v::LLVM.Value) = v
underlyingobject(v::Union{LLVM.GetElementPtrInst,LLVM.BitCastInst,LLVM.AddrSpaceCastInst}) =
    underlyingobject(v.operands[1])
function underlyingobject(v::LLVM.ConstantExpr)
    LLVM.API.LLVMGetConstOpcode(v) in (LLVM.API.LLVMGetElementPtr, LLVM.API.LLVMBitCast,
                                       LLVM.API.LLVMAddrSpaceCast) || return v
    return underlyingobject(v.operands[1])
end

const Origins = Dict{LLVM.Value,Origin}

# The origin of `inst`'s result from its operands' origins, or `nothing` where the pass
# stops following. Addresses inside an argument or an array stay inside it whatever is
# added to them.
origin(::LLVM.Instruction, o::Origins, slots, dl) = nothing

origin(inst::Union{LLVM.BitCastInst,LLVM.AddrSpaceCastInst,LLVM.IntToPtrInst,LLVM.PtrToIntInst,
                   LLVM.FreezeInst}, o::Origins, slots, dl) =
    get(o, inst.operands[1], nothing)

function origin(inst::LLVM.GetElementPtrInst, o::Origins, slots, dl)
    base = get(o, inst.operands[1], nothing)
    base isa ArgumentBuffer || return base
    offset = constant_gep_offset(inst, dl)
    return offset === nothing ? nothing : ArgumentBuffer(base.offset + offset)
end

function origin(inst::Union{LLVM.AddInst,LLVM.SubInst}, o::Origins, slots, dl)
    a, b = inst.operands
    oa, ob = get(o, a, nothing), get(o, b, nothing)
    sign = inst isa LLVM.SubInst ? -1 : 1
    oa isa ArgumentBuffer && b isa LLVM.ConstantInt && return ArgumentBuffer(oa.offset + sign * convert(Int, b))
    inst isa LLVM.AddInst && ob isa ArgumentBuffer && a isa LLVM.ConstantInt &&
        return ArgumentBuffer(ob.offset + convert(Int, a))
    oa isa MemoryOrigin && ob === nothing && return oa
    inst isa LLVM.AddInst && ob isa MemoryOrigin && oa === nothing && return ob
    return nothing
end

function origin(inst::LLVM.LoadInst, o::Origins, slots, dl)
    from = get(o, inst.operands[1], nothing)
    from isa ArgumentBuffer && return slotorigin(slots, from.offset)
    from isa ArgumentBytes && holdsaddress(LLVM.value_type(inst)) || return nothing
    return from.readonly ? ReadOnlyMemory() : WritableMemory()
end

function origin(inst::LLVM.ExtractValueInst, o::Origins, slots, dl)
    from = get(o, inst.operands[1], nothing)
    from isa PushConstants && return pushword(unsafe_load(LLVM.API.LLVMGetIndices(inst)) * 8)
    from isa Union{ReadOnlyMemory,WritableMemory} && holdsaddress(LLVM.value_type(inst)) || return nothing
    return from
end

"""What the word of the push-constant block at byte `offset` holds the address of."""
pushword(offset::Int) = offset == 0 ? ArgumentBuffer(0) : offset == 8 ? ExceptionFlag() : nothing

"""The byte offset of `ptr` in the push-constant block `push`, or `nothing` for another address."""
pushoffset(ptr::LLVM.Value, push::LLVM.GlobalVariable, dl) = ptr == push ? 0 : nothing
function pushoffset(ptr::LLVM.ConstantExpr, push::LLVM.GlobalVariable, dl)
    LLVM.API.LLVMGetConstOpcode(ptr) == LLVM.API.LLVMGetElementPtr && ptr.operands[1] == push ||
        return nothing
    indices = Int[]
    for index in ptr.operands[2:end]
        index isa LLVM.ConstantInt || return nothing
        push!(indices, convert(Int, index))
    end
    ty, offset = gep_element_type_and_offset(LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(ptr)),
                                             indices, dl)
    return ty === nothing ? nothing : offset
end

origin(merge::Union{LLVM.PHIInst,LLVM.SelectInst,LLVM.Argument}, o::Origins, slots, dl) =
    commonorigin(o, mergedvalues(merge))

mergedvalues(inst::LLVM.PHIInst) = (v for (v, _) in LLVM.incoming(inst))
mergedvalues(inst::LLVM.SelectInst) = (inst.operands[2], inst.operands[3])
# A helper's parameter merges what its call sites pass, and a function used otherwise (its
# address taken) something unknown: the function itself, which has no origin.
function mergedvalues(param::LLVM.Argument)
    fn = LLVM.Function(LLVM.API.LLVMGetParamParent(param))
    i = findfirst(==(param), collect(LLVM.parameters(fn)))
    return [passedvalue(LLVM.user(use), fn, i) for use in LLVM.uses(fn)]
end
# What `user`, a use of `fn`, passes for its parameter `i`.
passedvalue(call::LLVM.CallInst, fn, i) = LLVM.called_operand(call) == fn ? LLVM.arguments(call)[i] : fn
passedvalue(::LLVM.Value, fn, i) = fn

# What a use of `v` by `user` passes `v` on to: the user, or for a call the parameters of
# the function it calls that take `v`.
followed(::LLVM.Value, v) = ()
followed(user::LLVM.Instruction, v) = (user,)
function followed(call::LLVM.CallInst, v)
    callee = LLVM.called_operand(call)
    callee isa LLVM.Function && !isempty(LLVM.blocks(callee)) || return ()
    params = collect(LLVM.parameters(callee))
    return [params[i] for (i, a) in enumerate(LLVM.arguments(call)) if a == v]
end

ismissingvalue(v) = v isa Union{LLVM.UndefValue,LLVM.PoisonValue}

# The origin every merged value whose origin is known has, or `nothing` if two differ.
# Optimistic, for loops: `confirmed` checks it once the origins have settled.
function commonorigin(o::Origins, values)
    common = nothing
    for v in values
        ismissingvalue(v) && continue
        ov = get(o, v, nothing)
        ov === nothing && continue
        common === nothing ? (common = ov) : (common == ov || return nothing)
    end
    return common
end

# Whether every merged value has the origin the merge was given.
confirmed(o::Origins, inst, origin) =
    all(v -> ismissingvalue(v) || get(o, v, nothing) == origin, mergedvalues(inst))

"""What the slot at `offset` holds: the address of an argument's bytes, or an argument that holds an address."""
function slotorigin(slots::Vector{ArgumentSlot}, offset::Int)
    for s in slots
        if s.byreference
            offset == s.offset && return ArgumentBytes(s.readonly)
        elseif s.offset <= offset < s.offset + s.size
            return s.readonly ? ReadOnlyMemory() : WritableMemory()
        end
    end
    return nothing
end

"""What a load of the push-constant block's word at byte `offset`, of type `T`, is."""
pushload(T::LLVM.StructType, offset::Int) = offset == 0 ? PushConstants() : nothing
pushload(::LLVM.LLVMType, offset::Int) = pushword(offset)

"""
The origins of the values of `kernel` and of the helpers it passes them to, from the loads
of `push`, the push-constant block, and from the allocas of every function of the module.
"""
function origins(kernel::LLVM.Function, push::LLVM.GlobalVariable, slots, dl)
    blocked = Set{LLVM.Value}()
    while true
        o = Origins()
        todo = LLVM.Value[]
        # The kernel reads the argument buffer's address; a throw, wherever inlining put it,
        # the exception flag's.
        for fn in LLVM.functions(LLVM.parent(kernel)), bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
            new = if inst isa LLVM.AllocaInst
                PrivateMemory()
            elseif inst isa LLVM.LoadInst
                offset = pushoffset(inst.operands[1], push, dl)
                offset === nothing ? nothing : pushload(LLVM.value_type(inst), offset)
            end
            new === nothing && continue
            o[inst] = new
            push!(todo, inst)
        end
        while !isempty(todo)
            v = pop!(todo)
            for use in LLVM.uses(v), user in followed(LLVM.user(use), v)
                user in blocked && continue
                new = origin(user, o, slots, dl)
                new === nothing && continue
                get(o, user, nothing) == new && continue
                o[user] = new
                push!(todo, user)
            end
        end
        # A merge given an origin before all of its values had one: drop it and settle again.
        wrong = [x for (x, origin) in o if x isa Union{LLVM.PHIInst,LLVM.SelectInst,LLVM.Argument} &&
                                           !confirmed(o, x, origin)]
        isempty(wrong) && return o
        union!(blocked, wrong)
    end
end

# Whether the builtin variable `name` holds one value in every invocation of a subgroup.
uniformbuiltin(name::AbstractString) =
    name in ("__spirv_BuiltInWorkgroupId", "__spirv_BuiltInNumWorkgroups", "__spirv_BuiltInWorkgroupSize",
             "__spirv_BuiltInSubgroupSize", "__spirv_BuiltInSubgroupId", "__spirv_BuiltInNumSubgroups")

# Whether `inst` may give each invocation its own value whatever its operands are.
divergencesource(::LLVM.Instruction) = false
divergencesource(::Union{LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}) = true
function divergencesource(inst::LLVM.LoadInst)
    from = inst.operands[1]
    from isa LLVM.GlobalVariable && startswith(LLVM.name(from), "__spirv_BuiltIn") &&
        return !uniformbuiltin(LLVM.name(from))
    # Private memory holds whatever each invocation stored.
    return from isa LLVM.AllocaInst ||
           (from isa LLVM.GetElementPtrInst && from.operands[1] isa LLVM.AllocaInst)
end
function divergencesource(inst::LLVM.CallInst)
    callee = LLVM.called_operand(inst)
    return !(callee isa LLVM.Function && startswith(LLVM.name(callee), "llvm."))
end

"""
    divergentvalues(kernel) -> Set{LLVM.Value}

The values of `kernel` that may differ between the invocations of a subgroup, by data
dependence: a value is divergent if one of its operands is or it comes from a source of
divergence (an invocation id, private memory, an atomic, a call). Control dependence is
not followed, so a merge of uniform values under a divergent branch counts as uniform;
that only decides which read-only loads are marked, never whether marking one is safe.
"""
function divergentvalues(kernel::LLVM.Function)
    divergent = Set{LLVM.Value}()
    todo = LLVM.Value[]
    for bb in LLVM.blocks(kernel), inst in LLVM.instructions(bb)
        divergencesource(inst) || continue
        push!(divergent, inst)
        push!(todo, inst)
    end
    while !isempty(todo)
        v = pop!(todo)
        for use in LLVM.uses(v)
            user = LLVM.user(use)
            user isa LLVM.Instruction && !(user in divergent) || continue
            push!(divergent, user)
            push!(todo, user)
        end
    end
    return divergent
end

writtenaddress(inst::LLVM.StoreInst) = inst.operands[2]
writtenaddress(inst::Union{LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}) = inst.operands[1]
# The calls that write memory, at the address their first operand is: LLVM's memory
# intrinsics, and Lava's stores that stay calls through LLVM's optimization
# (`Shaders.bounded_store!` and the cooperative-matrix and tensor stores).
function writtenaddress(inst::LLVM.CallInst)
    callee = LLVM.called_operand(inst)
    callee isa LLVM.Function || return nothing
    name = LLVM.name(callee)
    any(prefix -> startswith(name, prefix), ("llvm.memcpy", "llvm.memmove", "llvm.memset",
                                             "_lava_bounded_store_", "_lava_coopmat_store",
                                             "_lava_tensor_store")) || return nothing
    return LLVM.arguments(inst)[1]
end
writtenaddress(::LLVM.Instruction) = nothing

"""
    mark_readonly_loads!(mod, kernel, slots) -> Int

`!invariant.load` on every load in `kernel`, the entry wrapper with the kernel inlined,
and in the helpers it passes arguments to, from memory nothing writes while it runs
(`unwritten`): the argument buffer, the bytes of the arguments passed by reference in
`slots`, and what a read-only argument there reaches unless the kernel writes anywhere
but in the memory of the other arguments, its own and its workgroup's (`apart`); at an
address that is not divergent (`divergentvalues`). Throws when a function writes memory
it would mark: the walk that called an argument read-only missed a store, or the kernel
writes into an argument, which it reads in place. Returns how many loads it marked.
"""
function mark_readonly_loads!(mod::LLVM.Module, kernel::LLVM.Function, slots::Vector{ArgumentSlot})
    push = get(LLVM.globals(mod), "__push_constants", nothing)
    push === nothing && return 0
    o = origins(kernel, push, slots, LLVM.datalayout(mod))
    elsewhere = false
    for fn in LLVM.functions(mod), bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        address = writtenaddress(inst)
        address === nothing && continue
        written = get(o, address, nothing)
        invariantmemory(written) && error("$(LLVM.name(fn)) writes $(forbiddenwrite(written)): $(inst)")
        if !elsewhere && !apart(written, address)
            @debug "No read-only argument's loads are invariant: $(LLVM.name(fn)) writes where one's memory may be" inst
            elsewhere = true
        end
    end
    marked = 0
    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        divergent = divergentvalues(fn)
        for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
            inst isa LLVM.LoadInst && unwritten(get(o, inst.operands[1], nothing), elsewhere) || continue
            inst.operands[1] in divergent && continue
            LLVM.metadata(inst)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
            marked += 1
        end
    end
    return marked
end
