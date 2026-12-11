# WebGPU's subgroup matrix operations address arrays of the matrix element type.
# The SPIR-V equivalent also accepts pointers into arrays of packed vectors.
# Retype those workgroup allocations and lower their ordinary accesses through the
# same element offsets, preserving their bytes and the layout selected upstream.

function wgsl(p::WGSLPrinter, t::SpvCooperativeMatrix, id)
    t.scope == 3 || refuse("WGSL matrices require subgroup scope")
    t.use in (0, 1, 2) || refuse("unsupported cooperative matrix use $(t.use)")
    kind = ("left", "right", "result")[t.use + 1]
    return "subgroup_matrix_$kind<$(wgsl(p, t.elem)), $(t.columns), $(t.rows)>"
end

function matrix_pointer_array(m::SpvModule, id)
    inst = get(m.results, id, nothing)
    inst === nothing && refuse("matrix pointer %$id has no definition")
    inst.opcode == 59 && operand(inst, 3) == 4 && return (id, -1)
    inst.opcode in (65, 66, 83, 124) ||
        refuse("WGSL matrices must address a workgroup array")
    src = operand(inst, 3)
    root, field = matrix_pointer_array(m, src)
    pointee = m.types[(m.types[m.typeof[src]]::SpvPointer).pointee]
    if field == -1 && pointee isa SpvStruct
        if inst.opcode in (65, 66) && length(inst.operands) > 3
            field = Int((m.constants[operand(inst, 4)]::SpvScalar).bits)
        elseif inst.opcode == 124
            field = 0
        end
    end
    return (root, field)
end

function matrix_workgroup_arrays(m::SpvModule)
    arrays = Dict{Tuple{UInt32,Int},UInt32}()
    for fn in m.functions, block in fn.blocks, inst in block.body
        op = inst.opcode
        op in (4457, 4458) || continue
        ptr = operand(inst, op == 4457 ? 3 : 1)
        mat = op == 4457 ? operand(inst, 1) : m.typeof[operand(inst, 2)]
        matrix = m.types[mat]::SpvCooperativeMatrix
        root = matrix_pointer_array(m, ptr)
        get!(arrays, root, matrix.elem) == matrix.elem ||
            refuse("one workgroup array is used by incompatible matrix types")
    end
    return arrays
end

function matrix_workgroup_type(p, id, type)
    function array_type(t, component)
        "array<$(wgsl(p, component)), $(matrix_element_count(p, t, component))>"
    end
    key = (id, -1)
    if haskey(p.matrix_arrays, key)
        p.matrix_offsets[id] = (key, "0u")
        return array_type(type, p.matrix_arrays[key])
    elseif any(key -> first(key) == id, keys(p.matrix_arrays))
        struct_name = "MatrixWorkgroup$id"
        line!(p, "struct $struct_name {")
        indented(p) do
            for (i, member) in enumerate((spvtype(p, type)::SpvStruct).members)
                component = get(p.matrix_arrays, (id, i - 1), nothing)
                T = component === nothing ? wgsl(p, member) : array_type(member, component)
                line!(p, "m$(i - 1): $T,")
            end
        end
        line!(p, "}")
        return struct_name
    end
    return id in p.atomics ? atomictype(p, type) : wgsl(p, type)
end

function matrix_array_reference(p, (root, field))
    expr = reference(p, root)
    return field == -1 ? expr : "$expr.m$field"
end

matrix_storage_bits(p, type::Union{SpvInt,SpvFloat}) = type.width
function matrix_storage_bits(p, type::SpvVector)
    type.n in (2, 4) || refuse("unsupported packed matrix vector")
    return type.n * matrix_storage_bits(p, spvtype(p, type.elem))
end
matrix_storage_bits(p, type::SpvArray) =
    type.len * matrix_storage_bits(p, spvtype(p, type.elem))
matrix_storage_bits(p, type) = refuse("unsupported matrix array storage $type")

function matrix_element_count(p, type, component)
    bits = matrix_storage_bits(p, spvtype(p, type))
    width = matrix_storage_bits(p, spvtype(p, component))
    bits % width == 0 || refuse("matrix array access splits a component")
    return bits ÷ width
end

function matrix_at(offset, i, stride)
    i == "0u" && return offset
    step = stride == 1 ? i : "($(i) * $(stride)u)"
    return offset == "0u" ? step : "($(offset) + $step)"
end

function matrix_address!(p, id, base, indices)
    type = pointee(p, base)
    if haskey(p.matrix_offsets, base)
        root, offset = p.matrix_offsets[base]
    else
        isempty(p.matrix_arrays) && return false
        t = spvtype(p, type)
        t isa SpvStruct && !isempty(indices) || return false
        field = Int((p.m.constants[first(indices)]::SpvScalar).bits)
        root = (base, field)
        haskey(p.matrix_arrays, root) || return false
        type = t.members[field + 1]
        indices = view(indices, 2:length(indices))
        offset = "0u"
    end
    for idx in indices
        t = spvtype(p, type)
        t isa Union{SpvArray,SpvVector} || refuse("unsupported access into a matrix array")
        type = t.elem
        offset = matrix_at(offset, index(p, idx), matrix_element_count(p, type, p.matrix_arrays[root]))
    end
    p.matrix_offsets[id] = (root, offset)
    return true
end

function matrix_memory_load(p, root, offset, type)
    component = p.matrix_arrays[root]
    from = spvtype(p, component)
    to = spvtype(p, type)
    array = matrix_array_reference(p, root)
    if type == component
        return "$array[$offset]"
    elseif to isa SpvVector
        step = matrix_element_count(p, to.elem, component)
        parts = [matrix_memory_load(p, root, matrix_at(offset, "$(i)u", step), to.elem) for i in 0:(to.n - 1)]
        return "$(wgsl(p, type))($(join(parts, ", ")))"
    elseif from isa SpvFloat && from.width == 16 && to isa SpvInt
        to.width == 16 && return "bitcast<u32>(vec2<f16>($array[$offset], 0.0h))"
        next = matrix_at(offset, "1u", 1)
        to.width == 32 && return "bitcast<u32>(vec2<f16>($array[$offset], $array[$next]))"
    end
    refuse("unsupported load of $to from matrix elements of type $from")
end

function matrix_memory_store!(p, root, offset, type, v)
    component = p.matrix_arrays[root]
    from = spvtype(p, type)
    to = spvtype(p, component)
    array = matrix_array_reference(p, root)
    if type == component
        line!(p, "$array[$offset] = $v;")
    elseif from isa SpvVector
        step = matrix_element_count(p, from.elem, component)
        for i in 0:(from.n - 1)
            matrix_memory_store!(p, root, matrix_at(offset, "$(i)u", step), from.elem, "($v)[$(i)u]")
        end
    elseif to isa SpvFloat && to.width == 16 && from isa SpvInt && from.width in (16, 32)
        line!(p, "$array[$offset] = bitcast<vec2<f16>>($v).x;")
        if from.width == 32
            next = matrix_at(offset, "1u", 1)
            line!(p, "$array[$next] = bitcast<vec2<f16>>($v).y;")
        end
    else
        refuse("unsupported store of $from to matrix elements of type $to")
    end
    return nothing
end

function matrix_memory_arguments(p, ptr, layout, stride)
    root, offset = p.matrix_offsets[ptr]
    order = (p.m.constants[layout]::SpvScalar).bits
    order in (0, 1) || refuse("WGSL matrices require row- or column-major layout")
    lanes = matrix_element_count(p, pointee(p, ptr), p.matrix_arrays[root])
    step = lanes == 1 ? value(p, stride) : "($(value(p, stride)) * $(lanes)u)"
    return "&$(matrix_array_reference(p, root)), $offset", string(order == 1), step
end

function emit_cooperative_matrix!(p, inst)
    if inst.opcode == 4457
        memory, columnmajor, stride = matrix_memory_arguments(p, inst.operands[3:5]...)
        matrix = wgsl(p, operand(inst, 1))
        assign!(p, operand(inst, 2), "subgroupMatrixLoad<$matrix>($memory, $columnmajor, $stride)")
    elseif inst.opcode == 4458
        memory, columnmajor, stride = matrix_memory_arguments(p, operand(inst, 1), inst.operands[3:4]...)
        matrix = value(p, operand(inst, 2))
        line!(p, "subgroupMatrixStore($memory, $matrix, $columnmajor, $stride);")
    else
        a, b, c = map(id -> value(p, id), inst.operands[3:5])
        assign!(p, operand(inst, 2), "subgroupMatrixMultiplyAccumulate($a, $b, $c)")
    end
    return nothing
end
