# What the target device lets a SPIR-V module declare.
#
# The emitter has to know a few things about the hardware it is emitting for,
# because a capability declared on a device that lacks it is a validation error
# rather than a slow path. A process-global record pushed by the runtime when it
# binds a device answers for the BOUND device and not for the one a kernel is
# being compiled for: a shader compiled for a second device while an NVIDIA card
# was bound declared an NVIDIA-only capability on hardware without it, and the
# frozen SPIR-V it produced was served to any device afterwards, because the key
# knew nothing about features either.
#
# So there is no global. The record is a field of `LavaCompilerParams`: part of
# the compile job, part of every cache key derived from the job, and filled by
# the runtime from the context it is compiling for. An emitter test with no
# device passes `TargetFeatures()`, which is the module that is valid everywhere.
#
# NOT `DeviceCaps`. That is the vocabulary's (`Shaders`) and is deliberately portable:
# subgroups, workgroups, matrix shapes, things every GPU reports. These are
# Vulkan extensions that gate SPIR-V emission, so they are Lava's.

"""
    TargetFeatures(; ray_query = false, webgpu = false,
                     buffer_float32_atomic_add = true, shared_float32_atomic_add = true)

What the emitter may declare for the target device.

    ray_query   VK_KHR_ray_query: `OpRayQueryInitializeKHR` and friends, for
                tracing from an ordinary shader.
    webgpu      A WebGPU device: the module must be printable as WGSL. Logical
                addressing, no device addresses; memory is the heap binding
                (`HeapPtr`) and the arguments come from a read-only binding
                (`wrap_entry_for_webgpu!`).
    buffer_float32_atomic_add, shared_float32_atomic_add
                Whether the Vulkan device supports native Float32 atomic add in
                storage buffers and workgroup memory, respectively. Storage
                buffers can use integer compare-and-swap when native add is
                unavailable. Workgroup memory requires the native feature.

A compile for a device passes the device's record through
`lava_compiler_config(; features)` or the `features` keyword of
`lava_compile_gpu`; the Vulkan runtime keeps it on the context as
`ctx.features`. Offline compilation defaults to native float atomics.
"""
Base.@kwdef struct TargetFeatures
    ray_query::Bool = false
    webgpu::Bool = false
    buffer_float32_atomic_add::Bool = true
    shared_float32_atomic_add::Bool = true
end

# Content-hashed, so a frozen key that mixes it in is the same across sessions.
Base.hash(f::TargetFeatures, h::UInt) = hash(
    (f.ray_query, f.webgpu, f.buffer_float32_atomic_add, f.shared_float32_atomic_add),
    hash(:TargetFeatures, h))

"""Set the addressing model and pointer capabilities shared by compute and graphics shaders."""
function setup_shader_module!(mod::SPIRVModule, features::TargetFeatures)
    setup_memory_model!(mod; physical_storage_buffer = !features.webgpu)
    require_capability!(mod, Cap.Shader)
    if !features.webgpu
        require_capability!(mod, Cap.VariablePointers)
        require_extension!(mod, "SPV_KHR_variable_pointers")
    end
    return nothing
end
