# The device vocabulary

The device functions and types that kernels and shaders are written against and that
KernelInterface does not define are the `Shaders` package's
([Mantle.jl](https://github.com/SimonDanisch/Mantle.jl), directory `Shaders/`):
cooperative matrices, tensor addressing, the graphics and mesh stage builtins,
primitive topologies and `DeviceCaps`. `Shaders` declares them and has no device
methods of its own. Each backend supplies them as overlays in its method table:

* Lava, for Vulkan, with `@lava_device_override` on `Shaders.<name>`;
* Mantle's Metal backend, in `Metal.method_table`;
* Mantle's ROCm and CUDA extensions, in theirs.

A kernel written against the vocabulary compiles on every backend that implements the
parts it uses. The names are public and not exported: write `Shaders.name`, or use
Mantle, which re-exports the ones a shader author writes.

## What Lava implements

| vocabulary | Lava's lowering |
|---|---|
| `CoopMatrix`, `coopmat_*` | `OpCooperativeMatrix*KHR`, one `Int32` handle per matrix (`device/coopmat_intrinsics.jl`) |
| `coopmat_perelement`, `coopmat_reduce`, `WorkgroupMatrix` | `VK_NV_cooperative_matrix2` |
| `tensor_*` | `SPV_NV_tensor_addressing` (`device/tensor_intrinsics.jl`) |
| stage builtins, `set_frag_depth!`, the mesh writers | builtin and output variables (`device/gfx_intrinsics.jl`) |
| `dot4x8` | `OpSDotKHR` |

## Host queries

The capability functions dispatch on a `KernelInterface.Backend`. Mantle defines them
for its devices:

```julia
import Shaders
c = Shaders.caps(device)              # DeviceCaps
c.shapes                              # cooperative-matrix shapes the driver lists
c.subgroup                            # subgroup width
Shaders.bestshape(device, Float16, Float32)
Shaders.supports_coopmat_perelement(device)
Shaders.supports_tensor_addressing(device)
```

A shape being listed means the driver declares it legal. It need not be fast, and a
software rasterizer lists shapes it emulates.
