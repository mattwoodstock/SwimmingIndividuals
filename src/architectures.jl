# ===================================================================
# Hardware architectures (CPU / CUDA GPU)
# ===================================================================
# The model only needs these few definitions; they used to come from
# PlanktonIndividuals.jl (whose plankton model, grids, JLD2 output and artifacts were
# otherwise unused), which pulled in a large dependency tree on every load.

module Architectures

using KernelAbstractions
using Random
using CUDA

export Architecture, CPU, GPU, device, array_type, rng_type, isfunctional

"Abstract type for the architectures the model runs on."
abstract type Architecture end

"Run on the CPU (KernelAbstractions CPU backend; threads via `julia -t N`)."
struct CPU <: Architecture end

"Run on one CUDA GPU."
struct GPU <: Architecture end

device(::CPU) = KernelAbstractions.CPU()
array_type(::CPU) = Array
rng_type(::CPU) = MersenneTwister()
isfunctional(::CPU) = true

device(::GPU) = CUDA.CUDABackend()
array_type(::GPU) = CuArray
rng_type(::GPU) = CUDA.CURAND.default_rng()
isfunctional(::GPU) = CUDA.functional()

end # module
