
<div style="text-align: center; margin-bottom: 2rem;">
  <h1 style="text-align: center; font-size: 3rem; font-weight: bold; color: #003f5c; margin-bottom: 0.5rem;">SwimmingIndividuals.jl</h1>
  <p style="font-size: 1.25rem; color: #5a5a5a;">
    A High-Performance Agent-Based Model for Marine Ecosystems
  </p>
</div>

## Introduction 

Welcome to the official user guide for **SwimmingIndividuals.jl v1.0**. This documentation provides a comprehensive resource for understanding the model's architecture, configuring and running simulations, and analyzing the output.

`SwimmingIndividuals.jl` is a next-generation modeling framework designed to simulate the life histories and population dynamics of marine organisms. It is built in the high-performance **Julia** programming language and leverages modern parallel computing to run efficiently on both multi-core **CPUs** and **NVIDIA GPUs**.

The model’s core philosophy is to simulate ecosystems from the *bottom-up*, where large-scale patterns in population size, distribution, and structure emerge from the mechanistic, process-based decisions of individual agents.

---

## 🔑 Key Features

::: {.grid}

::: {.g-col-12 .g-col-md-6}
::: {.card}

#### 🧠 **Mechanistic Biology**
Agents are governed by detailed, process-based sub-models for movement, behavior, bioenergetics, and predation.
:::
:::

::: {.g-col-12 .g-col-md-6}
::: {.card}
#### 📊 **Data-Driven**
The model world is built from standard NetCDF and CSV files. Built-in downloaders pull 3D ocean-model output (NOAA CEFI MOM6, HYCOM, GLORYS) and seabed sediment maps (dbSEABED).
:::
:::

::: {.g-col-12 .g-col-md-6}
::: {.card}
#### 🌊 **3D Ocean & Currents**
Temperature, salinity, oxygen and currents vary in depth and time. Agents, including larvae, drift with currents according to their body-size Reynolds number.
:::
:::

::: {.g-col-12 .g-col-md-6}
::: {.card}
#### 🪸 **Benthic Habitat**
Rock, coral, gravel, sand, mud, artificial reefs and oil and gas platforms shape habitat, site fidelity, predation refuge and prey. Structures can be added or removed through time.
:::
:::

::: {.g-col-12 .g-col-md-6}
::: {.card}
#### 🧩 **Flexible & Modular**
The framework is designed to be extensible, allowing users to easily define new species, behaviors, and fishery regulations. Optional inputs switch on new processes without changing existing ones.
:::
:::

::: {.g-col-12 .g-col-md-6}
::: {.card}
#### ⚡ **High-Performance**
The same kernels run on NVIDIA GPUs and multi-core CPUs. The model uses the GPU automatically when CUDA is available, allowing millions of agents over large spatial and temporal scales.
:::
:::

:::

---

## 🆕 What's New

| Capability | Where to read more |
|---|---|
| 3D, date-indexed NetCDF forcing (T, S, O₂, currents) at any cadence, regridded automatically | [Ocean Forcing](components/ocean_forcing.md) |
| Automated downloads: NOAA CEFI MOM6, HYCOM, GLORYS, any OPeNDAP server, dbSEABED sediments, BOEM platforms | [Data Downloads](components/data_fetch.md) |
| Reynolds-number-weighted advection of agents by currents | [Advection](components/advection.md) |
| Benthic habitat: sediments, rock, coral, artificial reefs, platforms; time-varying structures | [Benthic Habitat](components/benthic.md) |
| Diel vertical migration and dives that perceive prey, temperature, oxygen and the sea floor | [Behavior](components/behavior.md), [Movement](components/movement.md) |
| Red Snapper Gulf example with platform-decommissioning scenarios | [Running Simulations](running_simulations.md) |
| One example per SEDAR-assessed stock (Gulf, South Atlantic, Caribbean); example data downloaded on demand | [Examples and Example Data](examples.md) |
| Calibration to field data (ABC-SMC with a Gaussian-process emulator) | [Calibration](components/calibration.md) |

---

## 📘 How to Use This Guide

This user guide is organized to walk you through the entire process of using the model from setup to analysis.

Use the **sidebar** to navigate through:

- [Model Inputs](inputs.md): every input file and column
- [Model Setup](model_setup.md): installation and what happens at initialization
- [Running Simulations](running_simulations.md): running examples and scenarios, the timestep, and outputs
- Model Components: one page per process

_Last updated: December 2, 2026_
