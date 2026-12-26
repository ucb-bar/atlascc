# atlascc

The atlascc flow goes from [atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao) (exports the FP8 model) → [model2MLIR](https://github.com/ucb-bar/model2MLIR) (turns the FX graph into MLIR) → [Merlin](https://github.com/ucb-bar/merlin) (splits the model into regions and manages the runtime) → [atlas-mlir](https://github.com/ucb-bar/atlas-mlir) (lowers the regions to Atlas instructions and host C) → [Baremetal-IDE](https://github.com/ucb-bar/Baremetal-IDE) (builds the RISC-V ELF) → a PCB, or simulation ([Spike](https://github.com/riscv-software-src/riscv-isa-sim) for the host, [penguin-perfmodel](https://github.com/ucb-ee194-tapeout/penguin-perfmodel) for Atlas).

## Setup

You need Linux x86-64 with Bash, Git, a package manager (conda, mamba, or micromamba), about 20 GB of disk space for setup and three of the examples, and network access. With 8 cores, setup took 8 to 14 minutes and 13.7 GB. Each fixture that you simulate adds 1.1 GB. If you have no package manager, [install micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html).

```bash
git clone https://github.com/ucb-bar/atlascc.git
cd atlascc
./setup.sh          # build the compiler, its dependencies, and Spike
source ./activate   # put atlascc on your PATH
```

If setup stops or is interrupted, run `./setup.sh` again. Setup installs a CPU-only compiler stack from `locks/pip-compiler.txt`, tested with Torch 2.10.0+cpu and TorchAO 0.17.0. It installs LLVM, MLIR, and clang 23.1.2 from `locks/conda-build.txt`. The standalone atlas-torchao pins Torch 2.11.0 and TorchAO 0.18.0. Setup installs atlas-torchao without its dependencies, so `pip check` fails on its unmet pins, and TorchAO skips its C++ extensions. Results with Torch 2.11.0 and TorchAO 0.18.0 are not measured.

### On [BWRC machines](https://github.com/ucb-ee194-tapeout/chipyard-lab/blob/main/lab1/chipyardlab.md#tour-of-bwrc-compute)

The shared launcher below is an earlier install and does not deploy placed programs. Use the checkout setup until it is updated and verified.

```bash
source /bwrcq/scratch/reednicolas/atlascc/activate
```

## Commands

`atlascc --help` lists the commands. `atlascc deploy EXPORT -o OUT` compiles an export into a fresh directory. By default it places the program in DDR. Use `--jtag` to place it in on-chip scratchpad and load it over JTAG.

Authored exports use placed capture by default, which gives every operation of the exported graph its own place, on Atlas or on the host.
A connected device entry runs as one image. Merlin links separate images and compiled host regions when the graph crosses a host operation.
For example, two MLPs around a cumulative sum along the last dimension run as one image without a host region, and an attention layer runs as five images and one host region in one launch.
Deploy checks each fixture against outputs computed with atlas-torchao's model of the hardware rounding, and runs a one-byte input mutation.
Each placed deployment includes a compile record per image in `kit/application/tiles/<launch>/<image>/compile.json` and the placed checks in `kit/qualification/check.json`.
It also includes `kit/application/image-graph.json` with the ordered groups and host builds.
Use `atlascc run OUT --simulate` for fixture zero and `atlascc run OUT/fixtures/1 --simulate` for the second fixture.
A good simulation prints `POSITIVE EXACT`, then `NEGATIVE MISMATCH` for the input with one byte changed, and `RUN SIM PASS`.
A failed placement or check stops deployment.

If an authored rule refuses capture, `atlascc deploy EXPORT -o OUT --allow-retained` permits the retained provider, the older capture route, for fixture zero.
With this flag the whole deploy uses PyTorch's default CPU kernels, so placed capture can refuse an export that it accepts without the flag.
Without permission, `deploy-status.json` records `REFUSED`, the attempted provider, and the rule's reason.
A successful deploy and each run's `provider.json` record the selected provider.
A retained EXACT compares against that provider's reference and does not qualify a placed image.

Before linking the ELF, `deploy` checks the whole compiled program. The generated host C runs natively on the build machine, each Atlas launch runs in penguin-perfmodel (built with its RTL numerics), and the outputs must match, byte for byte, the exported device arithmetic evaluated independently from its atlas-torchao archive. That arithmetic includes the truncating BF16 bias add of an MXU1 Linear, so the framework's FX output can differ. No RTL run checks these images; claim hardware correctness only after RTL replay.

`atlascc run OUT --simulate` runs a deployment in simulation (Spike for the host, penguin-perfmodel for Atlas). Live PCB runs require a JTAG deployment, a declared OpenOCD build, and an accessible UART device. Set `NOV_OPENOCD` to the executable path. The runner expects the board UART at `/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0`.

```bash
python examples/export_k32.py out/k32-export   # quantize the K32 PyTorch module to FP8 and export it
atlascc deploy out/k32-export -o out/k32       # compile, check the host C on the build machine and Atlas code in penguin-perfmodel, build the ELF
atlascc run out/k32 --simulate
```

For a live PCB run with OpenOCD and the board UART available:

```bash
atlascc deploy out/k32-export -o out/k32-jtag --jtag
atlascc run out/k32-jtag
```

`examples/export_ops.py` exports six modules: `qlinear`, a Linear of 2048 to 256, `attention`, a Llama attention layer with two heads, `relu_after_residual`, a convolution, a residual add, ReLU, and a Linear, `two_mlp`, two MLPs of 32 to 32, `mlp_cumsum_mlp`, the same two with a cumulative sum along the last dimension between them, and `mlp_host_mlp`, with that sum along the first dimension. atlas-mlir places a cumulative sum on Atlas only along the last dimension, so `mlp_host_mlp` runs on Atlas, then on the host, then on Atlas again. Every export has two input cases, called fixtures. The export's `differing` counts and the PyTorch warnings from the export and `deploy` are expected, including one that asks for a newer Torch. With 8 cores, the first `deploy` of `two_mlp` took half a minute, and of `attention` two and a half minutes.

```bash
python examples/export_ops.py attention out/attention-export
atlascc deploy out/attention-export -o out/attention
atlascc run out/attention --simulate              # the first fixture
atlascc run out/attention/fixtures/1 --simulate   # the second
```

## Your own kernel

For your own PyTorch module, use `examples/export_k32.py` as a template for `examples/export_my_kernel.py`. Pass a factory function that returns your module and a function that returns at least two distinct fixed-shape input cases to its `export`. It runs atlas-torchao's [`export_module`](https://github.com/ucb-ee290c/atlas-torchao/blob/main/src/scripts/tile_flow/export_module.py), then [`hw_fixtures`](https://github.com/ucb-ee290c/atlas-torchao/blob/main/src/scripts/tile_flow/hw_fixtures.py), which computes the outputs again with the rounding of the hardware and writes them to `hw/`. Deploy refuses a convolution without `hw/`. Then deploy and run the export.

```bash
python examples/export_my_kernel.py out/kernel-export
atlascc deploy out/kernel-export -o out/kernel
atlascc run out/kernel --simulate
```

## Manual CI

From a checkout on any BWRC machine, this check builds a fresh install, deploys K32 and K64 for DDR and K32 for JTAG through the penguin-perfmodel check, runs their ELFs in simulation (Spike and penguin-perfmodel), and runs the tests.

```bash
scripts/ci.sh /absolute/new/folder
```

To include the relocated OpenOCD test, which is skipped otherwise, install the pinned OpenOCD with conda and pass its path. Use conda here: mamba leaves out the relocation records the OpenOCD check reads.

```bash
conda create -y -p /absolute/openocd -c conda-forge --override-channels 'openocd=0.12.0=h6376dc9_0'
ATLAS_TEST_OPENOCD_RELOCATED=/absolute/openocd/bin/openocd scripts/ci.sh /absolute/new/folder
```
