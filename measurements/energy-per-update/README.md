# Energy per update for 39 spiking neuron models on the Arty A7

These measurements accompany the paper "Power and Energy per Update for 39 Spiking Neuron Models on an FPGA" by B. Avcı and İ. C. Dikmen.

## Files

[arty_a7_estimates.csv](arty_a7_estimates.csv) has one row for each design, group size and supply, 312 rows in total. The same table is also available as an [Excel workbook](Arty_A7_39_neuron_energy_measurements.xlsx).

The 39 designs were implemented on the Artix-7 FPGA of the Arty A7-35T board at a clock frequency of 50 MHz, for groups of 1, 8, 32 and 64 neurons. A fifth build of each design contained the measurement circuit with no neurons and gave the empty reference. Power was measured in two sweeps taken in opposite orders. Every power and energy value in the file is the mean of the two sweeps.

## Columns

| Column | Meaning |
|---|---|
| Model name | Name of the model in the paper and in this library |
| Group size | Number of neurons N updated together |
| Supply | `core` is the core supply (VCCINT), `board` is the 5 V board input |
| Active power (mW) | Mean power of the build with N neurons |
| Empty reference power (mW) | Mean power of the build with no neurons |
| Cycles per group | Clock cycles between two completed groups, from the RTL simulation |
| Energy per update (pJ) | Extra energy for one neuron update |

The board input also supplies the core through the voltage regulator, so the core and board powers cannot be added.

## Calculation

```
Energy per update = (Active power - Empty reference power) x Cycles per group x 20 / Group size
```

One clock cycle at 50 MHz lasts 20 ns, and milliwatts multiplied by nanoseconds give picojoules. The rows with 64 neurons give the values in Table 2 of the paper.

## Empty energy cells

In 16 rows the empty reference drew more power than the working design. All of them are at the board input: 15 with one neuron and L-BH-LIF with 8 neurons. The measurement could not resolve a positive energy cost in these rows, so the energy cell is left empty. Both powers are given, so the signed difference can still be calculated. A negative difference does not mean that the neuron returned energy to the supply (Section V-A of the paper).

## Notes

- Thermal-LIF was built with Vivado 2025.2 and the other 38 designs with Vivado 2026.1.
- The inputs were synthetic, so the values do not give the energy of a classification task.

## Data license

The measurement data in the CSV and Excel files are licensed under [Creative Commons Attribution 4.0 International](LICENSE). Please credit Beyza Avcı and İsmail Can Dikmen when sharing or adapting the data, and indicate any changes. The software in this repository remains under the [Apache License 2.0](../../LICENSE).
