# KINETIC — You Lift. I Count.

**An embedded-AI fitness wearable** that recognizes upper-arm exercises, counts repetitions and steps, and displays workout history locally.

KINETIC was built as an Embedded AI college project using an **Arduino Nano 33 BLE Sense Rev2**, its onboard **BMI270 IMU**, and a **Waveshare 1.69-inch touchscreen**. It runs an **Edge Impulse** classifier on the device without cloud inference.

![System architecture](assets/system_architecture.png)

## Features

- **Exercise recognition:** Front Raise, Lateral Raise, and Shoulder Press.
- **On-device inference:** accepts exercise classifications at 60% confidence and switches classes after three consistent predictions (subject to movement checks).
- **Rep and set tracking:** baseline-relative accelerometer motion detection, with lift/return thresholds and timing checks.
- **Walking steps:** separate magnitude-based detection with four-candidate walking confirmation; step counting pauses in workout mode.
- **Touchscreen interface:** Workout, Steps, and History.
- **Saved history:** up to 10 workouts in onboard flash storage.

## How it works

1. The Arduino samples its built-in accelerometer and gyroscope.
2. Sensor measurements are processed and used for **Edge Impulse exercise classification**.
3. A **separate rule-based algorithm** detects lift-and-return movement cycles and counts reps/sets. The model classifies exercises; it does **not** count reps.
4. Outside workout mode, a different rule-based algorithm looks for repeated acceleration peaks to count walking steps.
5. The touchscreen displays live data and workout history is retained locally.

## Hardware

- Arduino Nano 33 BLE Sense Rev2 (BMI270 IMU)
- Waveshare 1.69-inch touch LCD
- Custom 3D-printed enclosure and arm strap
- USB power for the demonstrated prototype

![3D enclosure design](assets/enclosure_design.webp)

## Firmware setup

The source file is at [`firmware/FinalKINETICAI/FinalKINETICAI.ino`](firmware/FinalKINETICAI/FinalKINETICAI.ino).

1. Install the Arduino IDE and the **Arduino Mbed OS Nano Boards** board support package, then choose **Arduino Nano 33 BLE Sense Rev2**.
2. Install the compatible dependencies used in the sketch: `Arduino_BMI270_BMM150`, `Adafruit GFX Library`, `Adafruit ST7735 and ST7789 Library`, plus any board-provided `FlashIAP`, SPI and Wire support.
3. **Export the trained Edge Impulse Arduino library from the original Edge Impulse project and install it in Arduino IDE.** The sketch includes `<Fitness_Watch_inferencing.h>`, which is not provided in this repository. The sketch will not compile without the corresponding model library.
4. Open `FinalKINETICAI.ino`, verify board selection and physical pin connections, then compile and upload.

**Note:** Library versions, wiring, and final hardware behavior should be verified against the working prototype; this repository is not claimed to be independently compiled or tested.

## Design files and documentation

- [`hardware/FitnessWatch_Base.stl`](hardware/FitnessWatch_Base.stl) — enclosure base
- [`hardware/FitnessWatch_FrontBezel.stl`](hardware/FitnessWatch_FrontBezel.stl) — front bezel
- [`hardware/FitnessWatch_Base.3mf`](hardware/FitnessWatch_Base.3mf) — print project
- [`docs/KINETIC_Final_Project_Report.pdf`](docs/KINETIC_Final_Project_Report.pdf) — project overview, design, construction evidence, model development, and evaluation

## Model evaluation

The project report documents **90.5% validation accuracy** for the quantized (int8) representation and **97.33% testing accuracy** for a separate float32 representation/evaluation. These are different evaluations and should not be interpreted as directly comparable results. End-to-end rep-count and step-count accuracy were not measured formally in the report.

## Limitations and future improvements

- More diverse motion examples and evaluations across users
- Ground-truth rep and step counting trials
- Rechargeable battery integration
- More exercise classes, including an idle class

## Author

**Pina Cammisano** — Embedded AI final project.
