# Edge AI for Robotics

**Can the robot still decide when Wi-Fi drops?** Start with a PyTorch model behind FastAPI. Teach a smaller model, remove inputs, quantize its weights and run it inside a browser. Finish by measuring how delay changes the stopping point in MuJoCo.

You need a laptop with Python 3.12 and internet for the initial package install. A CPU is enough. A phone is optional. All images come from a simulated aisle. A trained model and a sample clearance plot are included.

## 1. Set up once

Open a terminal **inside EDGE_AI**. You should see `serve.py` and `requirements.txt`. Choose your system.

**macOS or Ubuntu**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows Command Prompt**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## 2. Open the lab

1. In that terminal run **`python serve.py`**. Wait for the server to start. Open [the camera demo](http://127.0.0.1:8765). Try both buttons on the same frame.
2. Open another terminal in EDGE_AI. Repeat just the activation line for your system, then run **`python -m jupyterlab`**.
3. In JupyterLab open **[students/Student.ipynb](students/Student.ipynb)**. Choose Python 3 and run each cell with **Shift + Enter**. Keep the API running until section 6.

If the notebook cannot connect, check the first terminal and open [FastAPI’s interactive documentation](http://127.0.0.1:8765/docs). If the saved model is missing, run `python models.py` from EDGE_AI and reload the demo.

## 3. What to do

| Notebook section | What to change | What to record |
|---|---|---|
| 1 · API | Try a clear and a blocked frame | Request size, frame ID, prediction and round-trip time |
| 2 · Baseline | Compare the large teacher with the linear student | Bytes, missed obstacles and false stops |
| 3 · Distillation | Change the teacher share to 0, 0.7 and 1 | Does learning from soft scores help? |
| 4 · Pruning | Keep 64, 32, 16 and 8 connections | Smallest model with at most two misses |
| 5 · Quantization | Compare 32 float weights with 32 int8 weights | Changed decisions, storage and median inference time |
| 6 · Browser | Stop the server while the page stays open | Which button still works on a new frame? |
| 7 · Robot | Try 0, 100 and 200 ms delay | Extra travel, final clearance and range-guard activity |

**Hand in** a table comparing the models, a clearance plot and a short recommendation for an offline robot. Use two measurements and identify one limitation of simulated data.

## 4. Try your phone

On a trusted local network, stop the server with Ctrl+C and run `python serve.py --lan`. This makes the demo available to other devices on that network. Connect the phone to the same Wi-Fi and open the laptop’s Wi-Fi address on port 8765, for example `http://192.168.1.23:8765`. Replace the example address with the laptop’s actual address. If campus Wi-Fi separates devices, use the laptop browser.

The **API** button sends the selected image to the laptop’s PyTorch teacher. **Run on this device** uses the compact student in JavaScript. The tab loads all 12 images and the model once. Stop the server and change frames without reloading. The local button still works. Restart the server to refresh the page. These buttons use different models, so use section 7 to isolate the effect of delay.

## File guide

| File | Purpose |
|---|---|
| [Edge_AI_for_Robotics.pptx](Edge_AI_for_Robotics.pptx) | Lecture, LF Edge terminology, instructions and reference results |
| [students/Student.ipynb](students/Student.ipynb) | Student predictions, experiments and questions |
| [solutions/Instructor.ipynb](solutions/Instructor.ipynb) | Completed parameter sweeps, explanations and discussion answers |
| [models.py](models.py) | PyTorch training, distillation, pruning, quantization and evaluation |
| [serve.py](serve.py) and [demo.html](demo.html) | FastAPI endpoints and the phone/laptop client |
| [aisle.py](aisle.py) and [aisle.xml](aisle.xml) | Scene generation, synthetic camera and labels |
| [experiment.py](experiment.py) | Wheel physics, queued replies, CSV and clearance plot |
| [students/control.py](students/control.py) and [solutions/control.py](solutions/control.py) | Optional Python wheel-control exercise and answer |
| [output/](output/) | Saved model, [clearance plot](output/trial.svg) and [trace](output/trial.csv). Rerunning replaces files of the same name. |

## Instructor notes

Start with the included model. The server trains the teacher once on startup. The notebook rebuilds the same teacher locally and writes the compact model in section 6. Reload the browser to fetch updated weights. The instructor notebook writes separate traces for each delay. To reproduce the reference run in a terminal, use `python models.py` followed by `python -m solutions.control --delay-ms 100`. To compare the same int8 student through localhost and in-process, start the API and run `python -m solutions.control --http --delay-ms 0` in a second terminal.

The 32 × 32 camera assigns flat shades to ray hits. Training uses 240 synthetic scenes and testing uses 120 new ones. In the reference run the teacher missed 1 of 37 blocked scenes. Both student training methods missed 2. Keeping 32 connections retained that result. Keeping 16 raised misses to 5. The 68-byte compact payload consists of 32 signed weights, 32 input indices and a four-byte bias. The saved archive, browser JSON and working memory take additional space. Timings depend on the machine.

The simulator advances in 5 ms steps with a camera frame every 50 ms. The local path uses zero simulated inference delay. The other path queues its answer while physics advances. With HTTP enabled it adds the measured round trip to the chosen delay. The independent range guard can stop the robot below 0.20 m. The SVG shows clearance over time. A student who wants to edit the controller directly can run `python -m students.control` before and after the TODO.

For the terminology discussion, see [LF Edge’s discussion of near and far on page 6](https://lfedge.org/wp-content/uploads/sites/24/2020/07/LFedge_Whitepaper.pdf#page=6) and [the edge continuum diagram on page 3](https://lfedge.org/wp-content/uploads/sites/24/2022/06/LFEdgeTaxonomyWhitepaper_062322.pdf#page=3).

## Webcam exercise · Train with your own camera

Start `python serve.py`, then open **http://127.0.0.1:8765/webcam** on the laptop. Press **Start camera** and allow access. Use a large mug, book or your hand against a steady background.

1. Capture at least 10 examples of **clear view**, then at least 10 with the **object present**. Vary position and distance within each class.
2. Train with teacher share 0.7 and 32 retained weights. The page downloads a compact student.
3. Test 10 fresh object views and 10 fresh clear views. Count errors for the API teacher and local student.
4. Keep the same training examples. Try teacher shares 0, 0.7 and 1, then retained weights 64, 32, 16 and 8. Record model bytes and errors. Keep the test conditions comparable.
5. Stop the server and keep the tab open. Capture a new view with **Test local student**. Restart the server and retrain to resume API predictions.

Camera images become 32 × 32 grayscale frames. The model learns the appearance of your two scenes, including their background. Try moving the object away from the centre or changing the light to discover its limitations. The API teacher and local student differ in size, so their response times combine model and transport differences. The existing MuJoCo experiment isolates delay with the same model.

The server holds webcam teachers in memory, with up to eight recent sessions. Training examples stay in the page and are sent to the server when you train. Individual test images are sent when you press the API button. The local button computes from downloaded weights. Refreshing loses the examples and downloaded model. The saved warehouse model remains separate.

Browser camera access works on localhost or HTTPS. The plain HTTP LAN address used for the simulated phone demo generally cannot request a phone camera. Begin with the laptop camera on localhost. Press **Stop camera** when finished.

[webcam.py](webcam.py) contains the PyTorch training endpoints. [webcam.html](webcam.html) collects examples and runs local inference. This real-camera exercise is separate from the simulated robot’s camera training.
